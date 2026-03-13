# %%
import os
import base64
import torch
from langchain_core.documents import Document
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from sklearn.metrics.pairwise import cosine_similarity
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage
import json

# %%
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# %%
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

def embed_image(image_data):
    # Select device automatically
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    clip_model.to(device)
    
    # Load image
    if isinstance(image_data, str):
        image = Image.open(image_data).convert("RGB")
    else:
        image = image_data

    # Preprocess
    inputs = clip_processor(images=image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        image_embeddings = clip_model.get_image_features(**inputs)
        image_embeddings = F.normalize(image_embeddings, dim=-1)
    
    # Move back to CPU for JSON serialization
    return image_embeddings.squeeze().cpu().numpy()


def embed_text(texts):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    clip_model.to(device)

    if isinstance(texts, str):
        texts = [texts]
        single_input = True
    else:
        single_input = False

    inputs = clip_processor(
        text=texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    ).to(device)

    with torch.no_grad():
        text_embeddings = clip_model.get_text_features(**inputs)
        text_embeddings = F.normalize(text_embeddings, dim=-1)

    text_embeddings = text_embeddings.cpu().numpy()
    return text_embeddings[0] if single_input else text_embeddings


# %%
from difflib import SequenceMatcher
import re

def soft_match(a: str, b: str) -> float:
    """Lenient string similarity."""
    a, b = ("" if a is None else a).strip().lower(), ("" if b is None else b).strip().lower()
    return SequenceMatcher(None, a, b).ratio()

def clean_answer(raw: str) -> str:
    """
    Normalize LLM output into a concise short answer.
    Strategy:
    - If sentence-like output, take first sentence.
    - Remove filler phrases (e.g., 'It looks like', 'I think it's').
    - Keep short (1-5 words) if possible, else return first phrase.
    """
    if not raw:
        return ""
    text = str(raw).strip()

    # Keep only first sentence
    text = re.split(r'[.!?\n]', text)[0].strip()

    # common filler removals
    fillers = [
        r"it looks like\s*", r"it appears to be\s*", r"i think (it )?is\s*",
        r"there (is|are)\s*", r"the photo (is|was) taken (through|from)\s*"
    ]
    for f in fillers:
        text = re.sub(f"(?i)^{f}", "", text).strip()

    # if contains ':' or '-' take part after it
    if ":" in text:
        text = text.split(":", 1)[1].strip()
    if "-" in text:
        text = text.split("-", 1)[0].strip()

    # if it's multiple words, try reduce to noun phrase (heuristic: last word if short)
    words = text.split()
    if len(words) > 5:
        text = " ".join(words[:5])

    # remove surrounding quotes
    text = text.strip().strip("\"'")

    return text


# %%
# from tqdm import tqdm
# import pandas as pd
# with open("output/vqadata.json", "r") as f:
#     data = json.load(f)

#     rows = []
    
#     for item in tqdm(data, desc="Embedding images and VQA pairs"):
#         try:
#             img_emb = embed_image(item["image_path"])
#             q_emb = embed_text(item["question"])
#             a_emb = embed_text(item["answer"])
            
#             # Optionally, create a fused text embedding for retrieval
#             qa_pair = f"Q: {item['question']} A: {item['answer']}"
#             qa_emb = embed_text(qa_pair)
            
#             rows.append({
#                 "image_path": item["image_path"],
#                 "question": item["question"],
#                 "answer": item["answer"],
#                 "image_embedding": img_emb,
#                 "question_embedding": q_emb,
#                 "answer_embedding": a_emb,
#                 "qa_embedding": qa_emb
#             })
            
#         except Exception as e:
#             print(f"Skipping {item.get('image_path', 'unknown')}: {e}")
    
#     df = pd.DataFrame(rows)
    
#     # Save embeddings for downstream retrieval
#     df.to_pickle("output/final_vqa_clip_embeddings.pkl")
#     df.to_csv("output/final_vqa_clip_embeddings.csv", index=False)
    
#     print("✅ Final VQA embedding dataset created with shape:", df.shape)
#     print(df.head())

# %%
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# Initialize the ChatOllama model, specifying the model name
llm = ChatOllama(model="qwen2.5vl:7b")

# Example usage with a prompt template and LCEL
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "{input}")
])

chain = prompt | llm

# %%
import faiss
import numpy as np
import pandas as pd
df = pd.read_pickle("output/final_vqa_clip_embeddings.pkl")
print("Loaded dataset with shape:", df.shape)

# %%
# Convert embeddings to FAISS-compatible matrices
image_vectors = np.stack(df["image_embedding"].values).astype("float32")
qa_vectors = np.stack(df["qa_embedding"].values).astype("float32")

# Sanity check
print("Image vectors:", image_vectors.shape)
print("QA vectors:", qa_vectors.shape)


# %%
# Build indexes
image_index = faiss.IndexFlatIP(image_vectors.shape[1])
text_index = faiss.IndexFlatIP(qa_vectors.shape[1])

# Add data to the indexes
image_index.add(image_vectors)
text_index.add(qa_vectors)

print("Added vectors to FAISS indexes.")
print("Image index size:", image_index.ntotal)
print("Text index size:", text_index.ntotal)

# %%
faiss.write_index(image_index, "output/image_index.faiss")
faiss.write_index(text_index, "output/text_index.faiss")
print("FAISS indexes saved successfully.")

# %%
import faiss
import numpy as np
import pandas as pd
from typing import List, Literal
from tabulate import tabulate


class VQARetrievalEngine:
    """
    FAISS-based retrieval engine for Visual Question Answering (VQA) RAG pipelines.
    
    Supports:
    - text → image retrieval (find relevant images for a question)
    - image → qa retrieval (find relevant question–answer pairs for an image)
    """

    def __init__(
        self,
        df_path: str = "output/final_vqa_clip_embeddings.pkl",
        image_index_path: str = "output/image_index.faiss",
        text_index_path: str = "output/text_index.faiss",
    ):
        """
        Initialize VQARetrievalEngine with prebuilt embeddings and FAISS indexes.
        """
        self.df = pd.read_pickle(df_path)
        self.image_index = faiss.read_index(image_index_path)
        self.text_index = faiss.read_index(text_index_path)
        print(f"✅ Loaded dataset with {self.df.shape[0]} entries")

    def retrieve(
        self,
        query: str | np.ndarray,
        mode: Literal["text_to_image", "image_to_qa"],
        k: int = 5,
    ) -> List[dict]:
        """
        Retrieve relevant items for a given query (question or image).

        Args:
            query: str (text or image path) or precomputed embedding.
            mode: "text_to_image" (find images) or "image_to_qa" (find QA pairs).
            k: Number of nearest neighbors.

        Returns:
            List of dictionaries with retrieved results and similarity scores.
        """
        # --- Get query embedding ---
        if mode == "text_to_image":
            # Question → find relevant images
            if isinstance(query, str):
                query_vector = np.array(embed_text(query), dtype="float32").reshape(1, -1)
            else:
                query_vector = query.astype("float32").reshape(1, -1)
            index = self.image_index
        elif mode == "image_to_qa":
            # Image → find relevant QA pairs
            if isinstance(query, str):
                query_vector = np.array(embed_image(query), dtype="float32").reshape(1, -1)
            else:
                query_vector = query.astype("float32").reshape(1, -1)
            index = self.text_index
        else:
            raise ValueError("Invalid mode. Use 'text_to_image' or 'image_to_qa'.")

        # --- Normalize and search ---
        faiss.normalize_L2(query_vector)
        similarity_scores, indices = index.search(query_vector, k)

        results = []
        for idx, score in zip(indices[0], similarity_scores[0]):
            row = self.df.iloc[idx]
            results.append({
                "image_path": row.get("image_path"),
                "question": row.get("question"),
                "answer": row.get("answer"),
                "score": float(score)
            })

        return results

    def print_results(self, results: List[dict], mode: str) -> str:
        """
        Display results as HTML (useful for Gradio or Jupyter rendering).
        """
        title = "TEXT → IMAGE" if mode == "text_to_image" else "IMAGE → QA"
        html = f"<h4>{title} Results:</h4>"
        html += "<table style='width:100%; border-collapse:collapse;'>"
        html += "<tr><th>Preview</th><th>Question</th><th>Answer</th><th>Score</th></tr>"
    
        for item in results:
            img_path = item["image_path"]
            q = item.get("question", "")
            a = item.get("answer", "")
            score = f"{item['score']:.3f}"
            html += f"""
            <tr>
                <td style='width:150px'><img src='/file={img_path}' width='150'></td>
                <td style='padding:8px'>{q}</td>
                <td style='padding:8px'>{a}</td>
                <td style='text-align:center'>{score}</td>
            </tr>
            """
        html += "</table>"
        return html

    def pretty_print_results(self, results: List[dict], mode: str):
        """
        Nicely print retrieval results in the terminal using tabulate.
        """
        title = "TEXT → IMAGE RETRIEVAL" if mode == "text_to_image" else "IMAGE → QA RETRIEVAL"
        print(f"\n{'='*len(title)}\n{title}\n{'='*len(title)}")

        # Create table data
        table_data = []
        for rank, item in enumerate(results, start=1):
            table_data.append([
                rank,
                item.get("image_path", ""),
                item.get("question", "")[:80] + ("..." if len(item.get("question", "")) > 80 else ""),
                item.get("answer", "")[:80] + ("..." if len(item.get("answer", "")) > 80 else ""),
                f"{item['score']:.3f}"
            ])

        headers = ["#", "Image Path", "Question", "Answer", "Score"]
        print(tabulate(table_data, headers=headers, tablefmt="fancy_grid"))

    def retrieve_hybrid(
        self,
        image_query: str | np.ndarray,
        question: str,
        k: int = 5,
        image_weight: float = 0.6,
        text_weight: float = 0.4,
        rerank: bool = True
    ) -> list[dict]:
        """
        Hybrid retrieval: fuse image embedding and question embedding to retrieve QA pairs.
        - image_weight + text_weight should sum to 1.0 (but not enforced).
        - If rerank=True, re-score top candidates by direct text-question similarity.
        """
        # compute embeddings
        if isinstance(image_query, str):
            img_emb = embed_image(image_query).astype("float32")
        else:
            img_emb = image_query.astype("float32")

        q_emb = embed_text(question).astype("float32")

        fused = (image_weight * img_emb) + (text_weight * q_emb)
        fused = fused.reshape(1, -1)
        faiss.normalize_L2(fused)

        # search on text/qa index (we store qa embeddings there)
        D, I = self.text_index.search(fused, k)

        results = []
        for idx, score in zip(I[0], D[0]):
            row = self.df.iloc[idx]
            results.append({
                "image_path": row.get("image_path"),
                "question": row.get("question"),
                "answer": row.get("answer"),
                "score": float(score),
                "index": int(idx)
            })

        if rerank:
            results = self.rerank_by_question(results, question, top_m= k*5)[:k]

        return results

    def rerank_by_question(self, candidates: list[dict], question: str, top_m: int = None) -> list[dict]:
        """
        Rerank candidate QA pairs by semantic similarity between 'question' and the
        candidate's (Q + A) text embedding. Uses embed_text and cosine (faiss.normalize + dot).
        """
        # optionally limit candidates
        if top_m:
            candidates = candidates[:top_m]

        texts = []
        for c in candidates:
            combined = f"Q: {c.get('question','')} A: {c.get('answer','')}"
            texts.append(combined)

        if not texts:
            return candidates

        q_emb = embed_text(question).astype("float32").reshape(1, -1)
        faiss.normalize_L2(q_emb)
        txt_embs = np.stack([embed_text(t).astype("float32") for t in texts])
        faiss.normalize_L2(txt_embs)

        # compute dot products
        sims = (q_emb @ txt_embs.T).squeeze()  # shape (N,)
        ranked_idx = np.argsort(-sims)
        reranked = []
        for idx in ranked_idx:
            c = candidates[idx].copy()
            c["rerank_score"] = float(sims[idx])
            reranked.append(c)
        return reranked



# %%
engine = VQARetrievalEngine()

# %%
img_path = "vaq-data/COCO_train2014_000000131087.jpg"
results_i2qa = engine.retrieve(img_path, mode="image_to_qa", k=5)
engine.pretty_print_results(results_i2qa, "image_to_qa")

# %%
from langchain_core.messages import HumanMessage
import base64
import numpy as np


def generate_multimodal_message_from_image_for_vqa(
    image_path: str,
    retriever,
    top_k: int = 5,
    query: str | None = None
) -> HumanMessage:
    """
    Generate a multimodal HumanMessage for Visual Question Answering (VQA).
    
    This function:
    - Uses the retrieval engine to get the most relevant question–answer pairs for the image.
    - Adds the query image and retrieved text snippets as multimodal context.
    - Builds a structured HumanMessage for LLM input.
    
    Args:
        image_path (str): Path to the query image.
        retriever (VQARetrievalEngine): Instance of retrieval engine with FAISS indexes.
        top_k (int, optional): Number of top results to include.
        query (str, optional): The user's question about the image.

    Returns:
        HumanMessage: Structured multimodal message for LLM input.
    """

    # --- Step 1. Default query ---
    if not query:
        query = (
            f"Answer the user's question about this image as accurately as possible: "
            f"{image_path}"
        )

    # --- Step 2. Retrieve relevant QA pairs for the image ---
    # retrieved_results = retriever.retrieve(
    #     query=image_path,
    #     mode="image_to_qa",
    #     k=top_k
    # )

    retrieved_results = retriever.retrieve_hybrid(
        image_query=image_path,
        question=query,
        k=top_k,
        image_weight=0.6,
        text_weight=0.4,
        rerank=True
    )

    # --- Step 3. Convert retrieval results into document-like objects ---
    retrieved_docs = []
    for r in retrieved_results:
        retrieved_docs.append(
            type("Doc", (), {
                "page_content": f"Q: {r['question']} | A: {r['answer']}",
                "metadata": {
                    "type": "qa",
                    "image_path": r["image_path"],
                    "question": r["question"],
                    "answer": r["answer"],
                    "score": r["score"]
                }
            })
        )

    # Insert the query image as the first "document"
    retrieved_docs.insert(0, type("Doc", (), {
        "page_content": "",
        "metadata": {
            "type": "image",
            "image_path": image_path,
            "score": 1.0,
            "desc": "Query image for VQA"
        }
    }))

    # --- Step 4. Construct multimodal message content ---
    content = [
        {
            "type": "text",
            "text": f"User Question: {query}\n\nBelow are the most relevant question–answer pairs retrieved for this image:\n"
        }
    ]

    # --- Add textual context (retrieved QA pairs) ---
    qa_texts = []
    for rank, doc in enumerate([d for d in retrieved_docs if d.metadata["type"] == "qa"], 1):
        q = doc.metadata["question"].strip()
        a = doc.metadata["answer"].strip()
        score = doc.metadata["score"]
        qa_texts.append(f"({rank}) Q: {q}\nA: {a} (similarity: {score:.3f})")

    if qa_texts:
        content.append({
            "type": "text",
            "text": "Relevant Question–Answer pairs:\n" + "\n\n".join(qa_texts)
        })

    # --- Add the image context ---
    try:
        with open(image_path, "rb") as img_file:
            encoded_img = base64.b64encode(img_file.read()).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{encoded_img}"}
        })
    except Exception as e:
        print(f"⚠️ Warning: Could not encode image {image_path}: {e}")

    # --- Step 5. Final task instruction ---
    content.append({
        "type": "text",
        "text": (
            "Using the provided image and the retrieved QA context, "
            "answer the user's question as precisely and factually as possible. "
            "If the context is insufficient, infer the answer from visual cues."
        )
    })

    # --- Step 6. Return as LangChain HumanMessage ---
    return HumanMessage(content=content)


# %%
# Assuming retriever = VQARetrievalEngine()
image_path = "vaq-data/COCO_train2014_000000458752.jpg"
user_question = "What is this photo taken looking through?"

message = generate_multimodal_message_from_image_for_vqa(
    image_path=image_path,
    retriever=engine,
    query=user_question,
    top_k=3
)

# print(message)

# %%
from langchain_core.messages import HumanMessage
import base64
import numpy as np


def generate_multimodal_message_from_image_for_vqa(
    image_path: str,
    retriever,
    top_k: int = 5,
    query: str | None = None
) -> HumanMessage:
    """
    Generate a multimodal HumanMessage for Visual Question Answering (VQA).
    
    This function:
    - Uses the retrieval engine to get the most relevant question–answer pairs for the image.
    - Adds the query image and retrieved text snippets as multimodal context.
    - Builds a structured HumanMessage ready for multimodal LLMs (like ChatOllama).

    Args:
        image_path (str): Path to the query image.
        retriever (VQARetrievalEngine): Instance of retrieval engine with FAISS indexes.
        top_k (int, optional): Number of top results to include.
        query (str, optional): The user's question about the image.

    Returns:
        HumanMessage: Structured multimodal message for LLM input.
    """

    # --- Step 1. Define default question ---
    if not query:
        query = (
            f"Answer the user's question about this image as accurately as possible: "
            f"{image_path}"
        )

    # --- Step 2. Retrieve relevant QA pairs for this image ---
    retrieved_results = retriever.retrieve(
        query=image_path,
        mode="image_to_qa",
        k=top_k
    )

    # --- Step 3. Build text content ---
    content = [
        {
            "type": "text",
            "text": (
                f"User Question: {query}\n\n"
                "Below are the most relevant question–answer pairs retrieved for this image:\n"
            )
        }
    ]

    # --- Step 4. Add top-K retrieved QA pairs ---
    qa_entries = []
    for rank, r in enumerate(retrieved_results, start=1):
        q = r.get("question", "").strip()
        a = r.get("answer", "").strip()
        score = r.get("score", 0)
        qa_entries.append(f"({rank}) Q: {q}\nA: {a} (similarity: {score:.3f})")

    if qa_entries:
        content.append({
            "type": "text",
            "text": "\n\n".join(qa_entries)
        })
    else:
        content.append({
            "type": "text",
            "text": "(No relevant Q–A pairs retrieved.)"
        })

    # --- Step 5. Encode the query image ---
    try:
        with open(image_path, "rb") as img_file:
            encoded_img = base64.b64encode(img_file.read()).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{encoded_img}"
            }
        })
    except Exception as e:
        print(f"⚠️ Warning: Could not encode image {image_path}: {e}")

    # --- Step 6. Add final instruction for the LLM ---
    content.append({
        "type": "text",
        "text": (
            "Using the provided image and the retrieved Q–A examples above, answer the user's question "
            "with a very short factual response (preferably 1-3 words). "
            "DO NOT provide explanations or multiple sentences. If uncertain, give the most probable short label."
        )
    })
    # --- Step 7. Return the multimodal message ---
    return HumanMessage(content=content)


# %%
def multimodal_vqa_rag_pipeline(image_path: str, question: str, retriever, top_k: int = 5):
    """
    Full multimodal VQA Retrieval-Augmented Generation (RAG) pipeline using ChatOllama.

    Returns:
        tuple[str, List[dict]]: (model_answer, retrieved_results)
    """

    print("🔍 Generating multimodal message...")

    # Step 1 — Retrieve top-K relevant Q–A pairs
    retrieved_results = retriever.retrieve(
        query=image_path,
        mode="image_to_qa",
        k=top_k
    )

    # Step 2 — Build multimodal HumanMessage
    message = generate_multimodal_message_from_image_for_vqa(
        image_path=image_path,
        retriever=retriever,
        query=question,
        top_k=top_k
    )

    print("📡 Sending multimodal message to ChatOllama...")
    response = llm.invoke([message])

    print("\n🧠 Model Response:")
    print(response.content)

    # ✅ Return both model answer and retrieved results
    return response.content, retrieved_results


# %%


# %%
def answer_vqa_question(image_path: str, question: str):
    """
    Run VQA pipeline and also display top-k reference Q–A pairs retrieved from the vector store.
    """
    try:
        print("📥 Received query:")
        print(f"🖼️  Image: {image_path}")
        print(f"❓ Question: {question}\n")

        # Run the multimodal RAG pipeline (now returns both)
        raw_answer, refs = multimodal_vqa_rag_pipeline(
            image_path=image_path,
            question=question,
            retriever=retriever,
            top_k=5
        )

        short_answer = clean_answer(raw_answer)
        print("Raw model answer:", raw_answer)
        print("Cleaned (scorable) answer:", short_answer)
        return short_answer, refs

        # print("\n📚 Retrieved References Used:")
        # for i, r in enumerate(refs, start=1):
        #     print(f"  {i}. Q: {r['question']}")
        #     print(f"     A: {r['answer']}")
        #     print(f"     Similarity: {r['score']:.3f}\n")

        # print("✅ Final Answer:")
        # print(answer)
        # return answer, refs

    except Exception as e:
        print(f"❌ Error during VQA pipeline: {e}")
        return "Sorry, I couldn't process this image/question.", []


# %%
# re-init retriever/index if needed
retriever = VQARetrievalEngine()

# quick single example
image_path = "vaq-data/COCO_train2014_000000458752.jpg"
question = "What is this photo taken looking through?"
ans, refs = answer_vqa_question(image_path, question)
print("PRED:", ans)
print("PRED:", ans)
for i, r in enumerate(refs, 1):
    score = r.get("score")
    rerank = r.get("rerank_score")
    score_str = f"{score:.3f}" if score is not None else "–"
    rerank_str = f"{rerank:.3f}" if rerank is not None else "–"
    print(f"{i}. {r.get('question')} -> {r.get('answer')} (score {score_str}, rerank {rerank_str})")



# %%
# Initialize your retriever once
retriever = VQARetrievalEngine()

# Example image and question
image_path = "/Users/ashutoshkumbhar/Development/SML-Project/multimodal-adaptation/rag/testdataset/images/dog.webp"
question = "Who is in the picture?"

# Get the answer
answer = answer_vqa_question(image_path, question)
print(answer)


# %%
import gradio as gr

# Assume these are already defined in your environment:
# - retriever = VQARetrievalEngine()
# - multimodal_vqa_rag_pipeline()
# - answer_vqa_question()

def vqa_gradio_interface(image, question):
    """
    Gradio interface wrapper — takes an image + question,
    returns the model's answer and top-K retrieved references.
    """
    if image is None or not question.strip():
        return "Please provide both an image and a question.", ""

    # Run pipeline (returns answer + retrieved references)
    answer, refs = multimodal_vqa_rag_pipeline(
        image_path=image,
        question=question,
        retriever=retriever,
        top_k=5
    )

    # Format top-K references as readable text
    references_text = ""
    for i, r in enumerate(refs, start=1):
        references_text += (
            f"### {i}. Similarity: {r['score']:.3f}\n"
            f"**Q:** {r['question']}\n"
            f"**A:** {r['answer']}\n\n"
        )

    return answer, references_text


# ---------- Gradio Layout ----------
with gr.Blocks(title="🧠 Multimodal VQA RAG Demo") as demo:
    gr.Markdown(
        """
        # 🧠 Multimodal Visual Question Answering (RAG)
        Upload an image and ask a question about it.  
        The system retrieves the most relevant Q–A pairs from your dataset
        and generates an answer using **ChatOllama + FAISS**.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(label="Upload Image", type="filepath")
            question_input = gr.Textbox(label="Enter your question", placeholder="What is this photo taken looking through?")
            submit_btn = gr.Button("🔍 Get Answer")

        with gr.Column(scale=1):
            answer_output = gr.Textbox(label="🧠 Model Answer", lines=10, interactive=False)
            references_output = gr.Markdown(label="📚 Top-K Retrieved References")

    submit_btn.click(
        fn=vqa_gradio_interface,
        inputs=[image_input, question_input],
        outputs=[answer_output, references_output]
    )

# ---------- Launch ----------
demo.launch(share=True)


# %% [markdown]
# # Evaluation

# %%


# %%
import json
import pandas as pd
from tqdm import tqdm
from bert_score import score
from difflib import SequenceMatcher

def run_and_evaluate_vqa(test_file: str, retriever, k: int = 5, save_path="output/vqa_eval_full.csv"):
    """
    1. Runs multimodal VQA pipeline across test data.
    2. Evaluates using Exact Match, Soft Accuracy, BERTScore, and Recall@K.
    """

    # --- Load test data ---
    with open(test_file, "r") as f:
        test_data = json.load(f)[:30]
    print(f"🧪 Loaded {len(test_data)} test samples")

    results = []

    # --- Step 1: Run predictions ---
    for item in tqdm(test_data, desc="Generating predictions"):
        image_path = item["image_path"]
        question = item["question"]
        ground_truth = item["answer"]

        # Use your existing function
        predicted_answer, refs = answer_vqa_question(image_path, question)

        # Compute retrieval recall@K
        retrieved_answers = [r["answer"].strip().lower() for r in refs]
        recall_hit = ground_truth.strip().lower() in retrieved_answers
        recall_at_k = 1.0 if recall_hit else 0.0

        results.append({
            "image_path": image_path,
            "question": question,
            "ground_truth": ground_truth,
            "predicted_answer": predicted_answer,
            "retrieved_references": refs,
            "recall_at_k": recall_at_k
        })

    df = pd.DataFrame(results)
    df.to_json("output/vqa_predictions.json", orient="records", indent=2)
    print("💾 Saved predictions to output/vqa_predictions.json")

    # --- Step 2: Compute metrics ---
    print("📊 Computing metrics...")

    # Exact Match
    df["exact_match"] = df.apply(
        lambda x: x["predicted_answer"].strip().lower() == x["ground_truth"].strip().lower(),
        axis=1
    )

    # Soft Accuracy
    df["soft_accuracy"] = df.apply(
        lambda x: soft_match(x["predicted_answer"], x["ground_truth"]),
        axis=1
    )

    # BERTScore
    P, R, F1 = score(
        df["predicted_answer"].tolist(),
        df["ground_truth"].tolist(),
        lang="en",
        verbose=False
    )
    df["bert_f1"] = F1.tolist()

    # Retrieval Recall@K
    recall_at_k = df["recall_at_k"].mean()

    # Summary
    summary = {
        "Exact Match": df["exact_match"].mean(),
        "Soft Accuracy": df["soft_accuracy"].mean(),
        "BERTScore (F1)": df["bert_f1"].mean(),
        "Retrieval Recall@K": recall_at_k
    }

    print("\n✅ Evaluation Summary:")
    for metric, value in summary.items():
        print(f"{metric:25s}: {value*100:.2f}%")

    df.to_csv(save_path, index=False)
    print(f"📁 Detailed results saved to {save_path}")

    return summary, df


# %%
summary, df = run_and_evaluate_vqa(
    test_file="vqatest.json",
    retriever=engine,   # your VQARetrievalEngine instance
    k=5
)

# %%
df_test = pd.read_csv('output/vqa_eval_full.csv')

# %%
df

# %%
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

llm = ChatOllama(model="qwen2.5vl:7b")

message = HumanMessage(
    content=[
        {"type": "text", "text": ""},
    ]
)

response = llm.invoke([message])
print(response.content)

# %%


# %%



