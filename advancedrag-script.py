import fitz
from langchain_core.documents import Document
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import numpy as np
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from sklearn.metrics.pairwise import cosine_similarity
import os
import base64
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage




# %%
import os

# %%
#initialize clip model 

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()

# %%
### Embedding function for images using CLIP

def embed_image(image_data):
    if isinstance(image_data, str):
        image = Image.open(image_data).convert("RGB")
    else:
        image = image_data
        
    inputs = clip_processor(images=image, return_tensors="pt")
    
    #normalize the image embeddings
    with torch.no_grad():
        image_embeddings = clip_model.get_image_features(**inputs)
        image_embeddings = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True) 
    return image_embeddings.squeeze().numpy()


def embed_text(texts):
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
    )

    with torch.no_grad():
        embeddings = clip_model.get_text_features(**inputs)

    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
    embeddings = embeddings.tolist()

    # Return flat vector if only one string was passed
    return embeddings[0] if single_input else embeddings




# %%
import io
import base64
import fitz  # PyMuPDF
from PIL import Image


# === Configuration ===
PDF_PATH = "./image.pdf"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# === Initialize storage ===
all_docs = []
all_embeddings = []
image_data_store = {}

# === Open PDF ===
doc = fitz.open(PDF_PATH)
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

def extract_text_from_page(page):
    """Extracts readable text blocks from a page."""
    blocks = page.get_text("blocks")
    text_blocks = [b[4].strip() for b in blocks if b[4].strip()]
    return "\n".join(text_blocks)

def process_pdf_text():
    text_docs = []
    for i, page in enumerate(doc):
        print(f"Processing text on page {i+1}/{len(doc)}")
        text = extract_text_from_page(page)
        if not text:
            continue
        base_doc = Document(page_content=text, metadata={"page": i, "type": "text"})
        text_chunks = splitter.split_documents([base_doc])
        text_docs.extend(text_chunks)
    return text_docs

def process_pdf_images():
    """Extracts and encodes all images, creates CLIP embeddings."""
    seen_xrefs = set()
    img_docs = []

    for i, page in enumerate(doc):
        image_list = page.get_images(full=True)
        if not image_list:
            continue
        print(f"Processing {len(image_list)} images on page {i+1}")

        for img_index, img in enumerate(image_list):
            try:
                xref = img[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

                image_id = f"page_{i}_img_{img_index}"
                buffered = io.BytesIO()
                pil_image.save(buffered, format="PNG")
                img_base64 = base64.b64encode(buffered.getvalue()).decode()
                image_data_store[image_id] = img_base64

                # Create document for image
                img_doc = Document(
                    page_content=image_id,
                    metadata={"page": i, "type": "image", "image_id": image_id},
                )
                img_docs.append((img_doc, pil_image))

            except Exception as e:
                print(f"⚠️ Error processing image {img_index} on page {i}: {e}")
                continue
    return img_docs

# === Process Text ===
text_docs = process_pdf_text()

# Batch embed all text
print(f"Embedding {len(text_docs)} text chunks...")
text_embeddings = embed_text([doc.page_content for doc in text_docs])
all_docs.extend(text_docs)
all_embeddings.extend(text_embeddings)

# === Process Images ===
image_docs_with_data = process_pdf_images()
print(f"Embedding {len(image_docs_with_data)} images...")
image_embeddings = [embed_image(img) for _, img in image_docs_with_data]
img_docs = [doc for doc, _ in image_docs_with_data]

# Store image docs & embeddings
all_docs.extend(img_docs)
all_embeddings.extend(image_embeddings)

print(f"✅ Finished processing {len(all_docs)} documents and {len(all_embeddings)} embeddings.")


# %%
print(f"Total documents processed: {len(all_docs)}")

# %%
from langchain_community.vectorstores import FAISS
import numpy as np

# Convert list of embeddings to numpy array (optional, for consistency)
embeddings_array = np.array(all_embeddings)

# Create FAISS vector store directly from precomputed embeddings
vector_store = FAISS.from_embeddings(
    text_embeddings=[(doc.page_content, emb) for doc, emb in zip(all_docs, all_embeddings)],
    embedding=None,
    metadatas=[doc.metadata for doc in all_docs]
)

vector_store


# %%
def retrieve_multimodal(query, k=5):
    # Embed the query using CLIP text encoder
    query_embedding = embed_text(query)
    
    # If batch function returned a list of lists, take the first one
    if isinstance(query_embedding, list) and isinstance(query_embedding[0], list):
        query_embedding = query_embedding[0]

    # Retrieve top-k similar documents from vector store
    results = vector_store.similarity_search_by_vector(query_embedding, k=k)
    return results

# %%
pages = retrieve_multimodal("EXTERIOR COLORS", k=20)
for x in pages:
    print(x.page_content)
    print(50*"-----")

# %%
def create_multimodal_message(query, retrieved_docs):
    content = []
    
    content.append({
        "type": "text",
        "text": f"Question: {query}\n\n Context:\n"
    })
    
    text_docs = [doc for doc in retrieved_docs if doc.metadata["type"] == "text"]
    image_docs = [doc for doc in retrieved_docs if doc.metadata["type"] == "image"]
    
    if text_docs:
        text_content = "\n\n".join([f"[Page {doc.metadata['page']}]: {doc.page_content}" for doc in text_docs])
        content.append({
            "type": "text",
            "text": f"Text excerpts:\n{text_content}\n"
        })
        
    for doc in image_docs:
        image_id = doc.metadata.get("image_id")
        if image_id and image_id in image_data_store:
            content.append({
                "type": "text",
                "text": f"Image from Page {doc.metadata['page']}:\n",
            })
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{image_data_store[image_id]}"
                }
            })
    
    
    content.append({
        "type": "text",
        "text": "Answer the question based on the provided text and images."
    })
    
    return HumanMessage(content=content)
    

# %%
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# Initialize the ChatOllama model, specifying the model name
llm = ChatOllama(model="llama3.2")

# Example usage with a prompt template and LCEL
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "{input}")
])

chain = prompt | llm

print(chain.invoke({"input": "Tell. me a joke about computers."}))


# %%
def multimodal_pdf_rag_pipeline(query):
    context_docs = retrieve_multimodal(query, k=20)
    message = create_multimodal_message(query, context_docs)
    print(message)
    
    response = llm.invoke([message])
    
    print(f"\n Retrieved {len(context_docs)} documents")
    
    for doc in context_docs:
        doc_type = doc.metadata.get("type", "unknown")
        page = doc.metadata.get("page", "?")
        if doc_type == "text":
            preview = doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
            print(f"[Text][Page {page}]: {preview}")
        else:
            print(f"[Image][Page {page}]: {doc.page_content}")
    print("\n")
    
    return response.content

# %%
response = multimodal_pdf_rag_pipeline("What all images are present in the given genesis pdf? Describe each image in detail along with page numbers.")
print(response)

# %%
for x in text_docs:
    print(x.page_content)

# %%


# %%



