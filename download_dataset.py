import os
import json
import requests
from concurrent.futures import ThreadPoolExecutor
from math import ceil

# Tune this for your MacBook M4
MAX_WORKERS = 32

def download_image(item):
    image_url = item.get("image_url")
    image_path = item.get("image_path")

    if not image_url or not image_path:
        print(f"⚠️ Skipping invalid entry: {item}")
        return

    # Skip already downloaded
    if os.path.exists(image_path):
        print(f"⏭️  Skipped: {image_path}")
        return

    try:
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()

        with open(image_path, "wb") as f:
            f.write(response.content)

        print(f"✅ Downloaded: {image_path}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Failed: {image_url} — {e}")


def process_chunk(chunk, worker_id):
    print(f"🧵 Worker {worker_id} → downloading {len(chunk)} images")
    for item in chunk:
        download_image(item)
    print(f"✅ Worker {worker_id} finished.")


def chunkify(data, n):
    """Split data into n nearly equal parts."""
    chunk_size = ceil(len(data) / n)
    return [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]


def download_images_chunked(dataset_file):
    with open(dataset_file, "r") as f:
        data = json.load(f)

    os.makedirs("dataset/images", exist_ok=True)
    total = len(data)
    chunks = chunkify(data, MAX_WORKERS)

    print(f"🚀 Total images: {total}, splitting into {len(chunks)} chunks of ~{len(chunks[0])} images each")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for i, chunk in enumerate(chunks):
            executor.submit(process_chunk, chunk, i + 1)

    print("\n🎉 All workers finished downloading!")


if __name__ == "__main__":
    download_images_chunked("output/dataset.json")
