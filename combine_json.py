import json

# Input files
annotations_file = "output/annotations.json"
images_file = "output/images.json"
output_file = "output/dataset.json"

# Load both JSON files
with open(annotations_file, "r") as f:
    annotations_data = json.load(f)

with open(images_file, "r") as f:
    images_data = json.load(f)

# Create a lookup dictionary for images by their ID
image_dict = {img["id"]: img for img in images_data}

# Combine data based on image_id
combined = []
for ann in annotations_data:
    image_id = ann["image_id"]
    if image_id in image_dict:
        image_info = image_dict[image_id]
        entry = {
            "image_id": str(image_id),
            "image_path": f"dataset/images/{image_info['file_name']}",
            "caption": ann["caption"],
            "image_url": image_info.get("coco_url", "")
        }
        combined.append(entry)

combined = combined[:30000]  # Limit to first 500 entries

# Save to dataset.json
with open(output_file, "w") as f:
    json.dump(combined, f, indent=2)

print(f"✅ Combined dataset saved to {output_file}")
