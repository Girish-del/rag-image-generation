import json
import os

def split_json(input_file, output_dir="output_vqa"):
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Load the main JSON file
    with open(input_file, "r") as f:
        data = json.load(f)

    # Iterate through each top-level key and write to its own file
    for key, value in data.items():
        output_file = os.path.join(output_dir, f"{key}.json")
        with open(output_file, "w") as out:
            json.dump(value, out, indent=4)
        print(f"Wrote {output_file}")

# Example usage
split_json("v2_mscoco_train2014_annotations.json")
