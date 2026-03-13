#!/usr/bin/env python3
import json
from pathlib import Path
import shutil
import sys

# Configure paths and prefixes
FILE = Path("/Users/ashutoshkumbhar/Development/SML-Project/multimodal-adaptation/rag/vqatest.json")
OLD_PREFIX = "VQAv2/train2014/"
NEW_PREFIX = "vaq-data/"

if not FILE.exists():
    print(f"File not found: {FILE}", file=sys.stderr)
    raise SystemExit(1)

tmp_file = FILE.with_suffix(".json.tmp")
backup_file = FILE.with_suffix(".json.bak")

changed = 0

# Read the full JSON file (expecting a list or dict)
with FILE.open("r", encoding="utf-8") as fin:
    try:
        data = json.load(fin)
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}", file=sys.stderr)
        raise SystemExit(1)

# Handle both list and dict formats
if isinstance(data, list):
    for obj in data:
        if isinstance(obj, dict):
            img = obj.get("image_path")
            if isinstance(img, str) and img.startswith(OLD_PREFIX):
                obj["image_path"] = NEW_PREFIX + img[len(OLD_PREFIX):]
                changed += 1
elif isinstance(data, dict):
    img = data.get("image_path")
    if isinstance(img, str) and img.startswith(OLD_PREFIX):
        data["image_path"] = NEW_PREFIX + img[len(OLD_PREFIX):]
        changed += 1
else:
    print("Unsupported JSON structure (expected list or dict)", file=sys.stderr)
    raise SystemExit(1)

# Write updated data to a temporary file
with tmp_file.open("w", encoding="utf-8") as fout:
    json.dump(data, fout, ensure_ascii=False, indent=2)

# Make a backup and replace the original atomically
shutil.move(str(FILE), str(backup_file))
shutil.move(str(tmp_file), str(FILE))

print(f"Updated {changed} image_path entries.")
print(f"Original backed up to: {backup_file}")
