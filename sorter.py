import json

# Load the JSON file
with open("output/images.json", "r") as f:
    data = json.load(f)

# Sort the list of objects by "id"
sorted_data = sorted(data, key=lambda x: x.get("id", 0))

# Write back to image.json (pretty-printed)
with open("output/images.json", "w") as f:
    json.dump(sorted_data, f, indent=2)
    
    

print("image.json sorted by id.")


# Load the JSON file
with open("output/annotations.json", "r") as f:
    data = json.load(f)

# Sort the list of objects by "id"
sorted_data = sorted(data, key=lambda x: x.get("id", 0))
print(len(sorted_data))

# Write back to image.json (pretty-printed)
with open("output/annotations.json", "w") as f:
    json.dump(sorted_data, f, indent=2)