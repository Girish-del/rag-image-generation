import json

# Specify the input and output file paths
input_file = 'vqa_eval_stratified.jsonl'  # replace with your jsonl file path
output_file = 'vqatrain.json'  # replace with your desired json file path

# Read the jsonl file and convert to a list of dictionaries
data = []
with open(input_file, 'r', encoding='utf-8') as f:
    for line in f:
        data.append(json.loads(line.strip()))

# Write the list of dictionaries to a json file
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=4)
    

print(f"Converted {input_file} to {output_file}")