import json
import sys
from tqdm import tqdm

def convert_json_to_jsonl(json_path, jsonl_path):
    """
    Converts a JSON file containing a list of objects 
    to a JSONL file where each line is a JSON object.
    """
    print(f"Loading {json_path}...")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        raise TypeError("The root of the JSON file must be a list of objects.")

    print(f"Writing to {jsonl_path}...")
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for item in tqdm(data, desc="Converting"):
            # json.dumps an object to a string, then write it with a newline
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print("Conversion complete.")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python convert_to_jsonl.py <input.json> <output.jsonl>")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    convert_json_to_jsonl(input_file, output_file)
