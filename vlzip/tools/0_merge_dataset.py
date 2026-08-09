import yaml
import json
import argparse
import os
import re
import random
from tqdm import tqdm

def load_data_from_file(file_path):
    """
    Smartly loads data from a file, detecting if it's JSON or JSONL.
    """
    print(f"  Attempting to load data from: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Try loading as a single JSON object (likely a list)
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"  Successfully loaded as standard JSON. Found {len(data)} records.")
        return data
    except json.JSONDecodeError:
        print(f"  Could not load as standard JSON, attempting to load as JSONL (line-by-line).")
        # If it fails, assume it's JSONL
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        print(f"    Warning: Skipping malformed JSON line: {line.strip()}")
        print(f"  Successfully loaded as JSONL. Found {len(data)} records.")
        return data

def apply_sampling(data, strategy):
    """
    Applies the given sampling strategy to the data list.
    """
    total_records = len(data)
    
    if strategy == "all":
        print(f"  Strategy 'all': taking all {total_records} records.")
        return data

    # Regex to parse strategies like "first:5%" or "random:10%"
    match = re.match(r"^(first|random|end):(\d+)%$", strategy)
    if not match:
        raise ValueError(f"Invalid sampling strategy: '{strategy}'. Use 'all', 'first:X%', or 'random:X%'.")

    method, percentage_str = match.groups()
    percentage = int(percentage_str) / 100.0
    num_to_sample = int(total_records * percentage)

    if method == "first":
        print(f"  Strategy 'first:{percentage_str}%': taking the first {num_to_sample} of {total_records} records.")
        return data[:num_to_sample]
    
    if method == "random":
        print(f"  Strategy 'random:{percentage_str}%': taking a random sample of {num_to_sample} of {total_records} records.")
        if num_to_sample > total_records:
            print("  Warning: Sample size is larger than dataset size. Taking all records.")
            num_to_sample = total_records
        return random.sample(data, num_to_sample)
    
    if method == "end":
        print(f"  Strategy 'end:{percentage_str}%': taking the end {num_to_sample} of {total_records} records.")
        return data[-num_to_sample:]
    
    return []


def merge_and_sample(config_path, output_path):
    """
    Main function to read YAML config, process datasets, and write the merged output.
    """
    print(f"Loading dataset configurations from: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Filter out any empty/commented out entries that might appear as None
    dataset_configs = [d for d in config.get('datasets', []) if d is not None and 'json_path' in d]
    
    if not dataset_configs:
        print("No valid dataset configurations found in the YAML file.")
        return

    merged_data = []
    
    print(f"\nFound {len(dataset_configs)} datasets to process.")
    
    # Use tqdm for a nice progress bar
    for dataset_info in tqdm(dataset_configs, desc="Processing datasets"):
        json_path = dataset_info['json_path']
        strategy = dataset_info.get('sampling_strategy', 'all')
        
        tqdm.write(f"\n--- Processing: {os.path.basename(json_path)} ---")
        
        try:
            # 1. Load data
            data = load_data_from_file(json_path)
            if not data:
                tqdm.write("  Skipping this file as no data was loaded.")
                continue

            # 2. Apply sampling
            sampled_data = apply_sampling(data, strategy)
            
            # 3. Extend the master list
            merged_data.extend(sampled_data)
            tqdm.write(f"  Added {len(sampled_data)} records to the merged list.")
            
        except FileNotFoundError as e:
            tqdm.write(f"  ERROR: {e}. Skipping this dataset.")
        except Exception as e:
            tqdm.write(f"  An unexpected error occurred while processing {json_path}: {e}. Skipping.")

    print("\n--- Merging Complete ---")
    print(f"Total number of records collected: {len(merged_data)}")

    print(f"Writing merged data to: {output_path}")
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2, ensure_ascii=False)
        
    print("Done!")

if __name__ == "__main__":
    # Set up argument parser for command-line usage
    config_path = "/path/to/VLZip/vlzip/scripts/data/doc-750k_less_than_128k.yaml"
    output_path = "/path/to/jsons/doc-750k_less_than_128k.jsonl"
   
    # For reproducible random sampling
    random.seed(42)
    
    merge_and_sample(config_path, output_path)
