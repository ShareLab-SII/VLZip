import torch
import json
import argparse
import time
from tqdm import tqdm
from PIL import ImageFile
import os

# Import handlers from the models package
from models.qwen2_5vl import Qwen2_5VL
# from models.qwen3vl import Qwen3VL
from models.vlzip import VLZip
# from models.gp import GP
# from models.longllava import LongLLaVA
# from models.mantis import Mantis
# from models.longvita import LongVITA
# from models.internvl2_5 import InternVL2_5
# from models.visionzip import VisionZip
# from models.ovis2 import Ovis2

# A mapping from model type string to the handler class
MODEL_HANDLERS = {
    "vlzip": VLZip,
    # "qwen2_5vl": Qwen2_5VL,
    # "gp": GP,
    # "longllava": LongLLaVA,
    # "mantis": Mantis,
    # "longvita": LongVITA,
    # "internvl2_5": InternVL2_5,
    # "visionzip": VisionZip,
    # "ovis2": Ovis2,
}

# Allow loading of potentially truncated image files
ImageFile.LOAD_TRUNCATED_IMAGES = True

def get_length_category(token_len: int) -> str:
    """Categorizes a token length into predefined buckets."""
    if token_len is None:
        return "Unknown"
    if token_len <= 4096:
        return "0-4k"
    elif token_len <= 8192:
        return "4k-8k"
    elif token_len <= 16384:
        return "8k-16k"
    elif token_len <= 32768:
        return "16k-32k"
    elif token_len <= 65536:
        return "32k-64k"
    elif token_len <= 131072:
        return "64k-128k"
    else:
        return ">128k"

def main(args):
    """
    Main function to run resumable inference and benchmarking on multi-modal models.
    """
    # --- 1. Setup ---
    print(f"PyTorch CUDA devices available: {torch.cuda.device_count()}")
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available. Benchmarking on CPU, memory stats will be meaningless.")

    if args.model_type not in MODEL_HANDLERS:
        raise ValueError(f"Unknown model type: {args.model_type}. Available: {list(MODEL_HANDLERS.keys())}")

    # --- 2. Load existing results to support resuming ---
    processed_ids = set()
    if os.path.exists(args.output_path):
        print(f"Found existing results file at: {args.output_path}. Will attempt to resume.")
        try:
            with open(args.output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        # Ensure line is not empty before parsing
                        if line.strip():
                            data = json.loads(line)
                            processed_ids.add(data['id'])
                    except (json.JSONDecodeError, KeyError) as e:
                        print(f"Warning: Skipping corrupted or invalid line in results file: {line.strip()} | Error: {e}")
            print(f"Successfully loaded {len(processed_ids)} IDs of already processed samples. They will be skipped.")
        except Exception as e:
            print(f"Error reading existing results file: {e}. Starting from scratch.")
            processed_ids = set() # Reset on read error

    # --- 3. Load model and data ---
    handler_class = MODEL_HANDLERS[args.model_type]
    # print("args.use_chunking:", args.use_chunking)
    model_handler = handler_class(model_path=args.model_path)
    print(f"Loading model: {args.model_path}")
    model_handler.load_model()
    print("Model loaded successfully.")

    try:
        with open(args.test_file_path, 'r', encoding='utf-8') as infile:
            test_data = [json.loads(line) for line in infile]
    except (json.JSONDecodeError, UnicodeDecodeError):
        with open(args.test_file_path, 'r', encoding='utf-8') as infile:
            test_data = json.load(infile)
    print(f"Found {len(test_data)} total test samples.")
    
    # Filter out already processed samples from the main list
    unprocessed_data = [sample for sample in test_data if sample.get("id") not in processed_ids]
    if len(unprocessed_data) == 0:
        print("All samples have already been processed. Exiting.")
        return
    print(f"Starting run for {len(unprocessed_data)} remaining samples.")


    # --- 4. Warm-up Run ---
    if unprocessed_data:
        print("\n--- Running a warm-up inference run ---")
        try:
            warmup_sample = unprocessed_data[0]
            warmup_inputs = model_handler.prepare_input(warmup_sample)
            if warmup_inputs:
                _ = model_handler.predict(warmup_inputs)
                print("--- Warm-up complete. Starting main run. ---\n")
            else:
                print("--- WARNING: Could not prepare input for warm-up. ---\n")
        except Exception as e:
            print(f"--- WARNING: Warm-up run failed: {e}. ---\n")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- 5. Main Inference and Benchmarking Loop ---
    # Use 'a' for append mode, which creates the file if it doesn't exist.
    with open(args.output_path, 'a', encoding='utf-8') as outfile:
        for sample in tqdm(unprocessed_data, desc=f"Running on {args.model_type}"):
            sample_id = sample.get("id", "N/A")
            
            # This check is now implicitly handled by pre-filtering `unprocessed_data`,
            # but we keep it as a safeguard.
            if sample_id in processed_ids:
                continue

            model_response = "ERROR: SKIPPED"
            inference_time_s = -1.0
            peak_memory_gb = -1.0
            status = "Skipped"

            model_inputs = model_handler.prepare_input(sample)
            
            if model_inputs is None:
                status = "InputError"
                model_response = "ERROR: INPUT_PREPARATION_FAILED"
            else:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                
                try:
                    start_time = time.perf_counter()
                    model_response = model_handler.predict(model_inputs)
                    end_time = time.perf_counter()
                    
                    inference_time_s = end_time - start_time
                    if torch.cuda.is_available():
                        peak_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    status = "Success"
                except RuntimeError as e:
                    tqdm.write(f"\n--- RUNTIME ERROR for ID: {sample_id} | Details: {e} ---")
                    status = "OOM" if "out of memory" in str(e).lower() else "RuntimeError"
                    model_response = f"ERROR: {status}"
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                except Exception as e:
                    tqdm.write(f"\n--- UNEXPECTED ERROR for ID: {sample_id} | Details: {e} ---")
                    status = "UnexpectedError"
                    model_response = f"ERROR: {status}"

            # --- 6. Assemble and Save the Result Immediately ---
            token_len = sample.get("total_prompt_tokens")
            
            result = {
                "id": sample_id,
                "model_type": args.model_type,
                "status": status,
                "metrics": {
                    "token_len": token_len if token_len is not None else -1,
                    "length_category": get_length_category(token_len),
                    "inference_time_s": round(inference_time_s, 4),
                    "peak_memory_gb": round(peak_memory_gb, 2),
                },
                "data": {
                    "question": sample.get("qas", [{}])[0].get("question"),
                    "ground_truth_answer": sample.get("qas", [{}])[0].get("answer"),
                    "model_response": model_response,
                }
            }
            # Write the JSON object as a single line and flush to ensure it's written to disk
            outfile.write(json.dumps(result, ensure_ascii=False) + '\n')
            outfile.flush()

    print(f"\nRun complete. All results are saved in {args.output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Resumable Multi-Modal Inference and Benchmarking Runner")
    parser.add_argument("--model_type", type=str, required=True, choices=list(MODEL_HANDLERS.keys()), help="The type of model to run.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model directory.")
    parser.add_argument("--test_file_path", type=str, default='/path/to/MultiLeadved_Data/jsons/QA_Task_Test.json', help="Test data file path (JSON or JSONL).")
    parser.add_argument("--output_path", type=str, default="./run_results.jsonl", help="Path to save the results. The script will append to this file if it exists.")
    parser.add_argument("--use_chunking", type=bool, default=True)
    

    args = parser.parse_args()
    main(args)