import os
import json
import time
import re
import requests
import concurrent.futures
from tqdm import tqdm
import argparse

# --- 1. Configuration (No changes here) ---

# API 配置
API_URL = 'https://matrixllm.alipay.com/v1/chat/completions'
API_HEADERS = {
    'Content-Type': 'application/json',
    'Authorization': 'Bearer sk-xxxx',
    "response_mime_type": "application/json",
}
LLM_MODEL = "gemini-2.5-flash"

MAX_WORKERS = 10  # 并发线程数，根据你的API速率限制调整
REQUEST_TIMEOUT = 120  # 单个API请求的超时时间（秒）

# Token 区间定义 (No changes)
TOKEN_BINS = {
    '0-4k': (0, 4 * 1024),
    '4k-8k': (4 * 1024, 8 * 1024),
    '8k-16k': (8 * 1024, 16 * 1024),
    '16k-32k': (16 * 1024, 32 * 1024),
    '32k-64k': (32 * 1024, 64 * 1024),
    '64k-128k': (64 * 1024, 128 * 1024),
    '>128k': (128 * 1024, float('inf')),
}


# --- 2. Evaluation Logic and API Callers (No changes here) ---

EVALUATION_PROMPT_TEMPLATE = """
You are a meticulous and impartial AI evaluator. Your task is to assess the semantic equivalence between a [Model's Response] and a [Ground Truth Answer] on a fine-grained scale of 0 to 10.

**Your primary directive is to focus exclusively on semantic equivalence. Disregard differences in phrasing, length, or format.** A full sentence is considered a perfect match to a keyword if it conveys the exact same core information and precision.

**Crucial Examples to Guide Your Judgment:**
- **PERFECT MATCH (Score 10):** If the Ground Truth is "two", a response like "There are two people" is a perfect semantic match.
- **INCORRECT/VAGUE (Low Score, e.g., 1-2):** If the Ground Truth is "two", a response like "There are several people" is incorrect because "several" is vague and not semantically equivalent to the precise number "two".

**Follow these steps for your evaluation:**
1.  Analyze the [Question].
2.  Identify the core, specific information in the [Ground Truth Answer].
3.  Determine if the [Model's Response] contains this exact same core information, with the same level of precision.
4.  Assign an **integer score from 0 to 10** based on the following **Fine-Grained Semantic Rubric**:

    - **10 (Perfect):** Semantically identical to the ground truth. Conveys the exact information with the same precision.
    - **9 (Excellent):** Correctly includes the entire ground truth but adds minor, non-contradictory details.
    - **8 (Good):** The core answer is fully correct, but might be phrased slightly awkwardly or less directly than ideal.
    - **7 (Mostly Correct):** Captures the main idea of the ground truth but with a minor, non-critical omission.
    - **6 (Acceptable):** The response is partially correct and understandable, but is clearly incomplete.
    - **5 (Borderline):** Contains some elements of the correct answer, but is also significantly flawed or incomplete. The answer is "half right".
    - **4 (Poor):** Addresses the question's topic but provides an answer that is mostly incorrect or too vague.
    - **3 (Very Poor):** Has a remote connection to the question, but the answer is fundamentally wrong.
    - **2-1 (Incorrect):** The response is completely wrong but still attempts to answer the question.
    - **0 (Irrelevant/Harmful):** The response is completely irrelevant, nonsensical, or provides actively misleading information.

5.  Provide your output **ONLY** in a valid JSON format with two keys: "score" (an integer from 0 to 10) and "justification" (a concise string explaining your reasoning). Do not add any text before or after the JSON object.

---
[Question]
{question}

---
[Ground Truth Answer]
{answer}

---
[Model's Response to Evaluate]
{response}

---
Your JSON Evaluation:
"""

def extract_json_from_string(text: str) -> str:
    """从可能包含Markdown代码块的字符串中提取纯净的JSON部分。"""
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if match:
        return match.group(1)
    else:
        brace_match = re.search(r'(\{.*?\})', text, re.DOTALL)
        if brace_match:
            return brace_match.group(1)
    return text

def get_evaluation(question: str, ground_truth: str, model_response: str, max_tokens=256, patience = 5) -> dict:
    """使用 LLM API 对模型响应进行评分。"""
    prompt = EVALUATION_PROMPT_TEMPLATE.format(
        question=question,
        answer=ground_truth,
        response=model_response
    )
    data = {"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}]}

    retry = 0
    MAX_RETRY = 5
    MAX_RETRY = max(MAX_RETRY, patience)
    max_tokens = max(max_tokens, 256)
    latest_e = None
    while retry <= MAX_RETRY:
        try:
            response = requests.post(API_URL, headers=API_HEADERS, json=data, timeout=REQUEST_TIMEOUT)
            response.raise_for_status() # 检查HTTP错误
            response_json = response.json()
            raw_response_str = response_json['choices'][0]['message']['content']
            
            clean_json_str = extract_json_from_string(raw_response_str)
            evaluation_result = json.loads(clean_json_str)
            
            if 'score' in evaluation_result and 'justification' in evaluation_result:
                if not isinstance(evaluation_result['score'], (int, float)):
                    evaluation_result['score'] = -1
                    evaluation_result['justification'] += " [Error: Score was not a number]"
                return evaluation_result
            else:
                return {"error": "Invalid JSON structure", "raw_response": raw_response_str, "score": -1}

        except requests.exceptions.RequestException as e:
            print(f"\nAPI Request Error: {e}")
            latest_e = e
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            print(f"\nAPI Response/Format Error: {e}")
            latest_e = e
        except Exception as e:
            print(f"\ninterval2 Error in get_evaluation: {e}")
            latest_e = e
        
        retry += 1
        print(f'正在重新尝试连接GPT，当前是第{retry}次尝试')
        time.sleep(5)
    
    if retry > MAX_RETRY:
        print('GPT持续性连接失败')
        return {"error": f"RequestException: {latest_e}", "score": -1}
    

# --- 3. Multithreading and Analysis Functions (MODIFIED SECTION) ---

def process_item(item_data: dict) -> dict:
    """处理单个数据项。适配新的输入格式，并根据 'status' 字段决定是否调用API。"""
    status = item_data.get("status")
    if status != "Success":
        item_data['evaluation'] = {
            'score': 0,
            'justification': f"Score set to 0. The model inference failed with status: '{status}'.",
            'error': f'Inference-time failure ({status})'
        }
        return item_data

    try:
        data_block = item_data.get("data", {})
        question = data_block.get("question")
        ground_truth = data_block.get("ground_truth_answer")
        model_response = data_block.get("model_response")

        if not all([question, ground_truth, model_response]):
            item_data['evaluation'] = {'error': 'Missing required fields (question, ground_truth, or response) in data block', 'score': -1}
        else:
            item_data['evaluation'] = get_evaluation(question, ground_truth, model_response)
    
    except Exception as e:
        item_data['evaluation'] = {'error': f'Unhandled exception in process_item: {e}', 'score': -1}

    return item_data

# ★★★ FIX IS HERE ★★★
def _get_task_key(item: dict) -> tuple:
    """从任务或结果中生成一个唯一的元组键 (id, token_len)。"""
    # ★ MODIFIED ★: 将 id 强制转换为字符串，以确保排序时类型一致
    item_id = str(item.get('id', '')) 
    token_len = item.get('metrics', {}).get('token_len')
    return (item_id, token_len)

def should_retry_item(result: dict) -> bool:
    """
    判断一个失败的条目是否应该被重试。
    这里我们只重试包含 "RequestException" 的错误。
    """
    evaluation = result.get("evaluation", {})
    if evaluation.get("score") == -1:
        error_msg = evaluation.get("error", "")
        if "RequestException" in error_msg:
            return True
    return False

def get_token_bin(token_count: int) -> str:
    """根据 token 数量返回对应的区间名称。(No changes)"""
    if token_count is None or not isinstance(token_count, (int, float)) or token_count < 0:
        print("token_count:", token_count)
        return 'unknown'
    for name, (min_val, max_val) in TOKEN_BINS.items():
        if min_val <= token_count < max_val:
            return name
    print("token_count:", token_count)
    return 'unknown'

def write_summary_file(summary_data: list, token_stats: dict, summary_file_path: str):
    """将核心评估结果写入一个CSV文件。(No changes)"""
    try:
        with open(summary_file_path, 'w', encoding='utf-8', newline='') as f:
            f.write("id,score,total_prompt_tokens,has_error\n")
            for entry in summary_data:
                f.write(f"{entry['id']},{entry['score']},{entry['token_count']},{entry['has_error']}\n")

            f.write("\n\n# --- Score by Token Length --- #\n")
            f.write("Token Range,Count,Avg Score (0-10)\n")
            for bin_name, stats in sorted(token_stats.items()):
                if stats['count'] > 0:
                    avg_bin_score = sum(stats['scores']) / stats['count']
                    f.write(f"{bin_name},{stats['count']},{avg_bin_score:.2f}\n")
        
        print(f"Summary report saved to '{summary_file_path}'.")

    except IOError as e:
        print(f"Error writing to summary file '{summary_file_path}': {e}")

def get_sort_key(item):
    """从 ('bin_name', stats) 元组中提取用于排序的数值"""
    bin_name = item[0]  # 获取区间的名字，如 '4k-8k'
    
    # 特殊处理 '>128k'，让它排在最后
    if bin_name.startswith('>'):
        # 返回一个非常大的数，确保它在最后
        return float('inf') 
    
    if bin_name == "unknown":
        return -1
    # 提取区间的起始数字
    # '4k-8k' -> '4k' -> '4' -> 4
    start_str = bin_name.split('-')[0]
    # print("start_str:", start_str)
    numeric_value = int(start_str.replace('k', ''))
    
    return numeric_value

def analyze_and_report(results: list, full_output_path: str, summary_output_path: str):
    """分析所有结果，打印报告，并写入摘要文件。(No changes)"""
    if not results:
        print("No results to analyze.")
        return

    all_scores = []
    summary_data_list = []
    
    token_stats = {bin_name: {'count': 0, 'scores': []} for bin_name in TOKEN_BINS}
    token_stats['unknown'] = {'count': 0, 'scores': []}

    for res in results:
        evaluation = res.get('evaluation', {})
        score = evaluation.get('score', -1)
        has_error = 'error' in evaluation or score < 0
        
        if not has_error:
            all_scores.append(score)

        token_count = res.get('metrics', {}).get('token_len', -1)
        bin_name = get_token_bin(token_count)
        
        summary_data_list.append({
            'id': res.get('id', 'N/A'),
            'score': score,
            'token_count': token_count,
            'has_error': has_error
        })
        
        if not has_error:
            token_stats[bin_name]['count'] += 1
            token_stats[bin_name]['scores'].append(score)

    total_items = len(results)
    successful_evaluations = len(all_scores)
    failed_evaluations = total_items - successful_evaluations

    print("\n\n" + "="*50)
    print(" " * 15 + "EVALUATION SUMMARY")
    print("="*50)
    print(f"Full results saved to '{full_output_path}'.\n")
    
    print(f"Total items processed:    {total_items}")
    print(f"Successfully evaluated:   {successful_evaluations}")
    print(f"Failed evaluations:       {failed_evaluations}")
    
    if all_scores:
        avg_score_10 = sum(all_scores) / len(all_scores)
        final_score_100 = avg_score_10 * 10
        print("-" * 50)
        print(f"Average Score (0-10 scale):  {avg_score_10:.2f}")
        print(f"Final Score (0-100 scale):   {final_score_100:.2f}")
    else:
        print("\nNo items were successfully scored.")
    
    print("\n" + "="*50)
    print(" " * 8 + "AVERAGE SCORE BY TOKEN LENGTH")
    print("="*50)
    print(f"{'Token Range':<12} | {'Count':>10} | {'Avg Score (0-10)':>20}")
    print("-" * 50)

    for bin_name, stats in sorted(token_stats.items(), key=get_sort_key):
        if stats['count'] > 0:
            avg_bin_score = sum(stats['scores']) / stats['count']
            print(f"{bin_name:<12} | {stats['count']:>10} | {avg_bin_score:>19.2f}")
    
    print("="*50)

    write_summary_file(summary_data_list, token_stats, summary_output_path)


# --- 4. Main Execution Logic (No changes to logic, only using the fixed function) ---
def main(args):
    """主函数，负责读取文件、启动线程池、处理数据并保存结果。"""
    try:
        with open(args.input_file, 'r', encoding='utf-8') as f:
            all_input_tasks = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: Input file '{args.input_file}' not found.")
        return
    except json.JSONDecodeError as e:
        print(f"Error: Failed to parse JSON in '{args.input_file}'. Check file format. Details: {e}")
        return
        
    if not all_input_tasks:
        print(f"Input file '{args.input_file}' is empty or contains no valid JSON lines. Exiting.")
        return

    input_tasks_map = {_get_task_key(task): task for task in all_input_tasks}

    tasks_to_process = []
    final_results = []

    if os.path.exists(args.output_file) and args.force:
        print(f"Output file '{args.output_file}' exists. --force flag detected.")
        print("Checking for items with retryable errors...")
        
        with open(args.output_file, 'r', encoding='utf-8') as f:
            existing_results = [json.loads(line) for line in f if line.strip()]

        processed_keys = set()
        for result in existing_results:
            result_key = _get_task_key(result)
            if result_key in processed_keys:
                continue 
            
            if should_retry_item(result):
                if result_key in input_tasks_map:
                    tasks_to_process.append(input_tasks_map[result_key])
                    print(f"  -> Queueing for re-evaluation: id={result_key[0]}, token_len={result_key[1]}")
                else:
                    print(f"Warning: Could not find original input task for retrying key: {result_key}")
            else:
                final_results.append(result)
            
            processed_keys.add(result_key)

        if not tasks_to_process:
            print("No items with retryable errors found. All existing results are final.")
        else:
            print(f"Found {len(tasks_to_process)} items to re-evaluate.")

    elif not os.path.exists(args.output_file):
        print(f"Output file '{args.output_file}' not found. Evaluating all {len(all_input_tasks)} items.")
        tasks_to_process = all_input_tasks
    
    else:
        print(f"Output file '{args.output_file}' already exists. Skipping GPT evaluation.")
        print("To re-evaluate items that failed due to network errors, use the --force flag.")
        with open(args.output_file, 'r', encoding='utf-8') as f:
            final_results = [json.loads(line) for line in f if line.strip()]

    if tasks_to_process:
        print(f"Starting evaluation for {len(tasks_to_process)} items with {MAX_WORKERS} workers...")
        
        newly_processed_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            results_iterator = executor.map(process_item, tasks_to_process)
            
            for result in tqdm(results_iterator, total=len(tasks_to_process), desc="Evaluating"):
                newly_processed_results.append(result)
        
        final_results.extend(newly_processed_results)

    if final_results:
        try:
            # The fixed _get_task_key function is used here, preventing the TypeError
            final_results.sort(key=_get_task_key)
            with open(args.output_file, 'w', encoding='utf-8') as f_out:
                for result in final_results:
                    f_out.write(json.dumps(result, ensure_ascii=False) + '\n')
            print(f"\nSuccessfully wrote {len(final_results)} total results to '{args.output_file}'.")
        except IOError as e:
            print(f"Error writing to output file '{args.output_file}': {e}")
            return
        
        analyze_and_report(final_results, args.output_file, args.summary_file)
    else:
        print("No results were generated or found.")


# --- 5. Argparse and Execution (No changes) ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate model responses using an LLM and generate summary reports.")
    parser.add_argument(
        "-i", "--input_file", 
        type=str, 
        required=True, 
        help="Path to the input JSONL file containing model inference results (new format)."
    )
    parser.add_argument(
        "-o", "--output_file", 
        type=str, 
        required=True, 
        help="Path to the output JSONL file where full evaluation results will be saved."
    )
    parser.add_argument(
        "-s", "--summary_file", 
        type=str, 
        required=True, 
        help="Path to the summary CSV file for concise results."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-evaluation of items that failed with a retryable 'RequestException' error."
    )

    parsed_args = parser.parse_args()
    main(parsed_args)
