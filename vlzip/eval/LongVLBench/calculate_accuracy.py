import json
import re
from tqdm import tqdm
import argparse

def extract_choice_from_response(response):
    if not response:
        return None

    response = response.strip()

    # 模式1: 答案就在开头，例如 "A. ..." 或 "(B)..." 或 "C"
    match = re.search(r'^\s*\(?([A-Z])\)?[\s\.\)]', response)
    if match:
        return match.group(1)

    # 模式2: 寻找明确的答案标识，例如 "The answer is A", "答案是B"
    match = re.search(r'(?:is|is:|is\s*:|:|：|答案是|选项是)\s*\(?([A-Z])\)?', response, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # 模式3: 寻找一个独立的、作为单词存在的单个大写字母
    match = re.search(r'\b([A-Z])\b', response)
    if match:
        return match.group(1)

    # 模式4: 作为最后的尝试，如果字符串很短（比如只有"A"），直接返回
    if len(response) == 1 and 'A' <= response.upper() <= 'Z':
        return response.upper()

    return None

def calculate_scores(result_file_path):
    """
    从结果文件中读取选择题的答案，计算准确率。
    """
    correct_count = 0
    total_count = 0
    unparseable_count = 0
    
    failed_parses = []

    with open(result_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        if not lines:
            print("Result file is empty.")
            return

        # for line in tqdm(lines, desc="Calculating Accuracy"):
        for line in lines:
            try:
                data = json.loads(line)
                ground_truth = data.get('answer', '').strip().upper()
                model_response = data.get('response', '')
                
                if ground_truth and model_response:
                    total_count += 1
                    # 从模型回复中提取选项
                    predicted_choice = extract_choice_from_response(model_response)
                    
                    if predicted_choice:
                        # 如果提取出的选项和标准答案一致
                        if predicted_choice == ground_truth:
                            correct_count += 1
                    else:
                        # 如果无法从模型回复中提取出任何选项
                        unparseable_count += 1
                        failed_parses.append({
                            "id": data.get("id"),
                            "response": model_response,
                            "ground_truth": ground_truth
                        })
                
            except (json.JSONDecodeError, KeyError) as e:
                print(f"跳过格式错误的行: {e}")
                continue
    
    if total_count > 0:
        accuracy = (correct_count / total_count) * 100
        # print(f"\n--- 评估结果 ---")
        print(f"总计样本数: {total_count}")
        print(f"回答正确数: {correct_count}")
        print(f"无法解析数: {unparseable_count} (模型未给出明确选项)")
        print(f"准确率 (Accuracy): {accuracy:.2f}%")

        # 如果有无法解析的例子，可以打印一些出来帮助分析
        if failed_parses:
            print("\n--- 部分无法解析的回复示例 ---")
            for i, failure in enumerate(failed_parses[:5]): # 最多打印5个
                print(f"  示例 {i+1}:")
                print(f"    ID: {failure['id']}")
                print(f"    标准答案: {failure['ground_truth']}")
                print(f"    模型回复: '{failure['response']}'")
    else:
        print("没有可用于评估的有效样本。")

    print(f"----------------")
def main():
    parser = argparse.ArgumentParser(description="Calculate accuracy from model inference results.")
    parser.add_argument("--result_file", type=str, required=True, help="Path to the JSONL file containing inference results.")
    args = parser.parse_args()
    calculate_scores(args.result_file)

if __name__ == '__main__':
    main()
