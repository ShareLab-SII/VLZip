import os
import json
import csv
import re

def organize_scores_to_csv(directory='.'):
    """
    Scans a directory for .json.score files, extracts dataset names, K-values, and scores,
    and organizes them into a single CSV file.
    """
    
    # 用来存储所有数据的字典，结构：{dataset_name: {k_value: score}}
    # 例如：{'cars196': {'K8': 37.83, 'K16': 40.12}}
    all_scores = {}
    
    # 用来收集所有出现过的K值，以确定CSV的列名
    all_k_values = set()

    # 正则表达式用于解析文件名，提取数据集名称和K值
    # 模式: (任意字符，非贪婪匹配) _K (一个或多个数字) _ (任意字符) .json.score
    filename_pattern = re.compile(r"^(.*?)_K(\d+)_.*\.json\.score$")

    print(f"正在扫描文件夹: {os.path.abspath(directory)}")

    # 遍历文件夹中的所有文件
    for filename in os.listdir(directory):
        match = filename_pattern.match(filename)
        
        # 如果文件名符合我们的格式
        if match:
            dataset_name = match.group(1)
            k_number = int(match.group(2))
            k_value = f"K{k_number}"
            
            all_k_values.add(k_value)
            
            filepath = os.path.join(directory, filename)
            
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                score = None
                # 优先查找 "sub_em"
                if "sub_em" in data:
                    score = data["sub_em"]
                # 如果没有，则查找包含 "acc" 的键
                elif "doc_qa" in data:
                    score = data["doc_qa"]
                else:
                    for key, value in data.items():
                        if 'acc' in key.lower():
                            score = value
                            break # 找到第一个就停止
                
                if score is not None:
                    # 如果这是第一次遇到这个数据集，先创建一个空字典
                    if dataset_name not in all_scores:
                        all_scores[dataset_name] = {}
                    
                    # 将分数存入，保留两位小数
                    all_scores[dataset_name][k_value] = f"{float(score):.2f}"
                    print(f"  - 找到: {dataset_name}, {k_value}, 分数: {all_scores[dataset_name][k_value]}")

                else:
                    print(f"  - 警告: 在文件 {filename} 中未找到 'sub_em' 或 'acc' 分数。")

            except (IOError, json.JSONDecodeError) as e:
                print(f"  - 错误: 读取或解析文件 {filename} 失败: {e}")

    # 如果没有找到任何有效数据，则退出
    if not all_scores:
        print("\n未找到任何有效的 .score 文件，程序退出。")
        return

    # --- 开始写入CSV文件 ---

    # 对K值进行自然排序 (K8, K16, K32 而不是 K16, K32, K8)
    sorted_k_values = sorted(list(all_k_values), key=lambda k: int(k.replace('K', '')))
    
    # 定义CSV的表头
    header = ['dataset'] + sorted_k_values
    
    # 定义输出文件名
    output_csv_path = os.path.join(directory, 'summary_scores.csv')

    print(f"\n正在将结果写入到: {output_csv_path}")

    with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        
        # 写入表头
        writer.writerow(header)
        
        # 按数据集名称字母顺序排序，确保每次输出结果一致
        sorted_datasets = sorted(all_scores.keys())
        
        for dataset_name in sorted_datasets:
            # 准备一行数据，第一个元素是数据集名称
            row = [dataset_name]
            scores_for_dataset = all_scores[dataset_name]
            
            # 按照排好序的K值列，依次填入分数
            for k_val in sorted_k_values:
                # 使用.get()方法，如果某个数据集缺少某个K值的分数，则填入空字符串
                score = scores_for_dataset.get(k_val, '')
                row.append(score)
            
            # 写入这一行
            writer.writerow(row)

    print("\n处理完成！CSV文件已生成。")


if __name__ == "__main__":
    # 脚本将处理其所在的当前文件夹
    path = "/path/to/eval/MMLongBench/mmlb_results/vlzip-rebuttal03_7b-h20-stage4-earlystop-lr5e-6-ve-lr2e-6"
    # path = "/path/to/eval/MMLongBench/mmlb_results/vlzip-7b-h20-stage4-earlystop-textchunksize25-text"
    organize_scores_to_csv(path)

