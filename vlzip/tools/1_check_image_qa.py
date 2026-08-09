import json
import os
from tqdm import tqdm
import argparse
import ijson

# def smart_load_json(file_path):
#     """
#     以节省内存的方式从 JSON 或 JSONL 文件中加载数据。
#     此函数使用生成器（generator），一次只产出一项数据，并能自动检测文件格式。
#     """
#     if not os.path.exists(file_path):
#         raise FileNotFoundError(f"错误：找不到文件 {file_path}")

#     if file_path.endswith(".jsonl"):
#         print(f"正在以 JSONL (逐行) 格式读取: {file_path}")
#         with open(file_path, 'r', encoding='utf-8') as f:
#             for i, line in enumerate(f):
#                 if line.strip():
#                     try:
#                         yield json.loads(line)
#                     except json.JSONDecodeError:
#                         print(f"警告：跳过第 {i+1} 行的格式错误JSON")
#     elif file_path.endswith(".json"):
#         print(f"正在以标准 JSON 格式读取: {file_path}")
#         try:
#             with open(file_path, 'r', encoding='utf-8') as f:
#                 data = json.load(f)
#                 if isinstance(data, list):
#                     for item in data:
#                         yield item
#                 else:
#                     print(f"错误：JSON文件内容不是一个列表（list）。")
#                     return
#         except json.JSONDecodeError as e:
#             print(f"错误：无法解析JSON文件。 {e}")
#             return
#     else:
#         raise ValueError("文件格式无效。请输入 .json 或 .jsonl 文件。")
def smart_load_json(file_path):
    """
    以节省内存的方式从 JSON 或 JSONL 文件中加载数据。
    此函数使用生成器（generator），一次只产出一项数据，并能自动检测文件格式。
    对于标准JSON，使用 ijson 进行流式解析以避免内存溢出。
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"错误：找不到文件 {file_path}")

    if file_path.endswith(".jsonl"):
        print(f"正在以 JSONL (逐行) 格式读取: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        print(f"警告：跳过第 {i} 行的格式错误JSON")
    elif file_path.endswith(".json"):
        # --- 内存优化关键点 ---
        # 使用 ijson.items 流式读取，'item'表示我们期望迭代JSON文件根部的数组中的每个元素
        print(f"正在以标准 JSON 格式 (流式) 读取: {file_path}")
        try:
            with open(file_path, 'rb') as f: # ijson 推荐以二进制模式打开文件
                # 假设JSON结构为 [{...}, {...}, ...]
                # ijson.items(f, 'item') 会生成这个列表中的每一个字典
                json_generator = ijson.items(f, 'item')
                for item in json_generator:
                    yield item
        except ijson.JSONError as e:
            print(f"错误：无法解析JSON文件。请确保文件是标准的JSON格式（一个对象列表）。错误信息: {e}")
            return
    else:
        raise ValueError("文件格式无效。请输入 .json 或 .jsonl 文件。")

def validate_data(json_file_path, media_folder_path):
    """
    主函数，用于验证和修复 JSON 数据。
    1. 自动修复：当有1张图片但缺少<image>占位符时，自动添加。
    2. 验证：检查媒体文件是否存在和占位符一致性。
    3. 分类：将有效、已修复和有问题的数据分别处理。
    """
    base_path = os.path.splitext(json_file_path)[0]
    valid_file_path = f"{base_path}_valid.jsonl"
    problem_file_path = f"{base_path}_problems.jsonl"
    
    # 初始化统计数据，新增'repaired_entries'
    stats = {
        'total_entries': 0,
        'valid_entries': 0,
        'repaired_entries': 0, # 新增：用于统计被修复的条目数
        'problem_entries': 0,
        'issues': {
            'missing_media': 0,
            'token_mismatches': 0,
            'gpt_media_tokens': 0,
        },
        'missing_files_sample': set(),
        'media_types': {'image': 0, 'video': 0, 'mixed': 0, 'none': 0}
    }
    
    with open(valid_file_path, 'w', encoding='utf-8') as valid_f, \
         open(problem_file_path, 'w', encoding='utf-8') as problem_f:
        
        try:
            data_generator = smart_load_json(json_file_path)
            
            print("开始处理数据条目...")
            for item in tqdm(data_generator, desc="正在验证", unit=" 条"):
                stats['total_entries'] += 1
                problems = []
                is_repaired = False # 标记此条目是否被修复
                
                # --- 步骤 1: 统计媒体文件 ---
                media_info = {
                    'image': item.get("image", item.get("images", [])),
                    'video': item.get("video", item.get("videos", []))
                }
                
                for media_type in media_info:
                    if isinstance(media_info[media_type], str):
                        media_info[media_type] = [media_info[media_type]]
                    elif not isinstance(media_info[media_type], list):
                        media_info[media_type] = []
                
                media_counts = {k: len(v) for k, v in media_info.items()}
                
                # --- 步骤 2: 检查并尝试修复占位符 ---
                qas_list = item["qas"]
                context = item["context"]
                human_value_final = context + " ".join([qa.get("question", "") for qa in qas_list if qa.get("question")])                
                
                # --- 步骤 3: 验证修复后或原始数据 ---
                # 检查媒体文件是否存在
                if media_folder_path:
                    missing_files = []
                    for files in media_info.values():
                        for media_file in files:
                            if not media_file: continue
                            media_path = os.path.join(media_folder_path, media_file)
                            if not os.path.exists(media_path):
                                missing_files.append(media_file)
                    if missing_files:
                        problems.append({'type': 'missing_files', 'files': missing_files})
                        if len(stats['missing_files_sample']) < 10:
                            stats['missing_files_sample'].update(missing_files)

                # 重新统计修复后的占位符，并进行最终验证
                
                actual_counts_final = {
                    'image': human_value_final.count("<image>"),
                    'video': human_value_final.count("<video>")
                }

                # 合并媒体类型统计
                active_media = [k for k, v in media_counts.items() if v > 0]
                if len(active_media) > 1: stats['media_types']['mixed'] += 1
                elif len(active_media) == 1: stats['media_types'][active_media[0]] += 1
                else: stats['media_types']['none'] += 1
                
                # 检查占位符与文件数是否匹配
                for media_type in ['image', 'video']:
                    if actual_counts_final[media_type] != media_counts[media_type]:
                        problems.append({
                            'type': 'token_mismatch', 'media_type': media_type,
                            'expected': media_counts[media_type], 'actual': actual_counts_final[media_type]
                        })

                # 检查GPT回复
                # if any("<image>" in c.get("value","") or "<video>" in c.get("value","") for c in conversations if c.get("from") == "gpt"):
                #     problems.append({'type': 'gpt_media_token'})
                if any("<image>" in qa.get("answer", "") or "<video>" in qa.get("answer", "") for qa in qas_list if qa.get("answer")):
                    problems.append({'type': 'gpt_media_token'})  

                # --- 步骤 4: 分类并写入文件 ---
                if not problems:
                    stats['valid_entries'] += 1
                    # 如果数据被修复过，它现在是有效的，我们把它写入valid文件
                    if is_repaired:
                        item['repaired'] = True # 可以选择性地加一个标记
                    valid_f.write(json.dumps(item, ensure_ascii=False) + '\n')
                else:
                    stats['problem_entries'] += 1
                    problem_item = item.copy()
                    problem_item['validation_problems'] = problems
                    problem_f.write(json.dumps(problem_item, ensure_ascii=False) + '\n')
                    
                    problem_types = {p['type'] for p in problems}
                    if 'missing_files' in problem_types: stats['issues']['missing_media'] += 1
                    if 'token_mismatch' in problem_types: stats['issues']['token_mismatches'] += 1
                    if 'gpt_media_token' in problem_types: stats['issues']['gpt_media_tokens'] += 1
        
        except (FileNotFoundError, ValueError) as e:
            print(e)
            return

    # --- 步骤 5: 打印最终的统计摘要 ---
    print("\n" + "="*20 + " 验证与修复摘要 " + "="*20)
    if stats['total_entries'] == 0:
        print("未处理任何数据。请检查输入文件是否正确或为空。")
        return

    print(f"总共处理条目数: {stats['total_entries']}")
    print(f"有效条目数: {stats['valid_entries']} ({stats['valid_entries']/stats['total_entries']:.2%}) -> 已保存至 {valid_file_path}")
    print(f"  - 其中，自动修复后变有效的条目数: {stats['repaired_entries']}")
    print(f"有问题条目数: {stats['problem_entries']} ({stats['problem_entries']/stats['total_entries']:.2%}) -> 已保存至 {problem_file_path}")
    
    print("\n媒体类型分布:")
    print(f"  - 仅图片: {stats['media_types']['image']}")
    print(f"  - 仅视频: {stats['media_types']['video']}")
    print(f"  - 混合媒体: {stats['media_types']['mixed']}")
    print(f"  - 无媒体: {stats['media_types']['none']}")

    print("\n问题类型统计 (一个条目可能包含多种问题):")
    print(f"  - 包含缺失媒体文件的条目数: {stats['issues']['missing_media']}")
    print(f"  - 占位符与文件数不匹配的条目数: {stats['issues']['token_mismatches']}")
    print(f"  - GPT回复中包含媒体占位符的条目数: {stats['issues']['gpt_media_tokens']}")
    
    if stats['missing_files_sample']:
        print("\n缺失文件示例 (最多显示10个):")
        for f in sorted(list(stats['missing_files_sample'])):
            print(f"  - {f}")
    print("="*60)


if __name__ == "__main__":
    import sys
    # if len(sys.argv) != 3:
    #     print("Usage: python convert_to_jsonl.py <input.json> <output.jsonl>")
    #     sys.exit(1)
        
    # json_file_path = sys.argv[1]
    # media_folder_path = sys.argv[2]
    json_file_path = "/path/to/jsons/QA_Task_Train_New_less_than_128k.json"  # Replace with your JSON file path
    media_folder_path = ""      # Replace with your media folder path
    validate_data(json_file_path, media_folder_path)
