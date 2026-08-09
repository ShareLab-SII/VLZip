import json
import os
import random
from tqdm import tqdm

def split_dataset(
    input_path,
    train_ratio=0.99,
    random_seed=42,
    encoding='utf-8'
):
    """
    读取一个 JSON 或 JSONL 文件，并将其随机划分为训练集和验证集。

    Args:
        input_path (str): 输入文件的路径。
        train_ratio (float): 训练集所占的比例，范围 (0, 1)。
        random_seed (int): 随机种子，用于保证划分的可复现性。
        encoding (str): 文件编码格式。
    """
    print(f"开始处理文件: {input_path}")
    
    # 1. 确定输出文件路径
    base, ext = os.path.splitext(input_path)
    train_path = f"{base}_train_split{ext}"
    valid_path = f"{base}_valid_split{ext}"

    print(f"训练集将保存至: {train_path}")
    print(f"验证集将保存至: {valid_path}")
    
    # 2. 根据文件类型读取数据
    try:
        if ext == '.jsonl':
            with open(input_path, 'r', encoding=encoding) as f:
                data = [json.loads(line) for line in tqdm(f, desc="读取 JSONL")]
        elif ext == '.json':
            with open(input_path, 'r', encoding=encoding) as f:
                data = json.load(f)
        else:
            print(f"错误: 不支持的文件类型 '{ext}'。仅支持 .json 和 .jsonl。")
            return
    except FileNotFoundError:
        print(f"错误: 文件未找到 {input_path}")
        return
    except Exception as e:
        print(f"读取文件时发生错误: {e}")
        return

    print(f"文件读取完毕，共 {len(data)} 条数据。")

    # 3. 设置随机种子并打乱数据
    print(f"使用随机种子 {random_seed} 打乱数据...")
    random.seed(random_seed)
    random.shuffle(data)
    
    # 4. 计算切分点并划分数据
    split_index = int(len(data) * train_ratio)
    train_data = data[:split_index]
    valid_data = data[split_index:]

    print(f"划分完成 -> 训练集: {len(train_data)} 条 | 验证集: {len(valid_data)} 条")

    # 5. 根据文件类型写入数据
    print("正在写入文件...")
    # 写入训练集
    if ext == '.jsonl':
        with open(train_path, 'w', encoding=encoding) as f:
            for item in tqdm(train_data, desc="写入训练集"):
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    elif ext == '.json':
        with open(train_path, 'w', encoding=encoding) as f:
            json.dump(train_data, f, ensure_ascii=False, indent=4)
            
    # 写入验证集
    if ext == '.jsonl':
        with open(valid_path, 'w', encoding=encoding) as f:
            for item in tqdm(valid_data, desc="写入验证集"):
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    elif ext == '.json':
        with open(valid_path, 'w', encoding=encoding) as f:
            json.dump(valid_data, f, ensure_ascii=False, indent=4)
            
    print("所有操作完成！")


# ==============================================================================
# --- 使用方法 ---
# ==============================================================================

if __name__ == "__main__":
    # 将您的数据集信息放在这里
    datasets_to_split = {
        # "VEGA_4k_a100": { #99
        #     "annotation_path": "/path/to/VEGA/zhourax977/VEGA/datas/converted/IITC_4k_train_qas_valid.jsonl",
        # },
        # "llava_ov_single_image_all_a100": {
        #     "annotation_path": "/path/to/jsons/llava-ov-single_image-all_valid.jsonl",
        # },
        # "llava_ov_ov_single_image_all_a100": {
        #     "annotation_path": "/path/to/jsons/llava-ov-ov-single_image-all_valid.jsonl",
        # },
        # "llava_ov_ov_multi_image_a100": {
        #     "annotation_path": "/path/to/M4-instruct-Json/m4_instruct_annotations_filtered_valid.jsonl",
        # },
        # "llava_ov_ov_text": {
        #     "annotation_path": "/path/to/jsons/llava-ov-ov-text-all.json",
        # },
        # "chatqa_reconstruction": {
        #     "annotation_path": "/path/to/jsons/chatqa_reconstruction-all.json",
        # }
        # "VEGA_4k_ppue": { 
        #     "annotation_path": "/path/to/VEGA/zhourax977/VEGA/datas/converted/IITC_4k_train_qas_valid.jsonl", #192421
        # },
        # "llava_ov_single_image_all_ppue": {
        #     "annotation_path": "/path/to/jsons/ppue-llava-ov-single_image-all_valid.jsonl", #2575643
        # },
        # "llava_ov_ov_single_image_all_ppue": {
        #     "annotation_path": "/path/to/jsons/ppue-llava-ov-ov-single_image-all_valid.jsonl",#1236264
        # },
        # "llava_ov_ov_multi_image_ppue": {
        #     "annotation_path": "/path/to/M4-instruct-Json/ppue_m4_instruct_annotations_filtered2_valid.jsonl", #594138
        # }
        # "long_qa":{ #95
        #     "annotation_path": "/path/to/jsons/QA_Task_Train_1_valid.jsonl"
        # },
        # "long_doc750k":{ #95
        #     "annotation_path": "/path/to/jsons/doc-750k_valid.jsonl"
        # },
        # "long_slidevqa":{ #95
        #     "annotation_path": "/path/to/jsons/train_multileaved_valid.jsonl"
        # },
        # "long_text": { #95
        #     "annotation_path": "/path/to/jsons/long-text.json"
        # },
        # "long_qa_ppue":{ #95
        #     "annotation_path": "/path/to/jsons/QA_Task_Train_New_valid.jsonl"
        # },
        # "long_doc750k_ppue":{ #95
        #     "annotation_path": "/path/to/jsons/doc-750k_valid.jsonl"
        # },
        # "long_slidevqa_ppue":{ #95
        #     "annotation_path": "/path/to/jsons/train_multileaved_valid.jsonl"
        # },
        # "long_qa_128":{ #95
        #     "annotation_path": "/path/to/jsons/QA_Task_Train_New_less_than_128k_valid.jsonl"
        # },
        # "long_doc750k_128":{ #95
        #     "annotation_path": "/path/to/jsons/doc-750k_less_than_128k_valid.jsonl"
        # },
        # "long_text_128": { #95
        #     "annotation_path": "/path/to/jsons/long-text-less_than_128k.jsonl"
        # },
        # "long_qa_128_ppue":{ #95
        #     "annotation_path": "/path/to/jsons/QA_Task_Train_New_less_than_128k_valid.jsonl"
        # },
        # "long_doc750k_128_ppue":{ #95
        #     "annotation_path": "/path/to/jsons/doc-750k_less_than_128k_valid.jsonl"
        # },
        # "long_doc750k_h20":{ #95
        #     "annotation_path": "/path/to/jsons/doc-750k_valid.jsonl"
        # },
        # "long_doc750k_128_h20":{ #95
        #     "annotation_path": "/path/to/jsons/doc-750k_less_than_128k_valid.jsonl"
        # },
        # "long_qa_ppue":{ #95
        #     "annotation_path": "/path/to/jsons/QA_Task_Train_New_valid.jsonl"
        # },
        # "long_slidevqa_ppue":{ #95
        #     "annotation_path": "/path/to/jsons/train_multileaved_valid.jsonl"
        # },
        # "long_qa_128_h20":{ #95
        #     "annotation_path": "/path/to/jsons/QA_Task_Train_New_less_than_128k_valid.jsonl"
        # },
        # "llava_ov_ov_multi_image_h20":{
        #     "annotation_path":"/path/to/M4-instruct-Json/h20_m4_instruct_annotations_filtered2_valid.jsonl"
        # },
        "llava_ov_ov_single_image_h20":{
            "annotation_path":"/path/to/jsons/h20-llava-ov-ov-single_image-all_valid.jsonl"
        }
    }

    # 设置划分比例 (例如，98% 训练集, 2% 验证集)
    # 对于百万级数据集，一个几万条的验证集已经足够了
    TRAIN_RATIO = 0.99

    # 循环处理所有数据集
    for name, info in datasets_to_split.items():
        print(f"\n==================== 正在处理: {name} ====================")
        input_file = info["annotation_path"]
        if os.path.exists(input_file):
            split_dataset(input_path=input_file, train_ratio=TRAIN_RATIO, random_seed=42)
        else:
            print(f"警告: 文件不存在，跳过 -> {input_file}")

