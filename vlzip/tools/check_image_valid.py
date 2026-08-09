import json
import os
import argparse
from tqdm import tqdm
import cv2  # OpenCV for video processing
from PIL import Image, UnidentifiedImageError # Pillow for image processing

# --- 复用自您提供的脚本 ---
def smart_load_json(file_path):
    """
    以节省内存的方式从 JSON 或 JSONL 文件中加载数据。
    此函数使用生成器（generator），一次只产出一项数据，并能自动检测文件格式。
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"错误：找不到文件 {file_path}")

    if file_path.endswith(".jsonl"):
        print(f"正在以 JSONL (逐行) 格式读取: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        print(f"警告：跳过第 {i+1} 行的格式错误JSON")
    elif file_path.endswith(".json"):
        print(f"正在以标准 JSON 格式读取: {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        yield item
                else:
                    print(f"错误：JSON文件内容不是一个列表（list）。")
                    return
        except json.JSONDecodeError as e:
            print(f"错误：无法解析JSON文件。 {e}")
            return
    else:
        raise ValueError("文件格式无效。请输入 .json 或 .jsonl 文件。")

# --- 新增的媒体验证函数 ---

def check_image(file_path):
    """尝试打开并加载一张图片，验证其是否损坏。"""
    try:
        with Image.open(file_path) as img:
            img.load()  # 强制读取图像数据，捕获延迟的错误
        return True
    except (IOError, UnidentifiedImageError, SyntaxError) as e:
        # IOError: 文件无法读取
        # UnidentifiedImageError: 文件格式无法识别
        # SyntaxError: 如损坏的PNG文件可能引发
        print(f"警告：无法验证图片 {os.path.basename(file_path)}: {e}")
        return False

def check_video(file_path):
    """尝试打开一个视频文件，验证其是否可读。"""
    cap = None
    try:
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            # print(f"警告：无法打开视频文件 {os.path.basename(file_path)}")
            return False
        # （可选）可以读取一帧以进行更严格的检查
        # ret, frame = cap.read()
        # if not ret:
        #     return False
        return True
    except Exception as e:
        # print(f"警告：处理视频 {os.path.basename(file_path)} 时出错: {e}")
        return False
    finally:
        if cap is not None:
            cap.release()

def get_media_type(filename):
    """根据文件扩展名判断媒体类型。"""
    if not isinstance(filename, str):
        return 'unknown'
    ext = os.path.splitext(filename.lower())[1]
    image_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp']
    video_exts = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.webm']
    if ext in image_exts:
        return 'image'
    if ext in video_exts:
        return 'video'
    return 'unknown'

def verify_media_content(json_file_path, media_folder_path):
    """
    主函数，用于验证媒体文件是否可以被成功打开和读取。
    """
    base_path = os.path.splitext(json_file_path)[0]
    verified_file_path = f"{base_path}_verified.jsonl"
    corrupt_file_path = f"{base_path}_corrupt.jsonl"
    
    stats = {
        'total_entries': 0,
        'verified_entries': 0,
        'corrupt_entries': 0,
        'total_media_checked': 0,
        'corrupt_media_count': 0,
        'corrupt_files_sample': set()
    }

    try:
        with open(verified_file_path, 'w', encoding='utf-8') as verified_f, \
             open(corrupt_file_path, 'w', encoding='utf-8') as corrupt_f:
            
            data_generator = smart_load_json(json_file_path)
            
            print("开始验证媒体文件内容...")
            for item in tqdm(data_generator, desc="正在验证", unit=" 条"):
                stats['total_entries'] += 1
                
                # --- 1. 收集所有媒体文件 ---
                all_media_files = []
                # 兼容 "image", "images", "video", "videos" 等多种键名
                for key in ["image", "images", "video", "videos"]:
                    media = item.get(key, [])
                    if isinstance(media, str):
                        all_media_files.append(media)
                    elif isinstance(media, list):
                        all_media_files.extend(media)
                
                if not all_media_files:
                    # 没有媒体文件，视为已验证
                    stats['verified_entries'] += 1
                    verified_f.write(json.dumps(item, ensure_ascii=False) + '\n')
                    continue

                # --- 2. 逐一验证媒体文件 ---
                is_item_corrupt = False
                corruption_details = []

                for media_file in all_media_files:
                    if not media_file or not isinstance(media_file, str):
                        continue

                    stats['total_media_checked'] += 1
                    full_path = os.path.join(media_folder_path, media_file)

                    if not os.path.exists(full_path):
                        is_item_corrupt = True
                        corruption_details.append({'file': media_file, 'reason': 'File not found'})
                        stats['corrupt_files_sample'].add(f"{media_file} (Missing)")
                        continue
                    
                    media_type = get_media_type(media_file)
                    is_valid = False
                    if media_type == 'image':
                        is_valid = check_image(full_path)
                    elif media_type == 'video':
                        is_valid = check_video(full_path)
                    else:
                        # 对于未知类型，我们暂时标记为有效，或您可以选择标记为问题
                        is_valid = True 

                    if not is_valid:
                        is_item_corrupt = True
                        corruption_details.append({'file': media_file, 'reason': 'Corrupt or unreadable'})
                        if len(stats['corrupt_files_sample']) < 20:
                           stats['corrupt_files_sample'].add(f"{media_file} (Corrupt)")

                # --- 3. 根据验证结果分类写入文件 ---
                if is_item_corrupt:
                    stats['corrupt_entries'] += 1
                    stats['corrupt_media_count'] += len([d for d in corruption_details if d['reason'] != 'File not found'])
                    problem_item = item.copy()
                    problem_item['corruption_details'] = corruption_details
                    corrupt_f.write(json.dumps(problem_item, ensure_ascii=False) + '\n')
                else:
                    stats['verified_entries'] += 1
                    verified_f.write(json.dumps(item, ensure_ascii=False) + '\n')

    except (FileNotFoundError, ValueError) as e:
        print(e)
        return
    except ImportError:
        print("\n错误：缺少必要的库。请运行 'pip install Pillow opencv-python' 安装。")
        return

    # --- 4. 打印最终的统计摘要 ---
    print("\n" + "="*20 + " 媒体内容验证摘要 " + "="*20)
    if stats['total_entries'] == 0:
        print("未处理任何数据。请检查输入文件是否正确或为空。")
        return

    print(f"总共处理数据条目数: {stats['total_entries']}")
    print(f"所有媒体文件均可读的条目数: {stats['verified_entries']} -> 已保存至 {verified_file_path}")
    print(f"包含损坏/缺失媒体的条目数: {stats['corrupt_entries']} -> 已保存至 {corrupt_file_path}")
    
    print("\n媒体文件统计:")
    print(f"  - 总共检查的媒体文件数: {stats['total_media_checked']}")
    print(f"  - 其中，发现损坏或无法读取的文件数: {stats['corrupt_media_count']}")

    if stats['corrupt_files_sample']:
        print("\n损坏或缺失文件示例 (最多显示20个):")
        for f in sorted(list(stats['corrupt_files_sample'])):
            print(f"  - {f}")
    
    print("\n验证完成。")
    print("="*64)

if __name__ == "__main__":
    # 使用 argparse 使其成为一个更灵活的命令行工具
    

    # ---- 或者，您可以像之前一样硬编码路径进行测试 ----
    json_file = "/path/to/jsons/llava-ov-single_image-all_valid.jsonl"
    media_folder = "/path/to/lmms-lab/LLaVA-OneVision-Images"
    verify_media_content(json_file, media_folder)
    # ---------------------------------------------------