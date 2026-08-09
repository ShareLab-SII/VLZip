import json
import random
import logging
import re
import time
import itertools
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List, Tuple, Any
from collections.abc import Sequence
from pathlib import Path
import linecache
# import ijson

import numpy as np
import torch
from torch.utils.data import Dataset

import transformers

from . import data_list
from .rope2d import get_rope_index_25, get_rope_index_2, get_rope_index_3, get_rope_index_25_text

IGNORE_INDEX = -100

# local_rank = None
import os
local_rank = int(os.getenv("LOCAL_RANK", "0"))


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def read_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def _make_abs_paths(base: Path, files: str) -> str:
    return f"{(base / files).resolve()}"


def update_processor_pixels(processor, data_args):
    logger = logging.getLogger(__name__)

    # --- Image Processor ---
    ip = processor.image_processor
    rank0_print("=== BEFORE IMAGE PROCESSOR PARAMETERS ===")
    rank0_print(f"Image min_pixels: {getattr(ip, 'min_pixels', 'N/A')}")
    rank0_print(f"Image max_pixels: {getattr(ip, 'max_pixels', 'N/A')}")
    rank0_print(f"ip.size: {ip.size}")
    rank0_print(f"Image size (shortest_edge): {ip.size.get('shortest_edge', 'N/A')}")
    rank0_print(f"Image size (longest_edge):  {ip.size.get('longest_edge', 'N/A')}")

    if hasattr(ip, "min_pixels") and hasattr(ip, "max_pixels"):
        ip.min_pixels = data_args.min_pixels
        ip.max_pixels = data_args.max_pixels
        rank0_print(f"✅ Updated image_processor min_pixels to {data_args.min_pixels}")
        rank0_print(f"✅ Updated image_processor max_pixels to {data_args.max_pixels}")

    if hasattr(ip, "size") and isinstance(ip.size, dict):
        ip.size["shortest_edge"] = data_args.min_pixels
        ip.size["longest_edge"] = data_args.max_pixels
        rank0_print(
            f"✅ Updated image_processor size['shortest_edge'] to {data_args.min_pixels}"
        )
        rank0_print(
            f"✅ Updated image_processor size['longest_edge'] to {data_args.max_pixels}"
        )

    rank0_print("=== AFTER IMAGE PROCESSOR PARAMETERS ===")
    rank0_print(f"Image min_pixels: {getattr(ip, 'min_pixels', 'N/A')}")
    rank0_print(f"Image max_pixels: {getattr(ip, 'max_pixels', 'N/A')}")
    rank0_print(f"Image size (shortest_edge): {ip.size.get('shortest_edge', 'N/A')}")
    rank0_print(f"Image size (longest_edge):  {ip.size.get('longest_edge', 'N/A')}")

    # --- Video Processor ---
    if hasattr(processor, "video_processor") and processor.video_processor is not None:
        vp = processor.video_processor
        rank0_print("\n=== BEFORE VIDEO PROCESSOR PARAMETERS ===")
        rank0_print(f"Video min_pixels: {getattr(vp, 'min_pixels', 'N/A')}")
        rank0_print(f"Video max_pixels: {getattr(vp, 'max_pixels', 'N/A')}")
        rank0_print(f"Video min_frames: {getattr(vp, 'min_frames', 'N/A')}")
        rank0_print(f"Video max_frames: {getattr(vp, 'max_frames', 'N/A')}")
        rank0_print(f"Video fps: {getattr(vp, 'fps', 'N/A')}")
        rank0_print(
            f"Video size (shortest_edge): {vp.size.get('shortest_edge', 'N/A')}"
        )
        rank0_print(f"Video size (longest_edge):  {vp.size.get('longest_edge', 'N/A')}")

        if hasattr(vp, "min_pixels") and hasattr(vp, "max_pixels"):
            vp.min_pixels = data_args.video_min_pixels
            vp.max_pixels = data_args.video_max_pixels
            rank0_print(
                f"✅ Updated Qwen2-VL video_processor min_pixels to {data_args.video_min_pixels}"
            )
            rank0_print(
                f"✅ Updated Qwen2-VL video_processor max_pixels to {data_args.video_max_pixels}"
            )

        if hasattr(vp, "min_frames") and hasattr(vp, "max_frames"):
            vp.min_frames = data_args.video_min_frames
            vp.max_frames = data_args.video_max_frames
            rank0_print(
                f"✅ Updated video_processor min_frames to {data_args.video_min_frames}"
            )
            rank0_print(
                f"✅ Updated video_processor max_frames to {data_args.video_max_frames}"
            )

        if hasattr(vp, "fps"):
            vp.fps = data_args.video_fps
            rank0_print(f"✅ Updated video_processor fps to {data_args.video_fps}")

        if hasattr(vp, "size") and isinstance(vp.size, dict):
            vp.size["shortest_edge"] = data_args.video_min_pixels
            vp.size["longest_edge"] = data_args.video_max_pixels
            rank0_print(
                f"✅ Updated Video size (shortest_edge): {vp.size.get('shortest_edge', 'N/A')}"
            )
            rank0_print(
                f"✅ Updated Video size (longest_edge):  {vp.size.get('longest_edge', 'N/A')}"
            )

        rank0_print("=== AFTER VIDEO PROCESSOR PARAMETERS ===")
        rank0_print(f"Video min_pixels: {getattr(vp, 'min_pixels', 'N/A')}")
        rank0_print(f"Video max_pixels: {getattr(vp, 'max_pixels', 'N/A')}")
        rank0_print(f"Video min_frames: {getattr(vp, 'min_frames', 'N/A')}")
        rank0_print(f"Video max_frames: {getattr(vp, 'max_frames', 'N/A')}")
        rank0_print(f"Video fps: {getattr(vp, 'fps', 'N/A')}")
        rank0_print(
            f"Video size (shortest_edge): {vp.size.get('shortest_edge', 'N/A')}"
        )
        rank0_print(f"Video size (longest_edge):  {vp.size.get('longest_edge', 'N/A')}")

    return processor

def _build_messages_long_text(item: Dict[str, Any], base_path: Path, use_text_compression: bool = True) -> List[Dict[str, Any]]:
    # Extract and normalize images and videos
    # TODO: check long data
    
    user_content = item["input"]
    user_prompt = item["prompt"]
    if "task_id" in item and not "prompt_position" in item:
        task_id = item["task_id"] 
    chunked_input = []
    if isinstance(user_content, list):
        chunked_input = user_content
    elif isinstance(user_content, str):
        chunked_input = [user_content]
        # if "prompt_position" in data:
        #     chunked_input = [user_content]
        # else:
        #     chunked_input = split_text_with_min_length_no_strip(user_content, chunk_size)
    if use_text_compression:
        placeholders = "<|TEXT_PLACEHOLDER|>"
        chunked_text = chunked_input
    else:
        # 不压缩时，使用原始文本，chunked_text 为空
        placeholders = "\n".join(chunked_input)
        chunked_text = []
    # full_user_input = user_content + user_prompt
    assistent_content = item["output"]
    # messages.append({"role": "user", "content": [{"type": "text","text": full_user_input,}]})
    prompt_position = item.get("prompt_position", "after")
    messages = []
    if prompt_position == "after":
        messages.append({"role": "user", "content": [{"type": "text","text": placeholders + "\n" + user_prompt,}]})
    else:
        messages.append({"role": "user", "content": [{"type": "text","text": user_prompt + "\n" + placeholders,}]})
    messages.append({"role": "assistant", "content": [{"type": "text","text": assistent_content,}]})

    return messages, chunked_text

def split_text_with_min_length_no_strip(text, max_length=512):
    
    min_length=32
    chunks = []
    current_position = 0
    
    while current_position < len(text):
        target_length = max_length
        end_position = current_position + target_length
        
        if end_position >= len(text):
            chunks.append(text[current_position:])
            break

        chunk_candidate = text[current_position:end_position]
        
        strong_separators = ['. ', '? ', '! ', '\n', '。', '？', '！']
        last_strong_pos = max([chunk_candidate.rfind(sep) for sep in strong_separators])
        if last_strong_pos > 0:
            split_offset = last_strong_pos + 1 # 切分点偏移量
            final_chunk = text[current_position : current_position + split_offset]
            chunks.append(final_chunk)
            current_position += len(final_chunk)
        else:
            weak_separators = [', ', '; ', '，', '；', '：', ':']
            last_weak_pos = max([chunk_candidate.rfind(sep) for sep in weak_separators])
            if last_weak_pos > 0:
                split_offset = last_weak_pos + 1
                final_chunk = text[current_position : current_position + split_offset]
                chunks.append(final_chunk)
                current_position += len(final_chunk)
            else:
                chunks.append(chunk_candidate)
                current_position = end_position
    if len(chunks) > 1 and len(chunks[-1]) < min_length:
        last_chunk = chunks.pop()
        chunks[-1] += last_chunk
    
    return chunks

def _build_messages_long_mm_chunk_tokens(item: Dict[str, Any], base_path: Path, use_text_compression: bool = True) -> List[Dict[str, Any]]:
    # Extract and normalize images and videos
    images = item.get("image") or []
    if isinstance(images, str):
        images = [images]
    
    videos = item.get("video") or []
    if isinstance(videos, str):
        videos = [videos]

    # Build media pools with absolute paths
    image_pool = [
        {"type": "image", "image": _make_abs_paths(base_path, img)} for img in images
    ]
    video_pool = [
        {"type": "video", "video": _make_abs_paths(base_path, vid)} for vid in videos
    ]
    
    messages = []
    chunked_text = []

    context = item["context"]
    content = []
    import re
    
    text_parts = re.split(r"(<image>|<video>)", context)
    
    for seg in text_parts:
        if seg == "<image>":
            if not image_pool:
                raise ValueError(
                    "Number of <image> placeholders exceeds the number of provided images"
                )
            content.append(image_pool.pop(0))
        elif seg == "<video>":
            if not video_pool:
                raise ValueError(
                    "Number of <video> placeholders exceeds the number of provided videos"
                )
            content.append(video_pool.pop(0))
        elif seg.strip():
            # TODO: 训练脚本中有strip
            # content.append({"type": "text", "text": seg.strip()})
            if use_text_compression:
                chunked_input = [seg.strip()]
                chunked_text.extend(chunked_input)
                content.append({
                    "type": "text",
                    "text": "<|TEXT_PLACEHOLDER|>",
                })
            else:
                content.append({"type": "text", "text": seg.strip()})
            
    messages.append({"role": "user", "content": content})
    
    for conv in item["qas"]:
        question = conv["question"]
        answer = conv["answer"]
        text = question
        import re
        content = []
        # Split text by <image> or <video> placeholders while keeping delimiters
        text_parts = re.split(r"(<image>|<video>)", text)

        for seg in text_parts:
            if seg == "<image>":
                if not image_pool:
                    raise ValueError(
                        "Number of <image> placeholders exceeds the number of provided images"
                    )
                content.append(image_pool.pop(0))
            elif seg == "<video>":
                if not video_pool:
                    raise ValueError(
                        "Number of <video> placeholders exceeds the number of provided videos"
                    )
                content.append(video_pool.pop(0))
            elif seg.strip():
                # TODO: 训练脚本中有strip
                content.append({"type": "text", "text": seg.strip()})
        
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    
    # Check for unused media files
    if image_pool:
        raise ValueError(
            f"{len(image_pool)} image(s) remain unused (not consumed by placeholders)"
        )
    if video_pool:
        raise ValueError(
            f"{len(video_pool)} video(s) remain unused (not consumed by placeholders)"
        )
    
    return messages, chunked_text

def _build_messages(item: Dict[str, Any], base_path: Path, use_text_compression: bool = True) -> List[Dict[str, Any]]:
    if "conversations" not in item and "input" in item:
        return _build_messages_long_text(item, base_path, use_text_compression)
    elif "qas" in item:
        return _build_messages_long_mm_chunk_tokens(item, base_path, use_text_compression)

    images = item.get("image") or []
    if isinstance(images, str):
        images = [images]

    videos = item.get("video") or []
    if isinstance(videos, str):
        videos = [videos]

    # Build media pools with absolute paths
    image_pool = [
        {"type": "image", "image": _make_abs_paths(base_path, img)} for img in images
    ]
    video_pool = [
        {"type": "video", "video": _make_abs_paths(base_path, vid)} for vid in videos
    ]

    messages = []
    for turn in item["conversations"]:
        role = "user" if turn["from"] == "human" else "assistant"
        text: str = turn["value"]

        if role == "user":
            content = []
            # Split text by <image> or <video> placeholders while keeping delimiters
            text_parts = re.split(r"(<image>|<video>)", text)

            for seg in text_parts:
                if seg == "<image>":
                    if not image_pool:
                        raise ValueError(
                            "Number of <image> placeholders exceeds the number of provided images"
                        )
                    content.append(image_pool.pop(0))
                elif seg == "<video>":
                    if not video_pool:
                        raise ValueError(
                            "Number of <video> placeholders exceeds the number of provided videos"
                        )
                    content.append(video_pool.pop(0))
                elif seg.strip():
                    content.append({"type": "text", "text": seg.strip()})

            messages.append({"role": role, "content": content})
        else:
            # Assistant messages contain only text
            messages.append({"role": role, "content": [{"type": "text", "text": text}]})

    # Check for unused media files
    if image_pool:
        raise ValueError(
            f"{len(image_pool)} image(s) remain unused (not consumed by placeholders)"
        )
    if video_pool:
        raise ValueError(
            f"{len(video_pool)} video(s) remain unused (not consumed by placeholders)"
        )

    return messages, []


def preprocess_qwen_visual(
    sources,
    processor,
    use_text_compression: bool = True,
) -> Dict:
    if len(sources) != 1:
        raise ValueError(f"Expected 1 source, got {len(sources)}")

    source = sources[0]
    base_path = Path(source.get("data_path", ""))
    messages, chunked_text = _build_messages(source, base_path, use_text_compression)

    # full_result = processor.apply_chat_template(
    #     messages, tokenize=True, return_dict=True, return_tensors="pt"
    # )

    # chunked_inputs = None
    # if chunked_text is not None and len(chunked_text) > 0:
    #     encoder_tokenizer = processor.encoder_tokenizer
    #     chunked_inputs = encoder_tokenizer(chunked_text,max_length=1024,
    #         padding=True, truncation=True, return_tensors='pt')

    # if chunked_inputs is not None:
    #     full_result['chunked_input_ids'] = chunked_inputs.input_ids
    #     full_result['chunked_attention_mask'] = chunked_inputs.attention_mask

    chunked_inputs = None
    num_chunks_per_text = None
    if chunked_text is not None and len(chunked_text) > 0:
        chunked_inputs = processor.encode_chunked_text(chunked_text)
        num_chunks_per_text = chunked_inputs["num_chunks_per_text"]   

    full_result = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt", num_chunks_per_text=num_chunks_per_text
    )

    # total_len = full_result['input_ids'].shape[1]
    # print("total_len:", total_len)

    if chunked_inputs is not None:
        full_result['chunked_input_ids'] = chunked_inputs["padded_chunks"].input_ids
        full_result['chunked_attention_mask'] = chunked_inputs["padded_chunks"].attention_mask

    input_ids = full_result["input_ids"]
    if isinstance(input_ids, list):
        input_ids = torch.tensor(input_ids).unsqueeze(0)

    labels = torch.full_like(input_ids, IGNORE_INDEX)

    input_ids_flat = input_ids[0].tolist()
    L = len(input_ids_flat)
    pos = 0
    while pos < L:
        if input_ids_flat[pos] == 77091:
            ans_start = pos + 2
            ans_end = ans_start
            while ans_end < L and input_ids_flat[ans_end] != 151645:
                ans_end += 1
            if ans_end < L:
                labels[0, ans_start : ans_end + 2] = input_ids[
                    0, ans_start : ans_end + 2
                ]
                pos = ans_end
        pos += 1

    full_result["labels"] = labels
    full_result["input_ids"] = input_ids
    return full_result


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, processor, data_args, dataset_type = "all"):
        super(LazySupervisedDataset, self).__init__()
        
        dataset = data_args.dataset_use.split(",")
        # if dataset_type == "train":
        #     dataset = data_args.dataset_use.split(",")
        # elif dataset_type == "valid":
        #     dataset = data_args.dataset_use_valid.split(",")
        dataset_list = data_list(dataset)

        if dataset_type == "train":
            split_suffix = "_train_split"
        elif dataset_type == "valid":
            split_suffix = "_valid_split"
        else:
            split_suffix = ""

        if split_suffix:
            for data in dataset_list:
                base_name, extension = os.path.splitext(data["annotation_path"])
                data["annotation_path"] = f"{base_name}{split_suffix}{extension}"
        rank0_print(f"Loading datasets: {dataset_list}")
        self.video_max_total_pixels = getattr(
            data_args, "video_max_total_pixels", 1664 * 28 * 28
        )
        self.video_min_total_pixels = getattr(
            data_args, "video_min_total_pixels", 256 * 28 * 28
        )
        self.model_type = data_args.model_type
        if data_args.model_type == "qwen3vl":
            self.get_rope_index = get_rope_index_3
        elif data_args.model_type == "qwen2.5vl":
            self.get_rope_index = get_rope_index_25
        elif data_args.model_type == "qwen2vl":
            self.get_rope_index = get_rope_index_2
        elif data_args.model_type == "qwen2.5vl_vlzip":
            self.get_rope_index = get_rope_index_25_text
        else:
            raise ValueError(f"model_type: {data_args.model_type} not supported")

        list_data_dict = []

        for data in dataset_list:
            file_format = data["annotation_path"].split(".")[-1]
            if file_format == "jsonl":
                annotations = read_jsonl(data["annotation_path"])
            else:
                annotations = json.load(open(data["annotation_path"], "r"))
            sampling_rate = data.get("sampling_rate", 1.0)
            if sampling_rate < 1.0:
                annotations = random.sample(
                    annotations, int(len(annotations) * sampling_rate)
                )
                rank0_print(f"sampling {len(annotations)} examples from dataset {data}")
            else:
                rank0_print(f"dataset name: {data}")
            for ann in annotations:
                if isinstance(ann, list):
                    for sub_ann in ann:
                        sub_ann["data_path"] = data["data_path"]
                else:
                    ann["data_path"] = data["data_path"]
            list_data_dict += annotations

        rank0_print(f"Total {dataset_type} samples: {len(list_data_dict)}")
        #TODO:
        ####
        random.seed(42)
        #####
        random.shuffle(list_data_dict)  # Randomly shuffle the data for training
        # print("list_data_dict:", list_data_dict[0])
        # exit(0)
        rank0_print("Formatting inputs...Skip in lazy mode")
        processor = update_processor_pixels(processor, data_args)
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.data_args = data_args
        self.merge_size = getattr(processor.image_processor, "merge_size", 2)
        self.list_data_dict = list_data_dict
        self.use_text_compression = getattr(data_args, 'use_text_compression', True)

        if data_args.data_packing:
            self.item_fn = self._get_packed_item
        else:
            self.item_fn = self._get_item

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(
                sum(len(conv["value"].split()) for conv in sample["conversations"])
                + img_tokens
            )
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            #TODO
            cur_len = sum(
                len(conv["value"].split()) for conv in sample["conversations"]
            )
            cur_len = (
                cur_len if ("image" in sample) or ("video" in sample) else -cur_len
            )
            length_list.append(cur_len)
        return length_list

    @property
    def pre_calculated_length(self):
        if "num_tokens" in self.list_data_dict[0]:
            length_list = [sample["num_tokens"] for sample in self.list_data_dict]
            return np.array(length_list)
        else:
            print("No pre-calculated length available.")
            return np.array([1] * len(self.list_data_dict))

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        # i = i - i // 10 * 10 + 1
        # print(f"[DEBUG-DETAIL] Rank {torch.distributed.get_rank()} | Index: {i}", flush=True)
        num_base_retries = 3
        num_final_retries = 30

        # try the current sample first
        for attempt_idx in range(num_base_retries):
            try:
                sources = self.list_data_dict[i]
                if isinstance(sources, dict):
                    sources = [sources]
                sample = self.item_fn(sources)
                return sample
            except Exception as e:
                # sleep 1s in case it is a cloud disk issue
                print(f"[Try #{attempt_idx}] Failed to fetch sample {i}. Exception:", e)
                # exit(0)
                time.sleep(1)

        # try other samples, in case it is file corruption issue
        for attempt_idx in range(num_base_retries):
            try:
                next_index = min(i + 1, len(self.list_data_dict) - 1)
                sources = self.list_data_dict[next_index]
                if isinstance(sources, dict):
                    sources = [sources]

                sample = self.item_fn(sources)
                return sample
            except Exception as e:
                # no need to sleep
                print(
                    f"[Try other #{attempt_idx}] Failed to fetch sample {next_index}. Exception:",
                    e,
                )
                pass

        try:
            sources = self.list_data_dict[i]
            if isinstance(sources, dict):
                sources = [sources]
            sample = self.item_fn(sources)
            return sample
        except Exception as e:
            raise e

    def _get_item(self, sources) -> Dict[str, torch.Tensor]:
        # print("rank:", torch.distributed.get_rank(), "try to get item")
        data_dict = preprocess_qwen_visual(
            sources,
            self.processor,
            use_text_compression=self.use_text_compression,
        )
        # data_dict: input_ids, attention_mask, pixel_values, image_grid_thw, labels
        # print("data_dict:", data_dict)

        seq_len = data_dict["input_ids"][0].size(0)

        # print("rank:", torch.distributed.get_rank(), "seq_len:", seq_len)

        if "image_grid_thw" in data_dict:
            grid_thw = data_dict.get("image_grid_thw")
            # original_image_grid_thw = grid_thw.clone()
            if not isinstance(grid_thw, Sequence):
                grid_thw = [grid_thw]
        else:
            grid_thw = None
            # original_image_grid_thw = None
        

        if "video_grid_thw" in data_dict:
            video_grid_thw = data_dict.get("video_grid_thw")
            if not isinstance(video_grid_thw, Sequence):
                video_grid_thw = [video_grid_thw]
            second_per_grid_ts = [
                self.processor.video_processor.temporal_patch_size
                / self.processor.video_processor.fps
            ] * len(video_grid_thw)
        else:
            video_grid_thw = None
            second_per_grid_ts = None

        #TODO
        # if hasattr(self.processor, "visual_compressed_num"):
        #     visual_compressed_num = self.processor.visual_compressed_num
        #     new_hw = int(visual_compressed_num ** 0.5) * 2
        #     new_grid_thw = [grid_thw[0].clone()]
        #     new_grid_thw[0][:, 1:] = torch.tensor(new_hw)
        # else:
        #     new_grid_thw = grid_thw
        # if hasattr(self.processor, "visual_compressed_num"):
        #     visual_compressed_num = self.processor.visual_compressed_num
        #     new_hw = int(visual_compressed_num ** 0.5) * 2
        #     grid_thw[0][:, 1:] = torch.tensor(new_hw)

        # print("grid_thw:", grid_thw)
        position_ids, _ = self.get_rope_index(
            self.merge_size,
            data_dict["input_ids"],
            image_grid_thw=torch.cat(grid_thw, dim=0) if grid_thw else None,
            video_grid_thw=(
                torch.cat(video_grid_thw, dim=0) if video_grid_thw else None
            ),
            second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
            # chunk_size=self.data_args.visual_chunk_size,
            # tokens_per_chunk=self.data_args.visual_compressed_num,
        )

        # position_ids, _ = self.get_rope_index(
        #     self.merge_size,
        #     data_dict["input_ids"],
        #     image_grid_thw=torch.cat(new_grid_thw, dim=0) if grid_thw else None,
        #     video_grid_thw=(
        #         torch.cat(video_grid_thw, dim=0) if video_grid_thw else None
        #     ),
        #     second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
        # )

        data_dict["position_ids"] = position_ids
        data_dict["attention_mask"] = [seq_len]
        # data_dict["original_image_grid_thw"] = original_image_grid_thw

        # 后面几行注释掉似乎不影响模型训练，但是需要固定random.seed
        text = self.processor.tokenizer.decode(
            data_dict["input_ids"][0], skip_special_tokens=False
        )
        
        # print("text:", text)

        labels = data_dict["labels"][0]
        labels = [
            tid if tid != -100 else self.processor.tokenizer.pad_token_id
            for tid in labels
        ]
        label = self.processor.tokenizer.decode(labels, skip_special_tokens=False)

        # print("labels:", labels)
        # print("data_dict:", data_dict)
        # exit(0)

        # data_dict: input_ids, attention_mask, pixel_values, image_grid_thw, labels, position_ids
        return data_dict

    def _get_packed_item(self, sources) -> Dict[str, torch.Tensor]:

        if isinstance(sources, dict):
            if isinstance(source, dict):
                sources = [sources]
            assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME
            return self._get_item(sources)

        if isinstance(sources, list):
            data_list = []
            new_data_dict = {}
            for source in sources:
                if isinstance(source, dict):
                    source = [source]
                assert (
                    len(source) == 1
                ), f"Don't know why it is wrapped to a list.\n {source}"  # FIXME
                data_list.append(self._get_item(source))

            input_ids = torch.cat([d["input_ids"] for d in data_list], dim=1)
            labels = torch.cat([d["labels"] for d in data_list], dim=1)
            position_ids = torch.cat([d["position_ids"] for d in data_list], dim=2)
            attention_mask = [
                d["attention_mask"][0] for d in data_list if "attention_mask" in d
            ]
            new_data_dict = {
                "input_ids": input_ids,
                "labels": labels,
                "position_ids": position_ids,
                "attention_mask": attention_mask if attention_mask else None,
            }

            if any("pixel_values" in d for d in data_list):
                new_data_dict.update(
                    {
                        "pixel_values": torch.cat(
                            [
                                d["pixel_values"]
                                for d in data_list
                                if "pixel_values" in d
                            ],
                            dim=0,
                        ),
                        "image_grid_thw": torch.cat(
                            [
                                d["image_grid_thw"]
                                for d in data_list
                                if "image_grid_thw" in d
                            ],
                            dim=0,
                        ),
                    }
                )

            if any("pixel_values_videos" in d for d in data_list):
                new_data_dict.update(
                    {
                        "pixel_values_videos": torch.cat(
                            [
                                d["pixel_values_videos"]
                                for d in data_list
                                if "pixel_values_videos" in d
                            ],
                            dim=0,
                        ),
                        "video_grid_thw": torch.cat(
                            [
                                d["video_grid_thw"]
                                for d in data_list
                                if "video_grid_thw" in d
                            ],
                            dim=0,
                        ),
                    }
                )
            return new_data_dict


def pad_and_cat(tensor_list):
    max_length = max(tensor.shape[2] for tensor in tensor_list)
    padded_tensors = []
    for tensor in tensor_list:
        pad_length = max_length - tensor.shape[2]
        padded_tensor = torch.nn.functional.pad(tensor, (0, pad_length), "constant", 1)
        padded_tensors.append(padded_tensor)
    return torch.cat(padded_tensors, dim=1)


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids")
        )
        input_ids = [ids.squeeze(0) for ids in input_ids]
        labels = [ids.squeeze(0) for ids in labels]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        position_ids = pad_and_cat(position_ids)
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]
        position_ids = position_ids[:, :, : self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )
        images = list(
            instance["pixel_values"]
            for instance in instances
            if "pixel_values" in instance
        )
        videos = list(
            instance["pixel_values_videos"]
            for instance in instances
            if "pixel_values_videos" in instance
        )
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [
                instance["image_grid_thw"]
                for instance in instances
                if "image_grid_thw" in instance
            ]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [
                instance["video_grid_thw"]
                for instance in instances
                if "video_grid_thw" in instance
            ]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        chunked_input_ids = []
        for x in instances:
            if 'chunked_input_ids' in x:
                chunked_input_ids.extend(x['chunked_input_ids'])
        if len(chunked_input_ids) != 0:
            chunked_input_ids = torch.nn.utils.rnn.pad_sequence(chunked_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            chunked_attention_mask = chunked_input_ids.ne(self.tokenizer.pad_token_id)
        else:
            chunked_input_ids = None
            chunked_attention_mask = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw
        batch["position_ids"] = position_ids
        batch["chunked_input_ids"] = chunked_input_ids
        batch["chunked_attention_mask"] = chunked_attention_mask

        return batch


@dataclass
class FlattenedDataCollatorForSupervisedDataset(DataCollatorForSupervisedDataset):
    """Collate examples into packed sequence with multi-modal support."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids, attention_mask = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids", "attention_mask")
        )
        attention_mask = list(
            itertools.chain(
                *(
                    instance["attention_mask"]
                    for instance in instances
                    if "attention_mask" in instance
                )
            )
        )
        seq_lens = torch.tensor([0] + attention_mask, dtype=torch.int32)
        cumsum_seq_lens = torch.cumsum(seq_lens, dim=0, dtype=torch.int32)
        input_ids = torch.cat(input_ids, dim=1)
        labels = torch.cat(labels, dim=1)
        position_ids = torch.cat(position_ids, dim=2)

        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=cumsum_seq_lens,
            position_ids=position_ids,
        )
        images = list(
            instance["pixel_values"]
            for instance in instances
            if "pixel_values" in instance
        )
        videos = list(
            instance["pixel_values_videos"]
            for instance in instances
            if "pixel_values_videos" in instance
        )
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [
                instance["image_grid_thw"]
                for instance in instances
                if "image_grid_thw" in instance
            ]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [
                instance["video_grid_thw"]
                for instance in instances
                if "video_grid_thw" in instance
            ]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw

        return batch


def make_supervised_data_module(processor, data_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    if data_args.use_early_stopping:
        train_dataset = LazySupervisedDataset(processor, data_args=data_args, dataset_type="train")
        eval_dataset = LazySupervisedDataset(processor, data_args=data_args, dataset_type="valid")
    else:
        train_dataset = LazySupervisedDataset(processor, data_args=data_args)
        eval_dataset = None
    if data_args.data_flatten or data_args.data_packing:
        data_collator = FlattenedDataCollatorForSupervisedDataset(processor.tokenizer)
        return dict(
            train_dataset=train_dataset, eval_dataset=eval_dataset, data_collator=data_collator
        )
    data_collator = DataCollatorForSupervisedDataset(processor.tokenizer)
    return dict(
        train_dataset=train_dataset, eval_dataset=eval_dataset, data_collator=data_collator
    )
