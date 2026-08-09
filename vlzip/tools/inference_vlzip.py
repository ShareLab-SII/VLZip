import sys
import re
import os
import warnings
import json
import logging
import argparse
import random
import time
import tracemalloc
from collections import Counter
import numpy as np
import string
from collections import defaultdict
import transformers
import torch
import torch.nn as nn
import torch.distributed as dist
from transformers import AutoTokenizer
# from peft import LoraConfig, get_peft_model, TaskType
# from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
from tqdm import tqdm, trange
import gc
# from qwen_vl_utils import process_vision_info

from model.vlzip import Qwen2_5_VL_VLZipForConditionalGeneration    
from model.processor import Qwen2_5_VL_VLZipProcessor
from datasets import load_dataset
import jsonlines

# from dataset.dataset import *
# from preprocess.chunk_yangrong import split_text_comp
# from utils.common_utils import *

logging.getLogger().setLevel(logging.INFO)
warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'true'


def str2bool(v):
    return v.lower() in ('yes', 'true', 't', '1')

def gen_results(output_file):
    compensated = False
    filename = output_file
    try:
        pred_data = json.load(open(filename, encoding='utf-8'))
    except Exception as e:
        pred_data = [json.loads(line) for line in open(filename, encoding='utf-8')]
    easy, hard, short, medium, long = 0, 0, 0, 0, 0
    easy_acc, hard_acc, short_acc, medium_acc, long_acc = 0, 0, 0, 0, 0
    for pred in pred_data:
        acc = int(pred['judge'])
        if compensated and pred["pred"] == None:
            acc = 0.25
        if pred["difficulty"] == "easy":
            easy += 1
            easy_acc += acc
        else:
            hard += 1
            hard_acc += acc

        if pred['length'] == "short":
            short += 1
            short_acc += acc
        elif pred['length'] == "medium":
            medium += 1
            medium_acc += acc
        else:
            long += 1
            long_acc += acc

    output = '\t'+str(round(100*(easy_acc+hard_acc)/len(pred_data), 1)) \
        + '\t'+str(round(100*easy_acc/easy, 1)) \
            +'\t'+str(round(100*hard_acc/hard, 1)) \
                +'\t'+str(round(100*short_acc/short, 1)) \
                    +'\t'+str(round(100*medium_acc/medium, 1)) \
                        +'\t'+str(round(100*long_acc/long, 1))
    return output


# lbv2
def extract_answer(response):
    response = response.replace('*', '')
    match = re.search(r'The correct answer is \(([A-D])\)', response)
    if match:
        return match.group(1)
    else:
        match = re.search(r'The correct answer is ([A-D])', response)
        if match:
            return match.group(1)
        else:
            match = re.search(r'([A-D])', response)
            if match:
                return match.group(1)
            else:
                match = re.search(r'\"([A-D])\"', response)
                if match:
                    return match.group(1)
                else:
                    return None

# narrativeqa
def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


# narrativeqa\qaulity\qasper
def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0,0,0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return precision, recall, f1


# narrativeqa\qaulity\qasper
def compute_f1(dataname, predictions, references):    
    precision_all = 0
    recall_all = 0
    f1_all = 0
    for prediction, ground_truth in zip(predictions, references):
        precision, recall, f1 = f1_score(prediction, ground_truth)
        precision_all += precision
        recall_all += recall
        f1_all += f1
    precision_all = np.round(precision_all / len(predictions), 4) * 100
    recall_all = np.round(recall_all / len(predictions), 4) * 100
    f1_all = np.round(f1_all / len(predictions), 4) * 100
    res = f'\t{precision_all:.2f}\t{recall_all:.2f}\t{f1_all:.2f}'
    return res

def eval_lb(model, processor, model_version, chunk_size):
    dataset = load_dataset('/path/to/long_text/lb_v2/eval', split='train')
    template = open('/path/to/long_text/lb_v2/prompts/0shot.txt', encoding='utf-8').read()
    
    full_path = os.path.join("/path/to/eval_text/longbench", model_version)
    os.makedirs(full_path, exist_ok=True)
    file_path_write = f"/path/to/eval_text/longbench/{model_version}/inference.jsonl"
    fout = open(file_path_write, 'w', encoding='utf-8')

    for item in tqdm(dataset):
        context = item['context']
        prompt = template.replace('$Q$', item['question'].strip()).\
                replace('$C_A$', item['choice_A'].strip()).\
                    replace('$C_B$', item['choice_B'].strip()).\
                        replace('$C_C$', item['choice_C'].strip()).\
                            replace('$C_D$', item['choice_D'].strip())
       
        with torch.no_grad():
            chunked_text = []
            chunked_input = [context]
            chunked_text.extend(chunked_input)
              
            # messages = [{"role": "system", "content": "You are a helpful assistant."}]
            messages = [{"role": "system", "content": [{"type": "text","text": "You are a helpful assistant."}]}]
            messages.append({"role": "user", "content": [{"type": "text","text": "<|TEXT_PLACEHOLDER|>" + "\n" + prompt,}]})

            chunked_inputs = None
            num_chunks_per_text = None
            if chunked_text is not None and len(chunked_text) > 0:
                chunked_inputs = processor.encode_chunked_text(chunked_text)
                num_chunks_per_text = chunked_inputs["num_chunks_per_text"]   
            model_inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", num_chunks_per_text=num_chunks_per_text
            )
            model_inputs = model_inputs.to(model.device)
            
            inputs = model_inputs
            # print("messages:", messages)
            # print("inputs",inputs)
            # print("inputs.input_ids",inputs.input_ids.shape) #32768
            # print("chunked_inputs:", len(chunked_inputs.input_ids.shape)
            inputs = inputs.to(model.device)
            generated_ids = model.generate(**inputs, max_new_tokens=4096, return_dict_in_generate=True)

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids.sequences)
            ]

            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )     


        response = output_text[0] if output_text[0].strip() else '.'
        item['response'] = response
        item['pred'] = extract_answer(response)
        item['judge'] = item['pred'] == item['answer']
        item['context'] = item['context'][:50]
        # print("item", item)
        fout.write(json.dumps(item, ensure_ascii=False) + '\n')
        fout.flush()
    acc_result = gen_results(file_path_write)
    print(acc_result)
    return acc_result

def eval_qmsum(model, processor, model_version, chunk_size):
    with torch.no_grad():

        dataset = "qmsum"
        
        full_path = os.path.join("/path/to/eval_text/qmsum", model_version)
        os.makedirs(full_path, exist_ok=True)
        
        # file_path_read,file_path_write,max_gen,prompt_format = lb_data(args.save_mark, dataset,)
        file_path_read = "/path/to/qmsum/val.jsonl"
        file_path_write = f"/path/to/eval_text/qmsum/{model_version}/inference.jsonl"
        with open(file_path_read, 'r', encoding='utf-8') as fr, open(file_path_write, 'a', encoding='utf-8') as fo:
            total_lines = sum(1 for _ in fr)
            # 回到文件开头
            fr.seek(0)
            # 逐行读取并显示进度条
            for i, line in tqdm(enumerate(fr), total=total_lines, desc="Processing"):
                json_obj = json.loads(line)
                input = json_obj['input']
                prompt = json_obj['prompt']
                answers = json_obj['output']

                chunked_text = []
                chunked_input = [input]
                chunked_text.extend(chunked_input)
                
                messages = [{"role": "system", "content": [{"type": "text","text": "You are a helpful assistant."}]}]
                
                messages.append({"role": "user", "content": [{"type": "text","text": "<|TEXT_PLACEHOLDER|>" + "\n" + prompt,}]})

                chunked_inputs = None
                num_chunks_per_text = None
                if chunked_text is not None and len(chunked_text) > 0:
                    chunked_inputs = processor.encode_chunked_text(chunked_text)
                    num_chunks_per_text = chunked_inputs["num_chunks_per_text"]   
                # print("messages:", messages)
                model_inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", num_chunks_per_text=num_chunks_per_text
                )
                model_inputs = model_inputs.to(model.device)
                
                inputs = model_inputs
                # print("inputs",inputs)
                inputs = inputs.to(model.device)
                generated_ids = model.generate(**inputs, max_new_tokens=4096, return_dict_in_generate=True)

                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids.sequences)
                ]

                output_text = processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                
                output = {'dataset': dataset, 'input': input, 'answers': answers,'predictions': output_text, }
                # print(output_text)
                fo.write(json.dumps(output, ensure_ascii=False) + '\n')
                gc.collect()
                # exit(0)
                torch.cuda.empty_cache()

def eval_qa(model, processor, model_version, chunk_size, task):
    test_path = ""
    if task == "nqa":
        test_path = "/path/to/long_text/narrativaqa/test.jsonl"
    if task == "quality":
        test_path = "/path/to/long_text/quality/test.jsonl"
    if task == "qasper":
        test_path = "/path/to/long_text/qasper/test.jsonl"
    with open(test_path, 'r') as tmp_f:
        dataset = [d for d in jsonlines.Reader(tmp_f)]

    out_path = f"/path/to/eval_text/{task}/{model_version}/inference.jsonl"
    full_path = f"/path/to/eval_text/{task}/{model_version}"        
    os.makedirs(full_path, exist_ok=True)
    print('Data Size: {}'.format(len(dataset)))
    fout = open(out_path, 'w', encoding='utf-8')

    preds = []
    refs = []
    for item in tqdm(dataset):
        context = item['input']
        prompt = item['prompt']
        
        with torch.no_grad():
            chunked_text = []
            chunked_input = [context]
            chunked_text.extend(chunked_input)
              
            # messages = [{"role": "system", "content": "You are a helpful assistant."}]
            messages = [{"role": "system", "content": [{"type": "text","text": "You are a helpful assistant."}]}]
            messages.append({"role": "user", "content": [{"type": "text","text": "<|TEXT_PLACEHOLDER|>" + "\n" + prompt,}]})

            chunked_inputs = None
            num_chunks_per_text = None
            if chunked_text is not None and len(chunked_text) > 0:
                chunked_inputs = processor.encode_chunked_text(chunked_text)
                num_chunks_per_text = chunked_inputs["num_chunks_per_text"]   
            model_inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", num_chunks_per_text=num_chunks_per_text
            )
            model_inputs = model_inputs.to(model.device)
            
            inputs = model_inputs
            inputs = inputs.to(model.device)
            generated_ids = model.generate(**inputs, max_new_tokens=4096, return_dict_in_generate=True)

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids.sequences)
            ]

            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )     


        response = output_text[0] if output_text[0].strip() else '.'
        item['response'] = response
        item['context'] = item['input'][:50]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_version',default='h20-stage4-earlystop-text',help='')
    parser.add_argument('--chunk_size', default=512, type=int, help='chunk_size')
    parser.add_argument('--task', default="lb", type=str)

    args = parser.parse_args()

    # qwen_path = "/path/to/checkpoints/nomask_IITC_4k/checkpoint-100"
    # model_version = "qmsum_qformer_all_reconstruct"
    model_version = args.model_version
    print("model_version:", model_version)
    qwen_path = f"/path/to/checkpoints/{model_version}"
    # task = "lb"
    task = args.task
    # chunk_size = 256
    chunk_size = args.chunk_size

    model = Qwen2_5_VL_VLZipForConditionalGeneration.from_pretrained(
        qwen_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        attn_implementation="flash_attention_2"
    ).eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval()
    model = model.to(device)  # 将模型转移到GPU

    processor = Qwen2_5_VL_VLZipProcessor.from_pretrained(qwen_path,
        max_pixels=14 * 14 * 4 * 1024, min_pixels=14 * 14 * 4 * 4,
    )
    # print(f"Model's maximum context length: {model.config.max_position_embeddings}")
    # 测试更短的文本
    context = """
    In the year 2157, humanity had finally achieved interstellar travel. The first colony ship, named "New Horizons," departed from Earth carrying ten thousand brave souls to establish a settlement on Kepler-442b, a potentially habitable exoplanet located 1,200 light-years away in the constellation Lyra.
    """

    prompt = """Reproduce the text above exactly as written, including:
    - The year mentioned
    - The ship's name
    - The planet name
    - The distance and constellation

    Start your response with: "In the year 2157..."
    """

    # 或者从 tokenizer 获取
    with torch.no_grad():
        chunked_text = []
        chunked_input = [context]
        chunked_text.extend(chunked_input)
            
        # messages = [{"role": "system", "content": "You are a helpful assistant."}]
        messages = [{"role": "system", "content": [{"type": "text","text": "You are a helpful assistant."}]}]
        messages.append({"role": "user", "content": [{"type": "text","text": "<|TEXT_PLACEHOLDER|>" + "\n" + prompt,}]})

        chunked_inputs = None
        num_chunks_per_text = None
        if chunked_text is not None and len(chunked_text) > 0:
            chunked_inputs = processor.encode_chunked_text(chunked_text)
            num_chunks_per_text = chunked_inputs["num_chunks_per_text"]   
        model_inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", num_chunks_per_text=num_chunks_per_text
        )
        model_inputs = model_inputs.to(model.device)
        
        inputs = model_inputs
        inputs = inputs.to(model.device)
        generated_ids = model.generate(**inputs, max_new_tokens=4096, return_dict_in_generate=True)

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids.sequences)
        ]

        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )     


    response = output_text[0] if output_text[0].strip() else '.'
    # item['response'] = response
    # item['context'] = item['input'][:50]

    print("response:", response)

if __name__ == '__main__':
    main()