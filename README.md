<div align="center">
<h2>VLZip: Unified Visual and Textual Compression for Interleaved Long-Context Modeling</h2>
<h4>

Yuqi Zhang<sup>1,2,3,\*</sup>, Cheng Chen<sup>3,\*</sup>, Yuyu Guo<sup>1</sup>, Wenjie Yang<sup>3</sup>, Lingchen Meng<sup>1</sup>, Peng Di<sup>3</sup>, Hang Yu<sup>3</sup>, Zuxuan Wu<sup>1,2</sup>, Yu-Gang Jiang<sup>1</sup>

<sup>1</sup>Shanghai Key Lab of Intell. Info. Processing, School of CS, Fudan University<br>
<sup>2</sup>Shanghai Innovation Institute<br>
<sup>3</sup>Ant Group<br>

<sup>*</sup>Equal contribution.

[![arXiv](https://img.shields.io/badge/arXiv-2608.08630-b31b1b.svg)](https://arxiv.org/abs/2608.08630)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E.svg)](https://huggingface.co/SII-BIU/VLZip-3B)
[![LongVLBench](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-LongVLBench-FFD21E.svg)](https://huggingface.co/datasets/Zacks-Chen/LongVLBench)
</h4>
</div>


## Introduction

VLZip is a unified visual and textual token compression method for interleaved long-context
vision-language modeling, built on top of Qwen2.5-VL. Long interleaved documents (text
interspersed with many images) quickly overwhelm a fixed context budget when every image and
text span is kept as raw tokens. VLZip addresses this with two dedicated compressors trained
jointly with the LLM decoder:

- **Visual compressor**: images are split into chunks, each compressed to a fixed number of
  tokens by a multi-layer resampler.
- **Text compressor**: long text passages are compressed with a QFormer-style encoder into a
  small set of summary tokens injected at each LLM layer.

The model is trained with a 4-stage curriculum — visual pretraining, text pretraining, joint
fine-tuning, and long-context adaptation — and evaluated on LongVLBench and MMLongBench.


## Installation

1. Clone the repository:

```bash
git clone https://github.com/ShareLab-SII/VLZip.git
cd VLZip
```

2. Create the conda environment:

```bash
conda create -n vlzip python=3.10 -y
conda activate vlzip
```

3. Install dependencies:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.57.1
pip install deepspeed==0.18.3
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install peft==0.17.1 accelerate==1.7.0 triton==3.2.0
```

> **Note**: `transformers==4.57.1` is required. Newer versions may break model loading due to changes in `huggingface_hub` path validation behavior.

4. Change into the training directory for all subsequent commands:

```bash
cd vlzip
```


## Data Preparation

### Dataset format

VLZip supports three data formats, all stored as JSONL files. See `qwenvl/data/__init__.py` for dataset registration.

**Image + conversations (LLaVA-style)**:
```json
{"image": ["path/to/img.jpg"], "conversations": [{"from": "human", "value": "<image>\nDescribe this image."}, {"from": "gpt", "value": "..."}]}
```

**Long-document with multi-turn QA** (`context` + `qas`):
```json
{"image": ["path/to/img.jpg"], "context": "<image>\nLong document text...", "qas": [{"question": "...", "answer": "..."}]}
```

**Long text input/prompt/output**:
```json
{"input": "Long text passage...", "prompt": "Summarize the above.", "output": "...", "prompt_position": "after"}
```

Register your dataset in `qwenvl/data/__init__.py`:
```python
my_dataset = {
    "annotation_path": "/path/to/your/data.jsonl",
    "data_path": "/path/to/images/",
}
```


## Training

VLZip uses a 4-stage curriculum. Each stage builds on the previous checkpoint.

### Stage 1 — Visual pretraining

Trains only the image compressor (visual resampler). Requires a Qwen2.5-VL base checkpoint.

```bash
NUM_GPUS=8 bash scripts/sft_vlzip_stage1.sh
```

Set `llm` in the script to your base Qwen2.5-VL checkpoint path.

### Stage 2 — Text pretraining

Trains only the text compressor (QFormer + encoder). Requires the stage1 checkpoint.

```bash
NUM_GPUS=8 bash scripts/sft_vlzip_stage2.sh
```

### Stage 3 — Joint fine-tuning

Trains the merger, LLM decoder, image compressor, and text compressor jointly. Loads the stage1 image weights and injects the stage2 text compressor.

```bash
NUM_GPUS=8 bash scripts/sft_vlzip_stage3.sh
```

### Stage 4 — Long-context adaptation

Continues training from stage3 on long-context data.

```bash
NUM_GPUS=8 bash scripts/sft_vlzip_stage4.sh
```

### Script configuration

Each script has a few variables at the top to set:

| Variable | Description |
|---|---|
| `llm` | Path to the base model or previous-stage checkpoint |
| `pretrained_text_part` | Path to stage2 checkpoint (stage3 only) |
| `output_dir` | Where to save the trained checkpoint |
| `datasets` | Comma-separated dataset keys from `qwenvl/data/__init__.py` |
| `NUM_GPUS` | Number of GPUs (default 8) |


## Evaluation

### LongVLBench

[LongVLBench](https://huggingface.co/datasets/Zacks-Chen/LongVLBench) is our benchmark for evaluating long-context multimodal understanding over interleaved visual and textual sequences.

Run inference with VLZip:

```bash
cd vlzip
python eval/LongVLBench/run_infer_and_timing.py \
    --model_type vlzip \
    --model_path /path/to/VLZip-3B \
    --test_file_path /path/to/LongVLBench/QA_Task_Test.jsonl \
    --output_path results/longvlbench_results.jsonl
```
Score the results with an LLM judge (gemini-2.5-flash by default; configure `API_URL`/`API_HEADERS`/`LLM_MODEL` in the script for your API provider):
```bash
python eval/LongVLBench/run_evaluate_new2.py \
    -i results/longvlbench_results.jsonl \
    -o results/longvlbench_judged.jsonl \
    -s results/longvlbench_summary.csv
```

### MMLongBench

MMLongBench evaluation is config-driven (see `eval/MMLongBench/configs/*.yaml` for the available tasks: `icl`, `vh`, `vrag`, `summ`, `docqa`, `mm_niah_text`, `mm_niah_image`):

```bash
cd vlzip
python eval/MMLongBench/eval.py \
    --config eval/MMLongBench/configs/icl_all.yaml \
    --model_name_or_path /path/to/VLZip-3B \
    --test_file_root /path/to/mmlb_data \
    --image_file_root /path/to/mmlb_image \
    --output_dir results/mmlongbench \
    --num_workers 16 --test_length 128
```

## Citation

If you find **VLZip** or **LongVLBench** useful for your research, please consider citing our work:
```bibtex
@inproceedings{vlzip,
  title     = {VLZip: Unified Visual and Textual Compression for Interleaved Long-Context Modeling},
  author    = {Zhang, Yuqi and Chen, Cheng and Guo, Yuyu and Yang, Wenjie and Meng, Lingchen and Di, Peng and Yu, Hang and Wu, Zuxuan and Jiang, Yu-Gang},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

## Acknowledgements

This codebase is built on [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and the corresponding HuggingFace transformers implementation.
