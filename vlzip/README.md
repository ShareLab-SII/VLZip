# VLZip Training Framework

See the top-level [README](../README.md) for the full documentation covering installation, data preparation, training commands, and evaluation.

## Repository Structure

```
vlzip/
├── model/                     # VLZip core model
│   ├── vlzip.py               # Qwen2.5-VL with visual and text compressors
│   ├── configuration.py       # VLZip config class
│   └── processor.py           # VLZip processor with text-chunk encoding
├── qwenvl/
│   ├── data/
│   │   ├── __init__.py        # Dataset registry (edit to add your datasets)
│   │   ├── data_processor.py  # Data pipeline for all 4 data formats
│   │   └── rope2d.py          # RoPE position ID utilities
│   └── train/
│       ├── train_vlzip.py     # Training entry point (used by all stage scripts)
│       ├── trainer.py         # Custom HF Trainer with per-module LR groups
│       └── argument.py        # ModelArguments, DataArguments, TrainingArguments
├── scripts/
│   ├── sft_vlzip_stage{1,2,3}.sh  # Stages 1–3 training
│   └── sft_vlzip_stage4.sh        # Stage 4 training
├── eval/
│   ├── LongVLBench/           # LongVLBench inference and scoring
│   └── MMLongBench/           # MMLongBench inference
├── tools/                     # Data processing utilities
├── transformers_gp/           # GlimpsePrune baseline
└── qwen_visionzip/            # VisionZip baseline
```

## Dataset Configuration

Register your dataset in `qwenvl/data/__init__.py`:

```python
my_dataset = {
    "annotation_path": "/path/to/data.jsonl",
    "data_path": "/path/to/images/",
}
```

Then pass `--dataset_use my_dataset` to `train_vlzip.py`, or set `datasets=my_dataset` in a training script.

Supported data formats are described in the top-level README.
