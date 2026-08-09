import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    pretrained_text_part: Optional[str] = field(default=None)
    text_encoder_model_path: Optional[str] = field(
        default="Qwen/Qwen2.5-0.5B",
        metadata={
            "help": "Path to the text encoder model used for text compression (e.g., Qwen2.5-0.5B). "
                    "If None, text compression will be disabled."
        }
    )
    tune_mm_llm: bool = field(default=False)
    lora_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)
    tune_mm_vzip: bool = field(default=False)
    tune_mm_lzip: bool = field(default=False)

    visual_version: Optional[str] = field(default="v2")
    visual_chunk_size: Optional[int] = field(default=100)
    visual_compressed_num: Optional[int] = field(default=16)
    textual_version: Optional[str] = field(default="v1")
    textual_chunk_size: Optional[int] = field(default=100)
    textual_compressed_num: Optional[int] = field(default=1)

    injected_layers: Optional[str] = field(default=None)

    use_image_compression: Optional[bool] = field(default=True)
    use_text_compression: Optional[bool] = field(default=True)

@dataclass
class DataArguments:
    dataset_use: str = field(default="")
    use_early_stopping: bool = field(default=False)
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    video_max_pixels: int = field(default=1024 * 28 * 28)
    video_min_pixels: int = field(default=256 * 28 * 28)
    video_fps: float = 2


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None
    image_qformer_lr: Optional[float] = None
    text_qformer_lr: Optional[float] = None

    ## Lora config
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.0)

    load_best_model_at_end: Optional[bool] = field(default=False)
    greater_is_better: Optional[bool] = field(default=False)
    metric_for_best_model: Optional[str] = field(default="eval_loss")
    early_stopping_patience: Optional[int] = field(default=3)
