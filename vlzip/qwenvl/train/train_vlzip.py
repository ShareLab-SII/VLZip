# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import transformers
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)
from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer
from model.vlzip import Qwen2_5_VL_VLZipForConditionalGeneration    
from model.processor import Qwen2_5_VL_VLZipProcessor

local_rank = None
# local_rank = int(os.getenv("LOCAL_RANK", "0"))

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
    else:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False

    if model_args.tune_mm_vzip:
        if hasattr(model, 'image_compressor') and model.image_compressor is not None:
            for n, p in model.image_compressor.named_parameters():
                p.requires_grad = True
    else:
        if hasattr(model, 'image_compressor') and model.image_compressor is not None:
            for n, p in model.image_compressor.named_parameters():
                p.requires_grad = False

    if model_args.tune_mm_lzip:
        if hasattr(model, 'text_compressor') and model.text_compressor is not None:
            for n, p in model.text_compressor.named_parameters():
                p.requires_grad = True
    else:
        if hasattr(model, 'text_compressor') and model.text_compressor is not None:
            for n, p in model.text_compressor.named_parameters():
                p.requires_grad = False


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    if model_args.injected_layers is not None:
        import ast
        model_args.injected_layers = ast.literal_eval(model_args.injected_layers)
        assert isinstance(model_args.injected_layers, list)

    model = Qwen2_5_VL_VLZipForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        # cache_dir=training_args.cache_dir,
        attn_implementation=attn_implementation,
        dtype=(torch.bfloat16 if training_args.bf16 else None),
        # output_loading_info=True,
        injected_layers = model_args.injected_layers,
        visual_compressed_num = model_args.visual_compressed_num,
        textual_compressed_num = model_args.textual_compressed_num,
        visual_version = model_args.visual_version,
        textual_version = model_args.textual_version,
        visual_chunk_size = model_args.visual_chunk_size,
        textual_chunk_size = model_args.textual_chunk_size,
        use_image_compression = model_args.use_image_compression,
        use_text_compression = model_args.use_text_compression,
    )

    if model_args.pretrained_text_part is not None:
        # A previously trained text_compressor (including its trained text encoder) takes
        # priority over model_args.text_encoder_model_path, so we don't load/attach a fresh
        # encoder_model here — doing so would overwrite the pretrained encoder weights.
        assert model_args.use_text_compression, "pretrained_text_part requires use_text_compression=True"
        pretrained_text_model = Qwen2_5_VL_VLZipForConditionalGeneration.from_pretrained(
            model_args.pretrained_text_part,
            # cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        model.model.text_compressor = pretrained_text_model.text_compressor
    elif model_args.text_encoder_model_path and model_args.use_text_compression:
        # No pretrained text part was supplied, so build a fresh text encoder from
        # text_encoder_model_path and attach it to the (freshly initialized) text_compressor.
        encoder_model = transformers.AutoModel.from_pretrained(
            model_args.text_encoder_model_path,
            trust_remote_code=True,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        model.model.text_compressor.encoder_model = encoder_model

    data_args.model_type = "qwen2.5vl_vlzip"

    print(f'the initlized model is {model_args.model_name_or_path} the class is {model.__class__.__name__}')

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    special_tokens_dict = {"additional_special_tokens": ['<|TEXT_PLACEHOLDER|>']}
    tokenizer.add_special_tokens(special_tokens_dict, replace_additional_special_tokens=False)

    processor = Qwen2_5_VL_VLZipProcessor.from_pretrained(
        model_args.model_name_or_path,
        tokenizer = tokenizer,
        visual_compressed_num = model_args.visual_compressed_num,
        textual_compressed_num = model_args.textual_compressed_num,
        visual_chunk_size = model_args.visual_chunk_size,
        textual_chunk_size = model_args.textual_chunk_size,
        use_image_compression = model_args.use_image_compression,
        use_text_compression = model_args.use_text_compression,
    )
    
    model.resize_token_embeddings(len(tokenizer))

    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        print("LoRA enabled")

        for p in model.parameters():
            p.requires_grad = False

        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen attention projections
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
    else:
        set_model(model_args, model)

        if model_args.lora_mm_llm:
            from peft import LoraConfig, get_peft_model, TaskType
            print("LLM LoRA enabled")

            lora_config = LoraConfig(
                r=training_args.lora_r or 64,
                lora_alpha=training_args.lora_alpha or 128,
                lora_dropout=training_args.lora_dropout or 0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen attention projections
                bias="none",
            )
            model.model.language_model = get_peft_model(model.model.language_model, lora_config)

        if torch.distributed.get_rank() == 0:
            
            model.visual.print_trainable_parameters()
            model.model.print_trainable_parameters()

            import torch.nn as nn
            def count_parameters(model: nn.Module):
                """Return (total, trainable) parameter counts for a module."""
                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                return total_params, trainable_params

            total_model_params, total_trainable_params = count_parameters(model)

            img_comp_total, img_comp_trainable = 0, 0
            txt_comp_total, txt_comp_trainable = 0, 0

            if hasattr(model.model, 'image_compressor') and model.model.image_compressor is not None:
                img_comp_total, img_comp_trainable = count_parameters(model.model.image_compressor)
            if hasattr(model.model, 'text_compressor') and model.model.text_compressor is not None:
                txt_comp_total, txt_comp_trainable = count_parameters(model.model.text_compressor)

            custom_total = img_comp_total + txt_comp_total
            custom_trainable = img_comp_trainable + txt_comp_trainable

            total_model_params = total_model_params / (1024**3)
            total_trainable_params = total_trainable_params / (1024**3)
            img_comp_total = img_comp_total / (1024**3)
            txt_comp_total = txt_comp_total / (1024**3)
            custom_total = custom_total / (1024**3)

            print("\n--- Parameter statistics ---")
            print(f"Total model parameters: {total_model_params:.2f}B")
            print(f"Total trainable parameters: {total_trainable_params:.2f}B")
            print("-" * 30)

            print(f"Custom Image Compressor parameters:")
            print(f"  - Total: {img_comp_total:.2f}B")
            print(f"Custom Text Compressor parameters:")
            print(f"  - Total: {txt_comp_total:.2f}B ")
            print("-" * 30)

            print(f"Total custom-module parameters: {custom_total:.2f}B")

            percentage = (custom_total / total_model_params) * 100
            trainable_percentage_of_total = (total_trainable_params / total_model_params) * 100

            print("\n--- Ratio analysis ---")
            print(f"Custom-module parameters as % of total model: {percentage:.4f}%")
            print(f"Trainable parameters as % of total model: {trainable_percentage_of_total:.4f}%")

    # Pass compression config to data_args for data processor
    data_args.visual_chunk_size = model_args.visual_chunk_size
    data_args.visual_compressed_num = model_args.visual_compressed_num
    data_args.use_image_compression = model_args.use_image_compression
    data_args.use_text_compression = model_args.use_text_compression

    data_module = make_supervised_data_module(processor, data_args=data_args)

    training_args.gradient_checkpointing_kwargs = {
        "use_reentrant": False
    }
    trainer = Trainer(
        model=model, processing_class=tokenizer, args=training_args, **data_module
    )

    if data_args.use_early_stopping:
        from transformers import EarlyStoppingCallback
        trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=training_args.early_stopping_patience))

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    if model_args.lora_mm_llm:
        model.model.language_model.merge_and_unload()
        model.model.language_model = model.model.language_model.base_model.model        
    
    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)

    if trainer.is_world_process_zero():
        processor.save_pretrained(training_args.output_dir)

    rank0_print(f"Model saved to {training_args.output_dir}")

if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
