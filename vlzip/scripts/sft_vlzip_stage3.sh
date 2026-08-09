#!/bin/bash
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_P2P_LEVEL=NVL

export NCCL_IB_TIMEOUT=3600
export NCCL_SOCKET_TIMEOUT=3600
export TORCH_DISTRIBUTED_DEFAULT_TIMEOUT=3600
export TORCH_NCCL_TRACE_BUFFER_SIZE=4096

# Distributed training configuration
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NUM_GPUS=${NUM_GPUS:-8}
BATCH_SIZE=${BATCH_SIZE:-128}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-2}
NUM_MACHINES=${NUM_MACHINES:-1}
GRADIENT_ACC=$((BATCH_SIZE / PER_DEVICE_BATCH_SIZE / NUM_GPUS / NUM_MACHINES))
RANK=${RANK:-0}

echo "NUM_MACHINES: "${NUM_MACHINES}
echo "RANK: "${RANK}
echo "MASTER_ADDR: "${MASTER_ADDR}
echo "MASTER_PORT: "${MASTER_PORT}
echo "NUM_GPUS: "${NUM_GPUS}
echo "BATCH_SIZE: "${BATCH_SIZE}
echo "PER_DEVICE_BATCH_SIZE: "${PER_DEVICE_BATCH_SIZE}
echo "GRADIENT_ACC: "${GRADIENT_ACC}

# DeepSpeed configuration
deepspeed=./scripts/zero2.json

# Model configuration
previous="vlzip_stage1"
llm=/path/to/checkpoints/${previous}
previous_text="vlzip_stage2"
pretrained_text_part=/path/to/checkpoints/${previous_text}

# Training hyperparameters
lr=1e-5

# Training entry point
entry_file=qwenvl/train/train_vlzip.py

# Dataset configuration
datasets=llava_ov_ov_single_image_all,llava_ov_ov_multi_image,llava_ov_ov_text,VEGA_4k

# Output configuration
run_name="vlzip_stage3"
output_dir=/path/to/checkpoints/${run_name}

# Training arguments
args="
    --deepspeed ${deepspeed} \
    --model_name_or_path "${llm}" \
    --pretrained_text_part "${pretrained_text_part}" \
    --dataset_use ${datasets} \
    --data_flatten False \
    --tune_mm_vision False \
    --tune_mm_mlp True \
    --tune_mm_llm True \
    --lora_mm_llm False \
    --tune_mm_vzip True \
    --tune_mm_lzip True \
    --textual_compressed_num 4 \
    --visual_compressed_num 4 \
    --visual_chunk_size 100 \
    --textual_chunk_size 100 \
    --visual_version "v2" \
    --textual_version "v1" \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs 1 \
    --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
    --per_device_eval_batch_size $((PER_DEVICE_BATCH_SIZE)) \
    --gradient_accumulation_steps ${GRADIENT_ACC} \
    --use_early_stopping True \
    --eval_strategy "steps" \
    --eval_steps 1000 \
    --load_best_model_at_end True \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 128000 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${run_name} \
    --report_to tensorboard"

# Launch training
torchrun --nproc_per_node=${NUM_GPUS} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         --nnodes=${NUM_MACHINES} \
         --node_rank=${RANK} \
         ${entry_file} ${args}