export CUDA_VISIBLE_DEVICES=0

MODEL_NAME=h20-stage4-earlystop-text

python eval/LongVLBench/run_infer_and_timing.py \
    --model_type vlzip \
    --model_path /path/to/checkpoints/$MODEL_NAME \
    --output_path /path/to/results/rbtv3_${MODEL_NAME}_all_results.jsonl
