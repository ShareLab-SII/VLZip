export CUDA_VISIBLE_DEVICES=0

MODEL_NAME=Qwen__Qwen2.5-VL-3B-Instruct

python eval/LongVLBench/run_infer_and_timing.py \
    --model_type visionzip \
    --model_path /path/to/$MODEL_NAME \
    --output_path /path/to/results/${MODEL_NAME}_visionzip-0228_all_results.jsonl
