export CUDA_VISIBLE_DEVICES=0

# MODEL_NAME=GlimpsePrune_Qwen2.5-VL-7B-Instruct

# python eval/Multileaved/run_inference.py \
#     --model_type gp \
#     --model_path /path/to/ashun989/$MODEL_NAME \
#     --test_file_path /path/to/MultiLeadved_Data/jsons/QA_Task_Test.json \
#     --output_path /path/to/results/${MODEL_NAME}_QA_Task_Test.jsonl

MODEL_NAME=GlimpsePrune_Qwen2.5-VL-3B-Instruct

python eval/LongVLBench/run_infer_and_timing.py \
    --model_type gp \
    --model_path /path/to/ashun989/$MODEL_NAME \
    --output_path /path/to/results/${MODEL_NAME}-new_all_results.jsonl