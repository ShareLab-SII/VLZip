
INPUT=rbtv3_h20-stage4-earlystop-text_all_results

python eval/LongVLBench/run_evaluate_new2.py \
    --input_file /path/to/results/${INPUT}.jsonl \
    --output_file /path/to/results/${INPUT}_gpt_eval.jsonl \
    --summary_file /path/to/results/${INPUT}_sum.csv \
    --force
