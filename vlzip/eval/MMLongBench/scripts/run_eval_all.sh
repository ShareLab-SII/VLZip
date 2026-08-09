model_name=/path/to/checkpoints/rebuttal03_7b-h20-stage4-earlystop-lr5e-6-ve-lr3e-6-single1multi2
python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} --model_type vlzip \
    --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl" \
    --output_dir vlzip-rebuttal03_7b-h20-stage4-earlystop-lr5e-6-ve-lr3e-6-single1multi2
# --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl,docqa"
# --gpu_list 0,1,2,3,4,5,6,7
# --length_list 8
# --model_type vlzip_minlength \


# model_name=/path/to/checkpoints/h20-stage4-earlystop-halfepoch
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} --model_type vlzip \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl,docqa" \
#     --output_dir vlzip-h20-stage4-earlystop-halfepoch

# model_name=/path/to/checkpoints/h20-stage4-earlystop-doubleepoch
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} --model_type vlzip \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl,docqa" \
#     --output_dir vlzip-h20-stage4-earlystop-doubleepoch

# pip install qwen_vl_utils
# pip install transformers==4.49.0
# model_name=/path/to/Qwen__Qwen2.5-VL-7B-Instruct
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl" \
#     --output_dir Qwen__Qwen2.5-VL-7B-Instruct-new

# pip install qwen_vl_utils
# pip install transformers==4.51.3
# model_name=/path/to/ashun989/GlimpsePrune_Qwen2.5-VL-3B-Instruct
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} --gpu_list 0,1,2,3,4,5,6,7 \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl,docqa" \
#     --output_dir GlimpsePrune_Qwen2.5-VL-3B-Instruct-new
# --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl,summ,docqa"
# --gpu_list 0,1,2,3,4,5,6,7
# --length_list 8

# pip install qwen_vl_utils
# model_name=/path/to/Qwen__Qwen2.5-VL-3B-Instruct
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl,docqa" \
#     --model_type visionzip \
#     --output_dir Qwen__Qwen2.5-VL-3B-Instruct-visionzip-new

# model_name=/path/to/Qwen__Qwen2.5-VL-3B-Instruct 
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl" \
#     --model_type no_context \
#     --output_dir Qwen__Qwen2.5-VL-3B-Instruct-no_context

# model_name=/path/to/TIGER-Lab/Mantis-8B-Idefics2
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} \
#     --length_list 8,16 \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl" \
#     --output_dir Mantis-8B-Idefics2

# model_name=/path/to/LongLLaVA-9B
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} \
#     --length_list 16,32,64,128 \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl" \
#     --output_dir LongLLAVA

# model_name=/path/to/models/VITA-MLLM/Long-VITA-128K_HF
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl" \
#     --output_dir Long-VITA-128K

# model_name=/path/to/Qwen3-VL-8B-Instruct_d21ac93c59352a7f
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} \
#     --length_list 32,64,128 \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl" \
#     --output_dir Qwen3-VL-8B-Instruct

# model_name=/path/to/InternVL2_5-4B
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl" \
#     --output_dir InternVL2_5-4B

# model_name=/path/to/ovis2-4b
# python eval/MMLongBench/scripts/eval_task_manager.py --model_name ${model_name} \
#     --task_list "vrag,vh,mm_niah_text,mm_niah_image,icl" \
#     --output_dir ovis2-4b