import torch


def load_LLM(args):
    kwargs = {}
    model_type = None
    if args.model_type is not None:
        model_type = args.model_type
    # HF models
    lower_model_name = args.model_name_or_path.lower().split("/")[-1]
    if model_type is not None:
        print("model_type: ", model_type)
        if model_type == "visionzip":
            from .qwen_visionzip import Qwen2_5_VLModel_visionzip
            model_cls = Qwen2_5_VLModel_visionzip
        if model_type == "vlzip":
            from .vlzip import vlzip
            model_cls = vlzip
    elif "glimpseprune" in lower_model_name:
        from .qwen_gp import Qwen2_5_VL_GlimpsePrune
        model_cls = Qwen2_5_VL_GlimpsePrune
    elif "qwen2-vl" in lower_model_name or "qwen2.5-vl" in lower_model_name or "qvq-" in lower_model_name:
        from .qwen2_vl import Qwen2VLModel
        model_cls = Qwen2VLModel
    else:
        from .vlzip import vlzip
        model_cls = vlzip

    if args.no_torch_compile:
        kwargs["torch_compile"] = False
    if args.no_bf16:
        kwargs["torch_dtype"] = torch.float16
    if args.load_in_8bit:
        kwargs["load_in_8bit"] = True
    if args.rope_theta is not None:
        kwargs["rope_theta"] = args.rope_theta
    if args.use_yarn:
        kwargs["use_yarn"] = True
    if args.offload_state_dict:
        kwargs["offload_state_dict"] = True
    if args.do_prefill:
        kwargs["do_prefill"] = args.do_prefill
    if args.attn_implementation is not None:
        kwargs["attn_implementation"] = args.attn_implementation
    if args.image_resize:
        kwargs["image_resize"] = args.image_resize
    if args.max_image_num is not None:
        kwargs["max_image_num"] = args.max_image_num
    if args.max_image_size is not None:
        kwargs["max_image_size"] = args.max_image_size
    if args.api_sleep is not None:
        kwargs["api_sleep"] = args.api_sleep
    if args.image_detail != "auto":
        kwargs["image_detail"] = args.image_detail
    if args.text_path is not None:
        kwargs["text_path"] = args.text_path
    model = model_cls(
        args.model_name_or_path,
        temperature=args.temperature,
        top_p=args.top_p,
        max_length=args.input_max_length,
        generation_max_length=args.generation_max_length,
        generation_min_length=args.generation_min_length,
        do_sample=args.do_sample,
        stop_newline=args.stop_newline,
        use_chat_template=args.use_chat_template,
        **kwargs,
    )

    return model