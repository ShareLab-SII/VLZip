import re
import torch
from .model_utils import LLM
from qwen_vl_utils import process_vision_info
from transformers import AutoConfig
from transformers import AutoModelForImageTextToText, AutoProcessor
from .qwen2_with_prefill.qwen2vl import Qwen2VLForLogitsReducedGeneration
from .qwen2_with_prefill.qwen2_5vl import Qwen2_5_VLForLogitsReducedGeneration

from transformers_gp.models.qwen2_5_vl import (
    Qwen2_5_VL_GP_ForConditionalGeneration,
    Qwen2_5_VL_GP_Processor,
    Qwen2_5_VL_GPConfig
)
from transformers.generation.configuration_utils import GenerationConfig


class Qwen2_5_VL_GlimpsePrune(LLM):
    def __init__(
            self,
            model_name,
            temperature=0.9,
            top_p=0.9,
            max_length=32768,
            generation_max_length=2048,
            generation_min_length=0,
            do_sample=True,
            stop_newline=False,
            use_chat_template=False,
            **kwargs,
    ):
        super().__init__(
            model_name,
            temperature=temperature,
            top_p=top_p,
            max_length=max_length,
            generation_max_length=generation_max_length,
            generation_min_length=generation_min_length,
            do_sample=do_sample,
            stop_newline=stop_newline,
            use_chat_template=use_chat_template,
        )

        model_kwargs = {}
        model_kwargs["offload_state_dict"] = kwargs.get("offload_state_dict", False)
        model_kwargs["attn_implementation"] = kwargs.get("attn_implementation", "flash_attention_2")
        #TODO: modify IT model to support num_logits_to_keep
        self.do_prefill = kwargs.get("do_prefill", True) # Note: We overrided the Qwen2VL and Qwen2.5VL code and reduce the num_logits_to_keep to the last one token.
        self.max_length = max_length

        # Note for preprocessor: You may find the processor of QVQ AWQ models
        # has more parameters than the BF16 version. For example, (1) "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
        # (2) "resample": 3, "rescale_factor": 0.00392156862745098,
        # However, we find those values are default for QVQ, which means they are not necessary to be written explicitly.
        # If you load processors of QVQ-72B and QVQ-72B-AWQ and print them, the only difference is the proessor name.

        base_model = "/path/to/Qwen__Qwen2.5-VL-3B-Instruct"
        # base_model = "/path/to/Qwen__Qwen2.5-VL-7B-Instruct"
        new_modules_dir = model_name

        self.processor = Qwen2_5_VL_GP_Processor.from_pretrained(
            base_model,
        )
        
        tokenizer = self.processor.tokenizer
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.truncation_side = "left" # we truncate elder history than recent one
        tokenizer.padding_side = "left" # batch generation needs left padding

        # set config
        config = Qwen2_5_VL_GPConfig.from_pretrained(model_name, trust_remote_code=True)
        if "Qwen2.5" in model_name:
            config.max_position_embeddings = 32768 # this is set wrong in qwen2.5-vl, fix it according to qwen2.5
        config.max_position_embeddings = 32768
        print(f"config.max_position_embeddings = {config.max_position_embeddings}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Qwen2_5_VL_GP_ForConditionalGeneration.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map=device,
        )

        self.model.load_new_modules(new_modules_dir)
        self.model.eval()

        self.generation_config = GenerationConfig.from_pretrained(
            base_model,
        )
        # self.generation_config.max_new_tokens = 1024
        # print("Generation config:", self.generation_config)
        # print("generation_max_length:", generation_max_length)
        self.generation_config.max_new_tokens= 128
        self.generation_config.min_new_tokens=self.generation_min_length
        self.generation_config.do_sample=self.do_sample
        self.generation_config.temperature=self.temperature if self.do_sample else None
        self.generation_config.top_p=self.top_p if self.do_sample else None
        self.generation_config.top_k = None
        print("Generation config:", self.generation_config)
        # self.generation_config.eos_token_id=self.stop_token_ids,
        # self.generation_config.pad_token_id=self.processor.tokenizer.pad_token_id,
        if kwargs.get("torch_compile", True):
            self.model = torch.compile(self.model)

        # use the default if possible, append if necessary
        stop_token_ids = self.model.generation_config.eos_token_id
        stop_token_ids = [stop_token_ids] if not isinstance(stop_token_ids, list) else stop_token_ids
        if stop_newline:
            stop = list(set(["\n", "Ċ", "ĊĊ", "<0x0A>"]))
            stop_token_ids = list(
                set([tokenizer.convert_tokens_to_ids(stop_token) for stop_token in stop] + stop_token_ids))
            if tokenizer.unk_token_id is not None and tokenizer.unk_token_id in stop_token_ids:
                stop_token_ids.remove(tokenizer.unk_token_id)
            stop_token_ids = [x for x in stop_token_ids if x is not None]
        self.stop_token_ids = stop_token_ids
        self.device = self.model.device

    def format_chat(self, text, image_list, system_prompt):
        content = re.split(r'(<image>)', text)
        image_idx, new_content = 0, []
        for c in content:
            if c == "<image>":
                new_content.append({
                    "type": "image",
                    "image": image_list[image_idx]
                })
                image_idx += 1
            else:
                new_content.append({
                    "type": "text",
                    "text": c
                })
        assert image_idx == len(image_list)
        messages = [{"role": "user", "content": new_content},
                    {"role": "assistant", "content": system_prompt}]
        return messages


    def prepare_inputs(self, test_item, data):
        text = data["user_template"].format(**test_item)
        image_list = test_item["image_list"]
        messages = self.format_chat(text, image_list, data["system_template"])

        text = self.processor.apply_chat_template(
            messages, tokenize=False, continue_final_message=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        return inputs


    @torch.no_grad()
    def generate(self, inputs=None, prompt=None, **kwargs):
        
        inputs = inputs.to(self.model.device)
        input_len = inputs.input_ids.size(1)
        # if hasattr(self.model, "model") and self.do_prefill:
        #     # prefill without calculating the logits (save memory for large vocab models)
        #     prefill = self.model.model(input_ids=inputs.input_ids[..., :-1],
        #                                attention_mask=inputs.attention_mask[..., :-1],
        #                                pixel_values=inputs.pixel_values,
        #                                image_sizes=inputs.image_sizes)
        #     past_key_values = prefill.past_key_values
        #     inputs = {"input_ids": inputs.input_ids, "attention_mask": inputs.attention_mask,
        #               "past_key_values": past_key_values}
        self.model.reset_image_tokens_cache()  # NOTE: reset the cache before inference
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs, generation_config=self.generation_config, do_selection=True)  # Enable glimpse prune by do_selection=True
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        torch.cuda.empty_cache()
        
        text = output_text[0]
        # print("generated_ids_trimmed.size:", len(generated_ids_trimmed), generated_ids_trimmed[0].size(0))
        if input_len > 1500:
            save_prompt = self.processor.decode(inputs["input_ids"][0][:500]) + " <skip> " + self.processor.decode(
                inputs["input_ids"][0][-500:])
        else:
            save_prompt = self.processor.decode(inputs["input_ids"][0])
        return {
            "output": text,
            "input_len": input_len,
            "output_len": generated_ids_trimmed[0].size(0),
            "input_text": save_prompt,
        }