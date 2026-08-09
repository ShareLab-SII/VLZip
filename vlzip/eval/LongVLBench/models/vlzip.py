import torch
import os
from PIL import Image
from .base_handler import BaseModelHandler

# Import your custom model and processor classes
from model.vlzip import Qwen2_5_VL_VLZipForConditionalGeneration    
from model.processor import Qwen2_5_VL_VLZipProcessor

class VLZip(BaseModelHandler):

    def __init__(self, model_path, use_chunking=True, **kwargs):
        super().__init__(model_path, **kwargs)
        self.use_chunking = use_chunking
        print(f"Qwen2.5-VL Handler initialized. Using chunking: {self.use_chunking}")

    def load_model(self):
        """Loads the CompressIT Qwen2.5-VL model and its custom processor."""
        from model.configuration import Qwen2_5_VL_VLZipConfig

        print(f"Loading model from: {self.model_path}")

        # Load config to get compression settings
        config = Qwen2_5_VL_VLZipConfig.from_pretrained(self.model_path, trust_remote_code=True)
        self.use_image_compression = config.use_image_compression
        self.use_text_compression = config.use_text_compression

        print(f"Loaded compression settings from config: "
              f"use_image_compression={self.use_image_compression}, "
              f"use_text_compression={self.use_text_compression}")

        # Processor will automatically load use_image_compression from checkpoint
        self.processor = Qwen2_5_VL_VLZipProcessor.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        # self.processor.image_processor.max_pixels = 28 * 28 * 2880
        self.model = Qwen2_5_VL_VLZipForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=self.torch_dtype,
            attn_implementation="flash_attention_2",
            trust_remote_code=True
        ).eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        print("Model loaded successfully.")

    def _prepare_conversation(self, data_sample):
        """Internal helper to build the conversation list (text and images)."""
        context = data_sample['context']
        images_paths = data_sample['image']
        question = data_sample['qas'][0]['question']
        text_segments = context.split('<image>')

        content_list = []
        image_idx = 0
        chunked_text = []

        for i, text_seg in enumerate(text_segments):
            cleaned_text = text_seg.strip()
            if cleaned_text:
                if self.use_text_compression:
                    # Use compression: collect chunked_text and use placeholder
                    chunked_text.append(cleaned_text)
                    content_list.append({
                        "type": "text",
                        "text": "<|TEXT_PLACEHOLDER|>",
                    })
                else:
                    # No compression: use original text directly
                    content_list.append({
                        "type": "text",
                        "text": cleaned_text,
                    })

            # Add image after text segment (except for the last segment)
            if i < len(images_paths):
                image_path = images_paths[image_idx]
                try:
                    if os.path.exists(image_path):
                        content_list.append({'type': 'image', 'image': Image.open(image_path).convert('RGB')})
                        image_idx += 1
                    else:
                        print(f"Warning: Image path does not exist for ID {data_sample['id']}: {image_path}")
                except Exception as e:
                    print(f"Error: Failed to load image {image_path} for ID {data_sample['id']}: {e}")
                    return None

        content_list.append({'type': 'text', 'text': f'\n\nQuestion: {question}'})
        messages = [{"role": "user", "content": content_list}]

        return messages, chunked_text

    def prepare_input(self, data_sample):
        """Prepares the input for the Qwen2.5-VL model."""
        messages, chunked_text = self._prepare_conversation(data_sample)
        if messages is None:
            return None

        chunked_inputs = None
        num_chunks_per_text = None
        if chunked_text is not None and len(chunked_text) > 0:
            chunked_inputs = self.processor.encode_chunked_text(chunked_text)
            num_chunks_per_text = chunked_inputs["num_chunks_per_text"]   
        model_inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", num_chunks_per_text=num_chunks_per_text
        )

        if chunked_inputs:
            model_inputs['chunked_input_ids'] = chunked_inputs["padded_chunks"].input_ids
            model_inputs['chunked_attention_mask'] = chunked_inputs["padded_chunks"].attention_mask

        return model_inputs.to(self.device)

    def predict(self, model_inputs):
        
        gen_kwargs = {"max_new_tokens": 1024, "do_sample": False}
        with torch.no_grad():
            pred_ids = self.model.generate(**model_inputs, **gen_kwargs)

        input_token_len = model_inputs.input_ids.shape[1]
        pred_ids = pred_ids[:, input_token_len:]
        
        response = self.processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        
        return response

