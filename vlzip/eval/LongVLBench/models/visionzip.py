import torch
import os
from PIL import Image
from .base_handler import BaseModelHandler

# Import your custom model and processor classes
from transformers import AutoProcessor

from qwen_visionzip.qwen2_5vl_visionzip import Qwen2_5_VLForConditionalGeneration


class VisionZip(BaseModelHandler):

    def __init__(self, model_path, use_chunking=True, **kwargs):
        super().__init__(model_path, **kwargs)

    def load_model(self):
        """Loads the CompressIT Qwen2.5-VL model and its custom processor."""
        print(f"Loading model from: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        print("Model loaded successfully.")

    def _prepare_conversation(self, data_sample):
        context = data_sample['context']
        images_paths = data_sample['image']
        question = data_sample['qas'][0]['question']

        # 按 <image> 分割 context
        text_segments = context.split('<image>')
        
        content_list = []
        image_idx = 0
        
        for i, text_seg in enumerate(text_segments):
            cleaned_text = text_seg.strip()
            if cleaned_text:
                content_list.append({'type': 'text', 'text': cleaned_text})

            # 在文本段后添加图像（除了最后一个文本段）
            if i < len(images_paths):
                image_path = images_paths[image_idx]
                try:
                    if os.path.exists(image_path):
                        # 直接添加图像对象
                        content_list.append({'type': 'image', 'image': Image.open(image_path).convert('RGB')})
                        image_idx += 1
                    else:
                        print(f"Warning: Image path does not exist for ID {data_sample['id']}: {image_path}")
                except Exception as e:
                    print(f"Error: Failed to load image {image_path} for ID {data_sample['id']}: {e}")
                    return None
        
        # 添加最后的问题
        content_list.append({'type': 'text', 'text': f'\n\nQuestion: {question}'})
        
        # 构建最终的 messages 格式
        messages = [
            {"role": "user", "content": content_list}
        ]
        
        return messages

    def prepare_input(self, data_sample):
        """Prepares the input for the Qwen2.5-VL model."""
        messages = self._prepare_conversation(data_sample)
        if messages is None:
            return None

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        images = [item['image'] for item in messages[0]['content'] if item['type'] == 'image']
        # images = None
        # The custom processor handles the chunked_text argument
        model_inputs = self.processor(
            text=text, 
            images=images, 
            return_tensors="pt"
        )
        
            
        return model_inputs.to(self.device)

    def predict(self, model_inputs):
        
        gen_kwargs = {"max_new_tokens": 1024, "do_sample": False}
        with torch.no_grad():
            pred_ids = self.model.generate(**model_inputs, **gen_kwargs)

        input_token_len = model_inputs.input_ids.shape[1]
        pred_ids = pred_ids[:, input_token_len:]
        
        response = self.processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        
        return response

