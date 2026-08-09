from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLConfig,
)

class Qwen2_5_VL_VLZipConfig(Qwen2_5_VLConfig):
    model_type = "qwen2_5_vl_vlzip"

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        vision_end_token_id=151653,

        visual_version="v2",
        visual_chunk_size = 100,
        visual_compressed_num = 16,
        textual_version = "v1",
        textual_chunk_size = 100,
        textual_compressed_num = 1,
        injected_layers = None,
        use_image_compression = True,
        use_text_compression = True,
        logits_chunk_size = 10*1024,  # Chunk size for computing logits during training to reduce memory
        **kwargs,
    ):
        super().__init__(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            vision_start_token_id=vision_start_token_id,
            vision_end_token_id=vision_end_token_id,
            **kwargs,
        )

        self.visual_version = visual_version
        self.visual_chunk_size = visual_chunk_size
        self.visual_compressed_num = visual_compressed_num
        self.textual_version = textual_version
        self.textual_chunk_size = textual_chunk_size
        self.textual_compressed_num = textual_compressed_num
        self.injected_layers = injected_layers
        if self.injected_layers == None:
            self.injected_layers = list(range(self.num_hidden_layers))
        self.use_image_compression = use_image_compression
        self.use_text_compression = use_text_compression
        self.logits_chunk_size = logits_chunk_size
        
__all__ = [
    "Qwen2_5_VL_VLZipConfig",
]