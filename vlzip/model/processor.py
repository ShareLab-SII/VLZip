import numpy as np

from transformers.models.qwen2_5_vl.processing_qwen2_5_vl import (
    Qwen2_5_VLProcessor,
    Qwen2_5_VLProcessorKwargs,
)

from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import ImageInput
from transformers.processing_utils import ImagesKwargs, MultiModalData, ProcessingKwargs, ProcessorMixin, Unpack, VideosKwargs
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
from transformers.video_utils import VideoInput
from transformers import AutoTokenizer

from typing import Optional, Union, List, Dict

class Qwen2_5_VL_VLZipProcessor(Qwen2_5_VLProcessor):
    r"""
    Constructs a Qwen2.5-VL processor which wraps a Qwen2.5-VL image processor and a Qwen2 tokenizer into a single processor.
    [`Qwen2_5_VLProcessor`] offers all the functionalities of [`Qwen2VLImageProcessor`] and [`Qwen2TokenizerFast`]. See the
    [`~Qwen2_5_VLProcessor.__call__`] and [`~Qwen2_5_VLProcessor.decode`] for more information.
    Args:
        image_processor ([`Qwen2VLImageProcessor`], *optional*):
            The image processor is a required input.
        tokenizer ([`Qwen2TokenizerFast`], *optional*):
            The tokenizer is a required input.
        video_processor ([`Qwen2_5_VLVideoProcessor`], *optional*):
            The video processor is a required input.
        chat_template (`str`, *optional*): A Jinja template which will be used to convert lists of messages
            in a chat into a tokenizable string.
    """

    attributes = ["image_processor", "tokenizer", "video_processor"]

    image_processor_class = "AutoImageProcessor"
    video_processor_class = "AutoVideoProcessor"
    tokenizer_class = ("Qwen2Tokenizer", "Qwen2TokenizerFast")
    

    def __init__(self, image_processor=None, tokenizer=None, video_processor=None, chat_template=None,
                 visual_compressed_num=16,
                 textual_compressed_num=1,
                 visual_chunk_size=100,
                 textual_chunk_size=100,
                 use_image_compression=True,
                 encoder_tokenizer_path=None,
                 **kwargs):
        super().__init__(image_processor, tokenizer, video_processor, chat_template=chat_template, **kwargs)
        self.visual_compressed_num = visual_compressed_num
        self.textual_compressed_num = textual_compressed_num
        self.visual_chunk_size = visual_chunk_size
        self.textual_chunk_size = textual_chunk_size
        self.encoder_tokenizer_path = encoder_tokenizer_path
        self.use_image_compression = use_image_compression

        # The text-encoder tokenizer only turns text chunks into token ids; the actual
        # text embedding happens inside the model. Qwen2.5-VL shares the same base vocab
        # as Qwen2.5 (0.5B), so for plain-text chunks the two produce identical ids.
        # When encoder_tokenizer_path is None we reuse the main tokenizer, which removes
        # the extra Qwen2.5-0.5B download dependency.
        if encoder_tokenizer_path is None:
            self.encoder_tokenizer = self.tokenizer
        else:
            self.encoder_tokenizer = AutoTokenizer.from_pretrained(
                encoder_tokenizer_path, truncation=False, padding_side='right'
            )
        self.text_placeholder = '<|TEXT_PLACEHOLDER|>'

    def encode_chunked_text(self, chunked_text: List[str] = None):
        """
        Tokenize, chunk, and pad a list of long-text strings.

        Args:
            chunked_text (List[str]): A list of long-text strings, each an independent
                piece of text to be chunked for text compression.

        Returns:
            Dict[str, Any]: A dict containing:
                - "padded_chunks" (BatchEncoding): a Hugging Face BatchEncoding with
                  'input_ids' and 'attention_mask' PyTorch tensors, of shape
                  (total_num_chunks, textual_chunk_size).
                - "num_chunks_per_text" (List[int]): number of chunks each input text
                  was split into.
        """
        if self.encoder_tokenizer is None:
            raise RuntimeError("encoder_tokenizer was not initialized; cannot run encode_chunked_text().")

        if not chunked_text:
            return {
                "padded_chunks": None,
                "num_chunks_per_text": []
            }

        all_chunks = []
        num_chunks_per_text = []

        for text in chunked_text:
            # No special tokens (e.g. <s>, </s>) since we're chunking raw text content.
            token_ids = self.encoder_tokenizer(text, add_special_tokens=False).input_ids

            # Empty or tokenizer-ignored-only text can yield no tokens.
            if not token_ids:
                num_chunks_per_text.append(0)
                continue

            chunks = [token_ids[i:i + self.textual_chunk_size] for i in range(0, len(token_ids), self.textual_chunk_size)]

            all_chunks.extend(chunks)
            num_chunks_per_text.append(len(chunks))

        # All input texts may be empty, leaving all_chunks empty too.
        if not all_chunks:
             return {
                "padded_chunks": self.encoder_tokenizer.pad({'input_ids': []}, return_tensors='pt', padding_side='right'),
                "num_chunks_per_text": num_chunks_per_text
            }

        padded_inputs = self.encoder_tokenizer.pad(
            {'input_ids': all_chunks},
            padding='longest',
            return_tensors='pt',
            padding_side='right',
        )

        return {
            "padded_chunks": padded_inputs,
            "num_chunks_per_text": num_chunks_per_text
        }


    def __call__(
        self,
        images: Optional[ImageInput] = None,
        text: Union[TextInput, PreTokenizedInput, list[TextInput], list[PreTokenizedInput]] = None,
        videos: Optional[VideoInput] = None,
        num_chunks_per_text: List[int] = None,
        **kwargs: Unpack[Qwen2_5_VLProcessorKwargs],
    ) -> BatchFeature:
        """
        Main method to prepare for the model one or several sequences(s) and image(s). This method forwards the `text`
        and `kwargs` arguments to Qwen2TokenizerFast's [`~Qwen2TokenizerFast.__call__`] if `text` is not `None` to encode
        the text. To prepare the vision inputs, this method forwards the `vision_infos` and `kwargs` arguments to
        Qwen2VLImageProcessor's [`~Qwen2VLImageProcessor.__call__`] if `vision_infos` is not `None`.

        Args:
            images (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor`, `list[PIL.Image.Image]`, `list[np.ndarray]`, `list[torch.Tensor]`):
                The image or batch of images to be prepared. Each image can be a PIL image, NumPy array or PyTorch
                tensor. Both channels-first and channels-last formats are supported.
            text (`str`, `list[str]`, `list[list[str]]`):
                The sequence or batch of sequences to be encoded. Each sequence can be a string or a list of strings
                (pretokenized string). If the sequences are provided as list of strings (pretokenized), you must set
                `is_split_into_words=True` (to lift the ambiguity with a batch of sequences).
            videos (`np.ndarray`, `torch.Tensor`, `list[np.ndarray]`, `list[torch.Tensor]`):
                The image or batch of videos to be prepared. Each video can be a 4D NumPy array or PyTorch
                tensor, or a nested list of 3D frames. Both channels-first and channels-last formats are supported.
            return_tensors (`str` or [`~utils.TensorType`], *optional*):
                If set, will return tensors of a particular framework. Acceptable values are:
                - `'tf'`: Return TensorFlow `tf.constant` objects.
                - `'pt'`: Return PyTorch `torch.Tensor` objects.
                - `'np'`: Return NumPy `np.ndarray` objects.
                - `'jax'`: Return JAX `jnp.ndarray` objects.

        Returns:
            [`BatchFeature`]: A [`BatchFeature`] with the following fields:

            - **input_ids** -- List of token ids to be fed to a model. Returned when `text` is not `None`.
            - **attention_mask** -- List of indices specifying which tokens should be attended to by the model (when
              `return_attention_mask=True` or if *"attention_mask"* is in `self.model_input_names` and if `text` is not
              `None`).
            - **pixel_values** -- Pixel values to be fed to a model. Returned when `images` is not `None`.
            - **pixel_values_videos** -- Pixel values of videos to be fed to a model. Returned when `videos` is not `None`.
            - **image_grid_thw** -- List of image 3D grid in LLM. Returned when `images` is not `None`.
            - **video_grid_thw** -- List of video 3D grid in LLM. Returned when `videos` is not `None`.
            - **second_per_grid_ts** -- List of video seconds per time grid. Returned when `videos` is not `None`.
        """
        output_kwargs = self._merge_kwargs(
            Qwen2_5_VLProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        image_inputs = videos_inputs = {}
        if images is not None:
            image_inputs = self.image_processor(images=images, **output_kwargs["images_kwargs"])
            image_grid_thw = image_inputs["image_grid_thw"]

        if videos is not None:
            fps = output_kwargs["videos_kwargs"].get("fps", 2.0)
            videos_inputs = self.video_processor(videos=videos, **output_kwargs["videos_kwargs"])
            video_grid_thw = videos_inputs["video_grid_thw"]

            if isinstance(fps, (int, float)):
                second_per_grid_ts = [self.video_processor.temporal_patch_size / fps] * len(video_grid_thw)
            elif hasattr(fps, "__len__") and len(fps) == len(video_grid_thw):
                second_per_grid_ts = [self.video_processor.temporal_patch_size / tmp for tmp in fps]
            else:
                raise ValueError(
                    f"The length of fps ({len(fps) if hasattr(fps, '__len__') else fps}) must be equal to the length of video_grid_thw ({len(video_grid_thw)}) or fps should be a single number."
                )
            videos_inputs.update({"second_per_grid_ts": second_per_grid_ts})

        if not isinstance(text, list):
            text = [text]

        text = text.copy()  # below lines change text in-place
        if images is not None:
            merge_length = self.image_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.image_token in text[i]:
                    num_image_tokens = image_grid_thw[index].prod() // merge_length
                    num_image_chunks = (num_image_tokens + self.visual_chunk_size - 1) // self.visual_chunk_size  # ceil division
                    if self.use_image_compression:
                        text[i] = text[i].replace(self.image_token, "<|placeholder|>" * num_image_chunks * self.visual_compressed_num, 1)
                    else:
                        text[i] = text[i].replace(self.image_token, "<|placeholder|>" * num_image_tokens, 1)
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.image_token)

        if videos is not None:
            # NOTE: video compression is not implemented yet. Unlike the image branch above,
            # video placeholders always expand to the raw (uncompressed) token count, regardless
            # of use_image_compression. Video inputs currently pay the full uncompressed token cost.
            merge_length = self.video_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.video_token in text[i]:
                    num_video_tokens = video_grid_thw[index].prod() // merge_length
                    text[i] = text[i].replace(self.video_token, "<|placeholder|>" * num_video_tokens, 1)
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.video_token)

        # Expand each <|TEXT_PLACEHOLDER|> into textual_compressed_num compressed-text tokens
        # per chunk. 
        if num_chunks_per_text is not None:
            for i in range(len(text)):
                index = 0
                while self.text_placeholder in text[i]:
                    text[i] = text[i].replace(self.text_placeholder, "<|placeholder|>" * self.textual_compressed_num * num_chunks_per_text[index], 1)
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.text_placeholder)

        return_tensors = output_kwargs["text_kwargs"].pop("return_tensors", None)
        return_mm_token_type_ids = output_kwargs["text_kwargs"].pop("return_mm_token_type_ids", None)
        text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])
        self._check_special_mm_tokens(text, text_inputs, modalities=["image", "video"])

        if return_mm_token_type_ids:
            array_ids = np.array(text_inputs["input_ids"])
            mm_token_type_ids = np.zeros_like(text_inputs["input_ids"])
            mm_token_type_ids[array_ids == self.image_token_id] = 1
            text_inputs["mm_token_type_ids"] = mm_token_type_ids.tolist()

        return BatchFeature(data={**text_inputs, **image_inputs, **videos_inputs}, tensor_type=return_tensors)

__all__ = ["Qwen2_5_VL_VLZipProcessor"]
