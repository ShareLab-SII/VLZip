from abc import ABC, abstractmethod
import torch

class BaseModelHandler(ABC):
    """
    Abstract Base Class for model handlers.
    Defines a common interface for loading models, preparing inputs, and running inference.
    """
    def __init__(self, model_path, torch_dtype=torch.bfloat16, **kwargs):
        self.model_path = model_path
        self.torch_dtype = torch_dtype
        self.model = None
        self.processor = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @abstractmethod
    def load_model(self):
        """Load the model and processor into memory."""
        pass

    @abstractmethod
    def prepare_input(self, data_sample):
        """
        Prepare the model-specific input from a raw data sample.
        
        Args:
            data_sample (dict): A single sample from the input JSON/JSONL file.
            
        Returns:
            A dictionary of tensors ready to be passed to the model's generate function.
            Can return None if the sample is invalid (e.g., image not found).
        """
        pass

    def predict(self, model_inputs):
        """
        Run inference using the prepared model inputs.
        
        Args:
            model_inputs (dict): The output from prepare_input.
            
        Returns:
            Tuple[torch.Tensor, int]: The generated token IDs and the length of the input tokens.
        """
        pass
