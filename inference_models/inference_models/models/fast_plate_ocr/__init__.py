from inference_models.weights_providers.entities import Quantization

# FP16 rounding can change the decoded plate string.
DEFAULT_QUANTIZATION = Quantization.FP32
