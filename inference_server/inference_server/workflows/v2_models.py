"""Model interfaces backed by existing authenticated gateway actions."""

import torch
from fastapi import HTTPException

from inference_model_manager.pipelines import (
    DISABLED_STAGE,
    PIPELINE_FAMILIES,
    pipeline_model_id,
)
from inference_server.legacy.action_recognition import ACTION_RECOGNITION_TASK


class _Embeddings:
    def __init__(self, provider, model_id):
        self.provider = provider
        self.model_id = model_id

    def embed_text(self, texts):
        return self.provider.run_tensor_native_inference(
            self.model_id, action="embed-text", texts=texts, output_device="cpu"
        )

    def embed_images(self, images, *, input_color_format):
        # Both outputs live on the same device, even when text is cached
        # before the first image or input devices vary across frames.
        return self.provider.run_tensor_native_inference(
            self.model_id,
            action="embed-image",
            images=images,
            input_color_format=input_color_format,
            output_device="cpu",
        )


class _VisionLanguage:
    def __init__(self, provider, model_id):
        self.provider = provider
        self.model_id = model_id

    def prompt(
        self,
        images,
        *,
        prompt,
        input_color_format,
        task=None,
        enable_thinking=None,
        max_new_tokens=None
    ):
        if isinstance(images, torch.Tensor):
            images = [images]
        # Florence's native gateway derives its task from the prompt token.
        if task is not None and task != prompt.split(">")[0] + ">":
            raise HTTPException(
                422, "Unsupported Florence task and prompt combination."
            )
        return self.provider.run_tensor_native_inference(
            self.model_id,
            images=images,
            output_device=images[0].device,
            prompt=prompt,
            input_color_format=input_color_format,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
        )

    def detect(self, images, *, classes, input_color_format, max_new_tokens=None):
        return self.provider.run_tensor_native_inference(
            self.model_id,
            images=images,
            output_device=images[0].device,
            classes=classes,
            input_color_format=input_color_format,
            max_new_tokens=max_new_tokens,
        )


class _SAM3:
    def __init__(self, provider, model_id):
        self.provider = provider
        self.model_id = model_id

    def segment_with_text_prompts(
        self, images, *, prompts, output_prob_thresh, mask_format
    ):
        if mask_format != "dense":
            raise HTTPException(422, "SAM3 gateway requires dense masks.")
        return self.provider.run_tensor_native_inference(
            self.model_id,
            images=images,
            prompts=prompts,
            output_prob_thresh=output_prob_thresh,
            input_color_format="rgb",
        )


class _PPOCRStage:
    """Expose one authorized, single-stage PP-OCR pipeline as a callable."""

    def __init__(self, provider, *, stage, size):
        self.provider = provider
        self.detection = stage == 0
        tokens = [DISABLED_STAGE, DISABLED_STAGE]
        tokens[stage] = size
        self.model_id = pipeline_model_id("pp_ocr", tokens)

    def __call__(self, images, input_color_format="bgr"):
        # PP-OCR sends RGB tensors to its first stage and cropped OpenCV
        # BGR arrays to the recognizer. Reading order and cropping run on CPU.
        texts, boxes = self.provider.run_tensor_native_inference(
            self.model_id,
            images=images,
            input_color_format=input_color_format,
            output_device="cpu",
        )
        return boxes if self.detection else texts


def load_model(request, *, provider, phased):
    """Select an adapter without bypassing server model authorization.

    Args:
        request: One V2 model request.
        provider: Gateway provider owned by this request or video session.
        phased: Existing adapter for pre_process, forward and post_process.

    Returns:
        The model interface expected for the authorized task.

    Raises:
        HTTPException: Explicit package selection is unsupported.
    """
    if request.model_package_id is not None:
        raise HTTPException(
            422, "Explicit model packages require a native model owner."
        )

    model_id = request.model_id
    prefix, _, size = model_id.partition("/")
    family = PIPELINE_FAMILIES["pp_ocr"]
    if (
        prefix in family.stage_prefixes
        and size in family.stage_tokens
        and size != DISABLED_STAGE
    ):
        return _PPOCRStage(
            provider, stage=family.stage_prefixes.index(prefix), size=size
        )

    task = provider.task_type(model_id)
    if task == ACTION_RECOGNITION_TASK:
        return provider.load_action_recognition_model(model_id)
    if task == "embedding":
        return _Embeddings(provider, model_id)
    if task == "vlm":
        return _VisionLanguage(provider, model_id)
    if task == "interactive-instance-segmentation":
        return _SAM3(provider, model_id)

    return phased(request, provider=provider)
