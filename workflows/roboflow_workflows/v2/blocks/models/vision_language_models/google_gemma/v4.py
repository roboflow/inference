"""Ask Google's Gemma 4 about each image through OpenRouter.

Canonical type: ``roboflow_core/google_gemma@v4``.
"""

from typing import Any, Dict, List, Literal, Optional
import uuid
from pydantic import Field, StrictFloat, StrictInt, StrictStr, model_validator
from roboflow_workflows.v2.blocks.models.vision_language_models._shared.compatible_vendors import (
    model_slug,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.chat import (
    DEFAULT_MANAGED_KEY,
    REASONING_EFFORT_OPTIONS,
    TASK_METADATA,
    WORK_OPERATIONS,
    ProxyApiKey,
    check_task_fields,
    third_party_model,
    token_outputs,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.decoding import (
    decode_vlm_output,
    vlm_prediction_outputs,
)
from roboflow_workflows.v2.blocks.models.vision_language_models.openrouter.v3 import (
    DETECTION_TASK,
    LEGACY_DETECTION_BOX_FORMAT,
    OPENROUTER_TASKS,
    PRIVACY_LEVEL_METADATA,
    OpenRouterBlockBase,
    OpenRouterTask,
    PrivacyLevel,
    openrouter_task_messages,
)
from roboflow_workflows.v2.data.batch import Batch
from roboflow_workflows.v2.data.image_kinds import IMAGE_KIND
from roboflow_workflows.v2.data.kinds import (
    FLOAT_KIND,
    LIST_OF_VALUES_KIND,
    STRING_KIND,
)
from roboflow_workflows.v2.data.language import LANGUAGE_MODEL_OUTPUT_KIND
from roboflow_workflows.v2.engine.declaration import (
    BlockParams,
    DependentResource,
    Output,
    Ref,
)

GEMMA_MODELS = {
    "Gemma 4 31B - OpenRouter": "google/gemma-4-31b-it",
    "Gemma 4 26B A4B - OpenRouter": "google/gemma-4-26b-a4b-it",
}


class GoogleGemmaBlock(OpenRouterBlockBase):
    """Ask Google's Gemma 4 about each image through OpenRouter.

    Example: ``task_type="object-detection"`` with ``classes=["car"]`` returns
    the raw ``output`` and ``predictions`` as detections in image pixels.
    ``api_key="rf_key:account"`` (the default) bills the host's Roboflow
    account through its platform client; an ``sk-or-...`` key or a secret
    calls OpenRouter directly.
    """

    type = "roboflow_core/google_gemma@v4"
    metadata = {
        "name": "Google Gemma",
        "port_of": "roboflow_core/google_gemma@v4",
        "section": "model",
        "license": "Gemma Terms of Use",
        "task_metadata": {task: TASK_METADATA[task] for task in OPENROUTER_TASKS},
        "privacy_level_metadata": PRIVACY_LEVEL_METADATA,
        "recommended_parsers": {"structured-answering": "roboflow_core/json_parser@v1"},
    }
    outputs = {
        "output": Output(
            STRING_KIND,
            LANGUAGE_MODEL_OUTPUT_KIND,
            source="images",
            description="The model's raw answer to this image.",
        ),
        "classes": Output(
            LIST_OF_VALUES_KIND, source="images", description="The step's classes."
        ),
        **token_outputs(source="images"),
        **vlm_prediction_outputs("unconstrained", source="images"),
    }
    output_fields = ("task_type",)

    class Params(BlockParams):
        images: Ref(IMAGE_KIND, batch="always") = Field(  # noqa: F821
            description="Images to ask about; one request per image."
        )
        task_type: OpenRouterTask = Field(
            default="unconstrained",
            description="What to ask: a free prompt, OCR, captions, classification, structured answers or detection.",
            examples=["object-detection"],
        )
        prompt: Optional[StrictStr] | Ref(STRING_KIND, allow_none=True) = Field(
            default=None,
            description="Prompt for 'unconstrained' and question for 'visual-question-answering'.",
            examples=["my prompt", "$inputs.prompt"],
        )
        output_structure: Optional[Dict[str, StrictStr]] = Field(
            default=None,
            description="For 'structured-answering': answer field names and their descriptions.",
            examples=[{"my_key": "description"}],
        )
        classes: Optional[List[StrictStr]] | Ref(
            LIST_OF_VALUES_KIND, allow_none=True
        ) = Field(
            default=None,
            description="Class names for classification and detection.",
            examples=[["class-a", "class-b"], "$inputs.classes"],
        )
        model_version: Literal[tuple(GEMMA_MODELS)] | Ref(STRING_KIND) = Field(
            default="Gemma 4 31B - OpenRouter",
            description="Gemma model served by OpenRouter.",
            examples=["Gemma 4 31B - OpenRouter", "$inputs.gemma_model"],
        )
        api_key: ProxyApiKey = Field(
            default=DEFAULT_MANAGED_KEY,
            description=(
                "OpenRouter key as a secret or string, or 'rf_key:account' / "
                "'rf_key:user:ID' to use a key stored with Roboflow."
            ),
            examples=["rf_key:account", "sk-or-...", "$inputs.openrouter_api_key"],
        )
        privacy_level: PrivacyLevel = Field(
            default="deny",
            description=(
                "Provider privacy filter. Stricter levels reduce the pool of "
                "providers and may increase per-call cost on the managed key."
            ),
            examples=["deny"],
        )
        max_tokens: StrictInt = Field(
            default=2048,
            gt=1,
            description="Most output tokens; reasoning models spend some on thinking.",
            examples=[2048],
        )
        temperature: StrictFloat | Ref(FLOAT_KIND) = Field(
            default=0.1,
            ge=0.0,
            le=2.0,
            description="Sampling temperature.",
            examples=[0.1],
        )
        reasoning_effort: Optional[Literal[REASONING_EFFORT_OPTIONS]] | Ref(
            STRING_KIND, allow_none=True
        ) = Field(
            default=None,
            description=(
                "Sent as OpenRouter `reasoning`; 'none' disables it. None keeps the "
                "model's default. A model rejecting it is retried without it."
            ),
            examples=["low", "$inputs.reasoning_effort"],
        )
        max_concurrent_requests: Optional[StrictInt] = Field(
            default=None,
            ge=1,
            description="Concurrent requests per batch. Defaults to the host setting.",
            examples=[4],
        )

        @model_validator(mode="after")
        def _task_fields_present(self) -> "GoogleGemmaBlock.Params":
            check_task_fields(
                self.task_type,
                prompt=self.prompt,
                classes=self.classes,
                output_structure=self.output_structure,
            )

            return self

    @classmethod
    def describe_outputs(cls, params: BlockParams) -> Dict[str, Output]:
        """Narrow ``predictions`` to the kind the configured task decodes."""
        outputs = {
            **cls.outputs,
            **vlm_prediction_outputs(params.task_type, source="images"),
        }

        return outputs

    @classmethod
    def discover_dependent_resources(
        cls, params: BlockParams
    ) -> List[DependentResource]:
        """Report the OpenRouter model the step calls."""
        model_id = GEMMA_MODELS.get(params.model_version, params.model_version)
        resources = [
            third_party_model(
                model_id, provider="openrouter", resource="openrouter_http_client"
            )
        ]

        return resources

    @classmethod
    def discover_work_operations(cls, params: BlockParams) -> List[Any]:
        """Report remote inference and image encoding."""
        operations = list(WORK_OPERATIONS)

        return operations

    @classmethod
    def discover_restrictions(cls, params: BlockParams) -> List[Any]:
        """Declare that the step has no runtime restrictions."""
        return []

    def run(
        self,
        *,
        images: Batch,
        task_type: str,
        prompt: Optional[str],
        output_structure: Optional[Dict[str, str]],
        classes: Optional[List[str]],
        model_version: str,
        api_key: Any,
        privacy_level: str,
        max_tokens: int,
        temperature: float,
        reasoning_effort: Optional[str],
        max_concurrent_requests: Optional[int],
    ) -> List[Dict[str, Any]]:
        """Send one request per image and decode each answer.

        Args:
            images: The batch of images.
            task_type: What to ask.
            prompt: Prompt or question.
            output_structure: Fields of a structured answer.
            classes: Class names.
            model_version: A ``GEMMA_MODELS`` label.
            api_key: OpenRouter key, secret or managed ``rf_key:`` reference.
            privacy_level: ``allow``, ``deny`` or ``zdr``.
            max_tokens: Output token limit.
            temperature: Sampling temperature.
            reasoning_effort: Reasoning level or ``None``.
            max_concurrent_requests: Per-batch limit. Defaults to the host setting.

        Returns:
            One ``{"output", "classes", "input_tokens", "output_tokens",
            "predictions", "error_status", "inference_id"}`` per image.

        Raises:
            ValueError: On an unknown model label, before any request.
            SecretUnavailableError: When a key was read back from a recording.
            ChatRequestError: When a request fails; nothing is decoded.
        """
        model = model_slug(model_version, models=GEMMA_MODELS)
        prompts = (
            openrouter_task_messages(
                task_type,
                image=image,
                prompt=prompt,
                output_structure=output_structure,
                classes=classes,
                detection_format=LEGACY_DETECTION_BOX_FORMAT,
            )
            for image in images
        )
        answers = self.ask_all(
            prompts,
            api_key=api_key,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            privacy_level=privacy_level,
            reasoning_effort=reasoning_effort,
            max_concurrent_requests=max_concurrent_requests,
        )

        results = []
        for image, answer in zip(images, answers):
            inference_id = uuid.uuid4().hex
            error_status, predictions = decode_vlm_output(
                task_type,
                answer.text,
                truncated=answer.truncated,
                image=image,
                classes=classes,
                inference_id=inference_id,
                box_format=(
                    LEGACY_DETECTION_BOX_FORMAT if task_type == DETECTION_TASK else None
                ),
            )
            results.append(
                {
                    "output": answer.text,
                    "classes": classes,
                    "input_tokens": answer.input_tokens,
                    "output_tokens": answer.output_tokens,
                    "predictions": predictions,
                    "error_status": error_status,
                    "inference_id": inference_id,
                }
            )

        return results
