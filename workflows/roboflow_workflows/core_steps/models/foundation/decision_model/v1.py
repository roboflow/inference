"""Typed decisions per image or recorded clip."""

import json
from functools import partial
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator
from roboflow_workflows.core_steps.common.token_usage import TOKEN_OUTPUT_DEFINITIONS
from roboflow_workflows.core_steps.common.utils import run_in_parallel
from roboflow_workflows.core_steps.flow_control.openai_decisions_switch.v1 import (
    build_image_context,
)
from roboflow_workflows.core_steps.models.foundation.decision_model._providers import (
    ANSWER_OUTPUTS,
    JEV,
    MODELS,
    Media,
    QuestionType,
    _decide,
    _Request,
)
from roboflow_workflows.environment import (
    WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    BOOLEAN_KIND,
    DICTIONARY_KIND,
    FLOAT_KIND,
    FLOAT_ZERO_TO_ONE_KIND,
    IMAGE_KIND,
    LIST_OF_VALUES_KIND,
    ROBOFLOW_MANAGED_KEY,
    SECRET_KIND,
    STRING_KIND,
    VIDEO_CLIP_ANCHOR_KIND,
    FloatZeroToOne,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    AirGappedAvailability,
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
    third_party_model,
)
from roboflow_workflows.prototypes.platform_client import (
    OFFLINE_PLATFORM_CLIENT,
    RoboflowPlatformClient,
)

_LONG_DESCRIPTION = """
Ask one question or a list of questions about an image or recorded video clip. Change the model without
changing the selectors in later steps. Each item in a batch gets its own request.

* **Predicate** returns the probability of yes and a boolean `decision` that is
  true at or above `threshold`. Connect it to Continue If or Expression.
* **Choice** returns the selected `choice`, its `probability` and the
  `probabilities` of all options. Route the choice with Switch Case.
* **Score** returns a fractional `score` on a scale from zero to the index of
  the last option, plus the probability of each level in `probabilities`.

All models take images. Jev 1.16 uses Roboflow credits via OpenRouter.
For a list, each entry in `answers` corresponds to the same position in the
input. All questions use the same type, options and threshold. Missing or invalid
answers have their own `error_status`. Token counts cover the whole request.

For video, select Gemini Decision 2 and connect the
`anchor` of a Video Clip Recorder. The block sends the recorded pre-roll just
before the trigger. Keep the recorder running on every frame and put a Rate
Limiter before this block to control how often it calls the model.

A refusal, invalid answer or unavailable clip sets `error_status` to true and
leaves the answer empty. A failed provider request fails the step.
"""


def _validate_inputs(
    question: str | list[str],
    *,
    options: str | list[str],
    question_type: QuestionType,
    model: str,
    descriptions: dict[str, str],
    image_labels: list[str],
    image_count: int,
    max_image_size: int | None,
) -> None:
    questions = question if isinstance(question, list) else [question]
    if not questions or any(not isinstance(q, str) or not q.strip() for q in questions):
        raise ValueError("Provide a non-empty question.")
    if len(questions) > (400 if model == "gpt-6-luna" else 1000):
        raise ValueError("Too many questions for the selected model.")
    if (
        model == JEV
        and max_image_size is not None
        and not 280 <= max_image_size <= 1568
    ):
        raise ValueError("Jev image size must be between 280 and 1568 pixels.")
    if question_type == "predicate":
        if descriptions or image_labels or image_count:
            raise ValueError(
                "Examples and descriptions require choice or score questions."
            )
        return
    if image_labels and len(image_labels) != image_count:
        raise ValueError("Provide one label per example image.")
    if isinstance(options, str):
        # The engine resolves a selector before run() validates the resulting list.
        return
    if any(
        not isinstance(value, str) or not value or value.strip() != value
        for value in options
    ):
        raise ValueError("Options must be non-empty with no surrounding whitespace.")
    if not 2 <= len(options) <= 255 or len(set(options)) != len(options):
        raise ValueError("Provide 2 to 255 distinct options for choice or score.")
    if model == JEV and question_type == "score" and len(options) > 10:
        raise ValueError("Jev supports up to ten score levels.")
    if question_type == "choice" and any(
        len(value) > 128 or not value.isprintable() for value in options
    ):
        raise ValueError("Use up to 128 printable characters per choice.")
    if not (set(descriptions) | set(image_labels)).issubset(options):
        raise ValueError("Use option labels for descriptions and example images.")
    if image_count and not image_labels and len(options) != image_count:
        raise ValueError("Provide one image per option or specify option_image_labels.")


class BlockManifest(WorkflowBlockManifest):
    """Describe the Decision Model inputs and the outputs of each question type."""

    model_config = ConfigDict(
        json_schema_extra={
            "name": "Decision Model",
            "version": "v1",
            "short_description": "Answer yes/no, multiple-choice or scoring questions about an image or clip.",
            "long_description": _LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "model",
            "search_keywords": [
                "OpenAI",
                "Gemini",
                "Jev",
                "OpenRouter",
                "decisions",
                "boolean",
                "video",
                "probability",
            ],
            "ui_manifest": {"section": "model", "icon": "fal fa-atom"},
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/decision_model@v1"]
    media: Selector(kind=[IMAGE_KIND, VIDEO_CLIP_ANCHOR_KIND]) = Field(
        description="Image or Video Clip Recorder anchor. Video requires Gemini Decision 2.",
        examples=["$inputs.image", "$steps.recorder.anchor"],
    )
    model_version: Literal[tuple(MODELS)] = Field(
        default="gpt-6-luna",
        description="Jev 1.16 requires Roboflow credits via OpenRouter. Only Gemini accepts clips.",
        json_schema_extra={
            "always_visible": True,
            "values_metadata": {
                key: {"name": model.name} for key, model in MODELS.items()
            },
        },
    )
    question_type: QuestionType = Field(
        default="predicate",
        description="Ask a yes/no question, choose one option or rate the input on an ordered scale.",
        json_schema_extra={
            "always_visible": True,
            "values_metadata": {
                "predicate": {"name": "Yes / No"},
                "choice": {"name": "Multiple Choice"},
                "score": {"name": "Score"},
            },
        },
    )
    question: Selector(kind=[STRING_KIND, LIST_OF_VALUES_KIND]) | str | list[str] = (
        Field(
            description="One question or a list to ask together in one request per item.",
            examples=["Is the package damaged?", "$inputs.question"],
            json_schema_extra={"multiline": True},
        )
    )
    options: Selector(kind=[LIST_OF_VALUES_KIND]) | list[str] = Field(
        default_factory=list,
        description="Two to 255 distinct choices or ordered score levels, lowest first.",
        examples=[["intact", "dented", "crushed"], "$inputs.options"],
        json_schema_extra={
            "relevant_for": {
                "question_type": {"values": {"choice", "score"}, "required": True}
            }
        },
    )
    option_descriptions: dict[str, str] = Field(
        default_factory=dict,
        description="Optional guidance keyed by choice or score label.",
        examples=[{"dented": "A visible indentation with no broken seams."}],
        json_schema_extra={
            "relevant_for": {"question_type": {"values": {"choice", "score"}}}
        },
    )
    option_images: list[Selector(kind=[IMAGE_KIND])] = Field(
        default_factory=list,
        description="Example images in option order. Use option_image_labels to skip or repeat options.",
        examples=[["$inputs.intact", "$inputs.dented"]],
        json_schema_extra={
            "relevant_for": {"question_type": {"values": {"choice", "score"}}}
        },
    )
    option_image_labels: list[str] = Field(
        default_factory=list,
        description="One label per example image. Repeat a label to give it multiple examples. Defaults to the options in order.",
        examples=[["dented", "dented"]],
        json_schema_extra={
            "relevant_for": {"question_type": {"values": {"choice", "score"}}}
        },
    )
    max_image_size: int | None = Field(
        default=None,
        ge=1,
        description="Maximum long edge in pixels for the target and example images. Keeps aspect ratio. Jev requires 280–1568 pixels.",
    )
    threshold: FloatZeroToOne | Selector(kind=[FLOAT_ZERO_TO_ONE_KIND]) = Field(
        default=0.5,
        description="Minimum probability of yes for a true decision.",
        examples=[0.8, "$inputs.threshold"],
        json_schema_extra={
            "relevant_for": {"question_type": {"values": {"predicate"}}}
        },
    )
    context: dict[str, Selector() | str | int | float | bool] = Field(
        default_factory=dict,
        description="Optional named values sent as JSON alongside each image or clip.",
        examples=[{"air_temperature_c": "$inputs.air_temperature_c"}],
    )
    api_key: Selector(kind=[STRING_KIND, SECRET_KIND, ROBOFLOW_MANAGED_KEY]) | str = (
        Field(
            default="rf_key:account",
            description="Use Roboflow credits, a workspace key or your own key for the selected provider.",
            examples=["rf_key:account", "$inputs.provider_key"],
            private=True,
        )
    )
    max_concurrent_requests: int | None = Field(
        default=None,
        ge=1,
        description="Limit concurrent requests per batch. Defaults to the engine's concurrency setting.",
    )

    @model_validator(mode="after")
    def _validate_question(self) -> "BlockManifest":
        _validate_inputs(
            self.question,
            options=self.options,
            question_type=self.question_type,
            model=self.model_version,
            descriptions=self.option_descriptions,
            image_labels=self.option_image_labels,
            image_count=len(self.option_images),
            max_image_size=self.max_image_size,
        )
        return self

    @classmethod
    def get_air_gapped_availability(cls) -> AirGappedAvailability:
        return AirGappedAvailability(available=False, reason="requires_internet")

    @classmethod
    def get_parameters_accepting_batches(cls) -> list[str]:
        return ["media"]

    @classmethod
    def get_parameters_accepting_batches_and_scalars(cls) -> list[str]:
        return ["context", "option_images"]

    @classmethod
    def describe_outputs(cls) -> list[OutputDefinition]:
        return [
            OutputDefinition(name="answers", kind=[LIST_OF_VALUES_KIND]),
            OutputDefinition(name="decision", kind=[BOOLEAN_KIND]),
            OutputDefinition(name="probability", kind=[FLOAT_ZERO_TO_ONE_KIND]),
            OutputDefinition(name="choice", kind=[STRING_KIND]),
            OutputDefinition(name="score", kind=[FLOAT_KIND]),
            OutputDefinition(name="probabilities", kind=[DICTIONARY_KIND]),
            OutputDefinition(name="error_status", kind=[BOOLEAN_KIND]),
            *TOKEN_OUTPUT_DEFINITIONS,
        ]

    def get_actual_outputs(self) -> list[OutputDefinition]:
        names = {
            *ANSWER_OUTPUTS[self.question_type],
            "answers",
            "error_status",
            "input_tokens",
            "output_tokens",
        }
        return [output for output in self.describe_outputs() if output.name in names]

    @classmethod
    def get_execution_engine_compatibility(cls) -> str:
        return ">=1.20.0,<2.0.0"

    def discover_dependent_resources(self) -> list[DependentResource]:
        return [
            third_party_model(
                provider=MODELS[self.model_version].provider,
                model_id=self.model_version,
            )
        ]

    def discover_work_operations(self) -> list[WorkOperation]:
        return [
            WorkOperation.MODEL_INFERENCE,
            WorkOperation.EXTERNAL_REQUEST,
            WorkOperation.IMAGE_ENCODING,
        ]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )


class DecisionModelBlockV1(WorkflowBlock):
    """Run provider-neutral questions for each item in a batch."""

    def __init__(
        self,
        api_key: str | None,
        platform_client: RoboflowPlatformClient = OFFLINE_PLATFORM_CLIENT,
    ):
        self._api_key = api_key
        self._platform_client = platform_client

    @classmethod
    def get_init_parameters(cls) -> list[str]:
        return ["api_key", "platform_client"]

    @classmethod
    def get_manifest(cls) -> type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        media: Batch[Media],
        model_version: str,
        question_type: QuestionType,
        question: str | list[str],
        options: list[str],
        threshold: float,
        context: dict[str, Any],
        api_key: str,
        max_concurrent_requests: int | None,
        option_descriptions: dict[str, str],
        option_images: list[Batch[WorkflowImageData]],
        option_image_labels: list[str],
        max_image_size: int | None,
    ) -> BlockResult:
        """Evaluate the same question independently for each item.

        Args:
            media: Images or anchors in input order.
            model_version: Decision model identifier.
            question_type: Kind of answer to produce.
            question: One instruction or an ordered list.
            options: Choices or ordered levels.
            option_descriptions: Guidance per option.
            option_images: Example images per item.
            option_image_labels: One label per example, defaulting to option order.
            max_image_size: Optional maximum long edge in pixels.
            threshold: Inclusive probability threshold for predicates.
            context: Named scalar or batched values to include.
            api_key: Provider key or managed reference.
            max_concurrent_requests: Maximum simultaneous provider calls.

        Returns:
            One result per item, in input order.
        """
        if not isinstance(options, list):
            raise ValueError("Options must resolve to a list.")
        _validate_inputs(
            question,
            options=options,
            question_type=question_type,
            model=model_version,
            descriptions=option_descriptions,
            image_labels=option_image_labels,
            image_count=len(option_images),
            max_image_size=max_image_size,
        )
        if not 0 <= threshold <= 1:
            raise ValueError("Provide a question and a threshold between 0 and 1.")
        api_key = api_key.strip() if api_key else ""
        if not api_key:
            raise ValueError("Provide a provider key or a managed key reference.")
        # HTTP clients quote a header value they cannot send, key included, in the error.
        if not (api_key.isascii() and api_key.isprintable()):
            raise ValueError(
                "The provider key contains characters that are not allowed. "
                "Check it for line breaks or other stray characters."
            )
        if api_key.startswith("rf_key:") and not api_key.startswith(
            ("rf_key:account", "rf_key:user:")
        ):
            raise ValueError("Invalid managed key reference.")

        if model_version == JEV and api_key != "rf_key:account":
            raise ValueError("Jev requires Roboflow credits through OpenRouter.")
        request = _Request(
            model=model_version,
            question_type=question_type,
            questions=(
                {"result": question}
                if isinstance(question, str)
                else {f"q{i}": q for i, q in enumerate(question)}
            ),
            descriptions=option_descriptions,
            max_image_size=max_image_size,
            options=options,
            threshold=threshold,
            api_key=api_key,
            roboflow_api_key=self._api_key,
            platform_client=self._platform_client,
        )
        tasks = []
        for index, item in enumerate(media):
            values = (
                build_image_context(context, index=index, context_operations={})
                if context
                else None
            )
            prompt = json.dumps(values, allow_nan=False) if values else None
            examples = [
                (label, images[index])
                for label, images in zip(option_image_labels or options, option_images)
            ]
            tasks.append(
                partial(
                    _decide, item, request=request, context=prompt, examples=examples
                )
            )

        results = run_in_parallel(
            tasks=tasks,
            max_workers=max_concurrent_requests
            or WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS,
        )

        return results
