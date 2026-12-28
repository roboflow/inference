"""One typed decision per image, list of images or recorded clip."""

import json
from functools import partial
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator
from roboflow_workflows.core_steps.common.token_usage import TOKEN_OUTPUT_DEFINITIONS
from roboflow_workflows.core_steps.common.utils import run_in_parallel
from roboflow_workflows.core_steps.flow_control.openai_decisions_switch.v1 import (
    build_image_context,
)
from roboflow_workflows.core_steps.fusion.image_stack.v1 import MAX_STACK_SIZE
from roboflow_workflows.core_steps.models.foundation.decision_model._providers import (
    ANSWER_OUTPUTS,
    MODELS,
    SINGLE_QUESTION,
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
Ask one question or a list of questions about an image or a recorded video clip.
Change the model without changing the selectors in later steps. Each item in a batch
gets its own request.

* **Predicate** returns the probability of yes and a boolean `decision` that is
  true at or above `threshold`. Connect it to Continue If or Expression.
* **Choice** returns the selected `choice`, its `probability` and the
  `probabilities` of all options. Route the choice with Switch Case.
* **Score** returns a fractional `score` on a scale from zero to the index of
  the last option, plus the probability of each level in `probabilities`.

Questions in a list go out together in one request and share the type, options and
threshold. `answers` holds one entry per question, in the same order. An entry has
the outputs above and its own `error_status`, so one missing answer does not affect
the others. The single outputs stay empty for a list.

Connect a list of images, such as consecutive video frames, to ask about them
together. The list is one item. Its images go out in one request, in list order,
labeled "Frame 1:", "Frame 2:" and so on. Image Stack and Buffer put the newest
frame first.

Both models take images. For video, select Gemini Decision 2 and connect the
`anchor` of a Video Clip Recorder. The block sends the recorded pre-roll just
before the trigger. Keep the recorder running on every frame and put a Rate
Limiter before this block to control how often it calls the model.

A refusal, invalid answer, empty list or unavailable clip sets `error_status` to
true and leaves the answer empty. A failed provider request fails the step.
"""


def _validate_question(question: str | list[str]) -> None:
    questions = question if isinstance(question, list) else [question]
    if not questions or any(not text.strip() for text in questions):
        raise ValueError("Provide a non-empty question.")


def _validate_options(options: list[str], *, question_type: QuestionType) -> None:
    if question_type == "predicate":
        return
    if (
        not isinstance(options, list)
        or not 2 <= len(options) <= 255
        or len(set(options)) != len(options)
    ):
        raise ValueError("Provide 2 to 255 distinct options for choice or score.")
    if any(not value or value.strip() != value for value in options):
        raise ValueError("Options must be non-empty with no surrounding whitespace.")
    if question_type == "choice" and any(
        len(value) > 128 or not value.isprintable() for value in options
    ):
        raise ValueError("Use up to 128 printable characters per choice.")


def _validate_media(media: Media) -> None:
    if not isinstance(media, list):
        return

    if len(media) > MAX_STACK_SIZE:
        raise ValueError(f"Provide up to {MAX_STACK_SIZE} images in a list.")
    if any(not isinstance(image, (WorkflowImageData, bytes)) for image in media):
        raise ValueError("Provide a list that contains only images.")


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
    media: Selector(kind=[IMAGE_KIND, LIST_OF_VALUES_KIND, VIDEO_CLIP_ANCHOR_KIND]) = (
        Field(
            description="Image, list of images to send in one request, or Video Clip Recorder anchor. Video requires Gemini Decision 2.",
            examples=[
                "$inputs.image",
                "$steps.stack.frames",
                "$steps.recorder.anchor",
            ],
        )
    )
    model_version: Literal[tuple(MODELS)] = Field(
        default="gpt-6-luna",
        description="Decision model to run. Use the corresponding provider's API key.",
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
            description="One question, or a list of questions to ask in one request. Shared by all items in the batch.",
            examples=[
                "Is the package damaged?",
                ["Is the lid open?", "Is the label missing?"],
                "$inputs.question",
            ],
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
        description="Optional named values sent as JSON alongside each image, list of images or clip.",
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
    def _validate(self) -> "BlockManifest":
        _validate_question(self.question)
        if isinstance(self.options, list):
            _validate_options(self.options, question_type=self.question_type)
        return self

    @classmethod
    def get_air_gapped_availability(cls) -> AirGappedAvailability:
        return AirGappedAvailability(available=False, reason="requires_internet")

    @classmethod
    def get_parameters_accepting_batches(cls) -> list[str]:
        return ["media"]

    @classmethod
    def get_parameters_accepting_batches_and_scalars(cls) -> list[str]:
        return ["context"]

    @classmethod
    def describe_outputs(cls) -> list[OutputDefinition]:
        return [
            OutputDefinition(name="decision", kind=[BOOLEAN_KIND]),
            OutputDefinition(name="probability", kind=[FLOAT_ZERO_TO_ONE_KIND]),
            OutputDefinition(name="choice", kind=[STRING_KIND]),
            OutputDefinition(name="score", kind=[FLOAT_KIND]),
            OutputDefinition(name="probabilities", kind=[DICTIONARY_KIND]),
            OutputDefinition(name="answers", kind=[LIST_OF_VALUES_KIND]),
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
    ) -> BlockResult:
        """Evaluate the same questions independently for each item.

        Args:
            media: Images, lists of images or anchors in input order.
            model_version: Decision model identifier.
            question_type: Kind of answer to produce.
            question: One question, or several to ask in one request.
            options: Choices or ordered levels.
            threshold: Inclusive probability threshold for predicates.
            context: Named scalar or batched values to include.
            api_key: Provider key or managed reference.
            max_concurrent_requests: Maximum simultaneous provider calls.

        Returns:
            One result per item, in input order.
        """
        for item in media:
            _validate_media(item)
        _validate_question(question)
        _validate_options(options, question_type=question_type)
        if not 0 <= threshold <= 1:
            raise ValueError("Provide a threshold between 0 and 1.")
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

        request = _Request(
            model=model_version,
            question_type=question_type,
            questions=(
                {SINGLE_QUESTION: question}
                if isinstance(question, str)
                else {f"question_{i}": text for i, text in enumerate(question, 1)}
            ),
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
            tasks.append(partial(_decide, item, request=request, context=prompt))

        results = run_in_parallel(
            tasks=tasks,
            max_workers=max_concurrent_requests
            or WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS,
        )

        return results
