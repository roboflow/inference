"""FastPlateOCR license plate reader block (`roboflow_core/fast_plate_ocr@v1`).

One file serves both image representations. Each batch goes to the model in the
representation it already has: CHW RGB tensors when every crop carries one
(tensor mode), HWC BGR NumPy arrays otherwise. The colour order travels with the
images, so neither mode converts pixels for the model. The outputs are strings,
floats and lists, so the NumPy and tensor modes share one output contract.
"""

from typing import Any, Dict, List, Literal, Optional, Type

import numpy as np
from pydantic import ConfigDict, Field
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_ZERO_TO_ONE_KIND,
    IMAGE_KIND,
    LIST_OF_VALUES_KIND,
    PARENT_ID_KIND,
    PREDICTION_TYPE_KIND,
    STRING_KIND,
    ImageInputField,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    Severity,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    ModelExecutionLocation,
    WorkflowBlock,
    WorkflowBlockManifest,
    actual_restrictions_of,
    roboflow_platform_model,
)
from roboflow_workflows.prototypes.models_provider import ModelsProvider

MODEL_IDS = {
    "xs": "fast-plate-ocr/xs-v2-global",
    "s": "fast-plate-ocr/s-v2-global",
}
PREDICTION_TYPE = "ocr"

REGION_OUTPUT = "region"
REGION_CONFIDENCE_OUTPUT = "region_confidence"
CHARACTER_CONFIDENCES_OUTPUT = "character_confidences"

REMOTE_EXECUTION_NOT_SUPPORTED_MESSAGE = (
    "FastPlateOCR only supports LOCAL workflow step execution. "
    "Set WORKFLOWS_STEP_EXECUTION_MODE=local to run the reader on the Workflow worker."
)
REMOTE_STEP_EXECUTION_NOT_SUPPORTED = RuntimeRestriction(
    code="remote_step_execution_not_supported",
    severity=Severity.HARD,
    note="FastPlateOCR runs on the Workflow worker and does not delegate individual steps over HTTP.",
    applies_to_step_execution_modes=[StepExecutionMode.REMOTE],
)

LONG_DESCRIPTION = """
Read the characters on cropped license plates with FastPlateOCR.

FastPlateOCR is a compact plate reader for Latin-alphabet plates. It expects one
plate per image, so place it after a plate detector and a Dynamic Crop block. It
reads every crop in a batch at once and keeps each read linked to its crop.

The block outputs the plate text by default. It can also output the predicted
country or territory (including an Unknown label), its confidence and the confidence of each
character slot. Character confidences cover every slot of the fixed-length plate,
including padding slots removed from the text.

The `xs` model is the smaller default (3.34 MB ONNX). The `s` model is 5.26 MB.
"""


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "FastPlateOCR",
            "version": "v1",
            "short_description": "Read license plate text from plate crops with FastPlateOCR.",
            "long_description": LONG_DESCRIPTION,
            "license": "MIT",
            "block_type": "model",
            "search_keywords": [
                "ocr",
                "text",
                "license plate",
                "number plate",
                "anpr",
                "alpr",
                "fast-plate-ocr",
            ],
            "ui_manifest": {
                "section": "model",
                "icon": "far fa-text",
                "blockPriority": 11,
                "inDevelopment": False,
                "inference": True,
            },
        },
        protected_namespaces=(),
    )
    type: Literal["roboflow_core/fast_plate_ocr@v1"]
    name: str = Field(description="Unique name of step in workflows")
    images: Selector(kind=[IMAGE_KIND]) = ImageInputField
    model_size: Literal["xs", "s"] = Field(
        default="xs",
        title="Model Size",
        description="Choose the XS (3.34 MB) or S (5.26 MB) global v2 model.",
        examples=["xs", "s"],
    )
    include_region: bool = Field(
        default=False,
        title="Include Predicted Country or Territory",
        description="Add a `region` output with the predicted country or territory. "
        "The model can also return Unknown.",
    )
    include_region_confidence: bool = Field(
        default=False,
        title="Include Region Confidence",
        description="Add a `region_confidence` output with the probability of "
        "the predicted region. Independent of `include_region`.",
    )
    include_character_confidences: bool = Field(
        default=False,
        title="Include Character Confidences",
        description="Add a `character_confidences` output with the confidence "
        "of each character slot, including padding slots.",
    )
    remove_pad_char: bool = Field(
        default=True,
        title="Remove Padding Characters",
        description="Strip trailing padding characters from the plate text.",
    )

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["images"]

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            *_base_outputs(),
            *_optional_outputs(
                include_region=True,
                include_region_confidence=True,
                include_character_confidences=True,
            ),
        ]

    def get_actual_outputs(self) -> List[OutputDefinition]:
        outputs = [
            *_base_outputs(),
            *_optional_outputs(
                include_region=self.include_region,
                include_region_confidence=self.include_region_confidence,
                include_character_confidences=self.include_character_confidences,
            ),
        ]

        return outputs

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    @classmethod
    def get_restrictions(cls) -> List[RuntimeRestriction]:
        """Return the block's coarse execution restrictions.

        Returns:
            Restrictions that apply on this host, each with a stable ``code``.
        """
        return [REMOTE_STEP_EXECUTION_NOT_SUPPORTED]

    @classmethod
    def get_supported_model_variants(cls) -> Optional[List[str]]:
        """Return the model ids that can satisfy this block.

        Returns:
            One model id per selectable model size.
        """
        return list(MODEL_IDS.values())

    def discover_dependent_resources(self) -> Optional[List[DependentResource]]:
        return [
            roboflow_platform_model(
                model_id=MODEL_IDS[self.model_size],
                execution_location=ModelExecutionLocation.LOCAL,
            )
        ]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.MODEL_INFERENCE]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        """Declare that REMOTE step execution is not supported.

        Args:
            ignore_environment_restrictions: If True, return the declaration
                with its conditions intact. If False, evaluate configuration
                predicates against this host.

        Returns:
            The step's restrictions.
        """
        restrictions = actual_restrictions_of(
            declared=[REMOTE_STEP_EXECUTION_NOT_SUPPORTED],
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )

        return restrictions


class FastPlateOCRBlockV1(WorkflowBlock):
    def __init__(
        self,
        model_manager: ModelsProvider,
        api_key: Optional[str],
        step_execution_mode: StepExecutionMode,
    ):
        self._model_manager = model_manager
        self._api_key = api_key
        self._step_execution_mode = step_execution_mode

    @classmethod
    def get_init_parameters(cls) -> List[str]:
        return ["model_manager", "api_key", "step_execution_mode"]

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        images: Batch[WorkflowImageData],
        model_size: str = "xs",
        include_region: bool = False,
        include_region_confidence: bool = False,
        include_character_confidences: bool = False,
        remove_pad_char: bool = True,
    ) -> BlockResult:
        if self._step_execution_mode is StepExecutionMode.REMOTE:
            raise NotImplementedError(REMOTE_EXECUTION_NOT_SUPPORTED_MESSAGE)
        if self._step_execution_mode is not StepExecutionMode.LOCAL:
            raise ValueError(
                f"Unknown step execution mode: {self._step_execution_mode}"
            )

        return self.run_locally(
            images=images,
            model_size=model_size,
            include_region=include_region,
            include_region_confidence=include_region_confidence,
            include_character_confidences=include_character_confidences,
            remove_pad_char=remove_pad_char,
        )

    def run_locally(
        self,
        images: Batch[WorkflowImageData],
        *,
        model_size: str,
        include_region: bool,
        include_region_confidence: bool,
        include_character_confidences: bool,
        remove_pad_char: bool,
    ) -> BlockResult:
        """Read every crop of the batch in one model call.

        Args:
            images: Plate crops, in batch order.
            model_size: Key of ``MODEL_IDS`` selecting the model.
            include_region: Whether to output the predicted region.
            include_region_confidence: Whether to output the region probability.
            include_character_confidences: Whether to output per-slot confidences.
            remove_pad_char: Whether to strip padding characters from the text.

        Returns:
            One output dict per crop, in batch order.

        Raises:
            RuntimeError: If the model does not return one read per crop.
        """
        if len(images) == 0:
            return []

        model_id = MODEL_IDS[model_size]
        self._model_manager.add_model(model_id=model_id, api_key=self._api_key)

        if all(image.is_tensor_materialised() for image in images):
            model_images = [image.tensor_image for image in images]
            input_color_format = "rgb"
        else:
            model_images = [image.numpy_image for image in images]
            input_color_format = "bgr"
        # The model reports `region_prob` only when it is asked for both the
        # region and confidences; `char_probs` then comes back too and is
        # dropped unless character confidences were requested.
        reads = self._model_manager.run_fast_plate_ocr(
            model_id=model_id,
            images=model_images,
            input_color_format=input_color_format,
            api_key=self._api_key,
            return_region=include_region or include_region_confidence,
            return_confidence=(
                include_character_confidences or include_region_confidence
            ),
            remove_pad_char=remove_pad_char,
        )
        if len(reads) != len(images):
            raise RuntimeError(
                f"FastPlateOCR returned {len(reads)} reads for {len(images)} images."
            )

        results = [
            _build_result(
                read,
                image=image,
                include_region=include_region,
                include_region_confidence=include_region_confidence,
                include_character_confidences=include_character_confidences,
            )
            for read, image in zip(reads, images)
        ]

        return results


def _base_outputs() -> List[OutputDefinition]:
    return [
        OutputDefinition(name="result", kind=[STRING_KIND]),
        OutputDefinition(name="parent_id", kind=[PARENT_ID_KIND]),
        OutputDefinition(name="root_parent_id", kind=[PARENT_ID_KIND]),
        OutputDefinition(name="prediction_type", kind=[PREDICTION_TYPE_KIND]),
    ]


def _optional_outputs(
    *,
    include_region: bool,
    include_region_confidence: bool,
    include_character_confidences: bool,
) -> List[OutputDefinition]:
    outputs = []
    if include_region:
        outputs.append(OutputDefinition(name=REGION_OUTPUT, kind=[STRING_KIND]))
    if include_region_confidence:
        outputs.append(
            OutputDefinition(
                name=REGION_CONFIDENCE_OUTPUT, kind=[FLOAT_ZERO_TO_ONE_KIND]
            )
        )
    if include_character_confidences:
        outputs.append(
            OutputDefinition(
                name=CHARACTER_CONFIDENCES_OUTPUT, kind=[LIST_OF_VALUES_KIND]
            )
        )

    return outputs


def _build_result(
    read: Dict[str, Any],
    *,
    image: WorkflowImageData,
    include_region: bool,
    include_region_confidence: bool,
    include_character_confidences: bool,
) -> Dict[str, Any]:
    """Normalise one structured read into the block's output dict.

    Only enabled extras get a key, matching ``get_actual_outputs()``. A model
    without a region head reports ``None`` for an enabled region output.
    """
    result = {
        "result": str(read.get("result") or ""),
        "parent_id": image.parent_metadata.parent_id,
        "root_parent_id": image.workflow_root_ancestor_metadata.parent_id,
        "prediction_type": PREDICTION_TYPE,
    }
    if include_region:
        region = read.get("region")
        result[REGION_OUTPUT] = None if region is None else str(region)
    if include_region_confidence:
        region_prob = read.get("region_prob")
        result[REGION_CONFIDENCE_OUTPUT] = (
            None if region_prob is None else float(region_prob)
        )
    if include_character_confidences:
        result[CHARACTER_CONFIDENCES_OUTPUT] = _to_float_list(read.get("char_probs"))

    return result


def _to_float_list(values: Any) -> Optional[List[float]]:
    """Flatten a NumPy array, tensor or sequence of probabilities to floats."""
    if values is None:
        return None
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    floats = [float(value) for value in np.asarray(values, dtype=float).reshape(-1)]

    return floats
