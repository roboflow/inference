"""Native oriented boxes from batched inference_models detectors."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Union

from pydantic import Field, StrictFloat, StrictInt
from roboflow_workflows.v2.blocks import workload as work
from roboflow_workflows.v2.blocks.models.cache import ModelCache
from roboflow_workflows.v2.blocks.models.common import (
    ModelInput,
    checked_class_filter,
    checked_confidence,
    checked_count,
    class_filter_ids,
    identified_result,
    keep_classes,
    kept_class_ids,
    model_request,
    models_cache,
    prediction_metadata,
    rgb_tensors,
)
from roboflow_workflows.v2.blocks.models.roboflow_platform._parameters import (
    ClassFilteredModelParams,
    model_dependencies,
)
from roboflow_workflows.v2.blocks.models.roboflow_platform._phases import (
    raw_output as forward_batch,
)
from roboflow_workflows.v2.data.batch import Batch
from roboflow_workflows.v2.data.image_kinds import IMAGE_KIND
from roboflow_workflows.v2.data.kinds import FLOAT_KIND, INTEGER_KIND, STRING_KIND
from roboflow_workflows.v2.data.oriented import (
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.v2.engine.declaration import (
    Block,
    BlockParams,
    DependentResource,
    Output,
    Ref,
)
from roboflow_workflows.v2.engine.phases import phase

if TYPE_CHECKING:
    from inference_models.models.base.object_detection import (
        ObjectDetectionModelWithOrientedBoxes,
    )

PREDICTION_TYPE = "oriented-object-detection"


class OrientedObjectDetectionBlock(Block):
    """Detect rotated boxes and optional heading in each image's coordinates."""

    type = "roboflow_core/roboflow_oriented_object_detection_model@v1"
    workload = work.MODEL_INFERENCE
    outputs = {
        "predictions": Output(
            ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
            source="image",
            description="Native OrientedDetections in this image's pixel coordinates.",
        ),
        "model_id": Output(
            STRING_KIND, source="image", description="Model id that served this image."
        ),
        "inference_id": Output(
            STRING_KIND,
            source="image",
            description=(
                "Fresh id of this image's result; for results with rows, also the "
                "namespace of their row identity."
            ),
        ),
    }

    class Params(ClassFilteredModelParams):
        image: Ref(IMAGE_KIND, batch="always") = Field(  # noqa: F821
            description="RGB images to detect objects in; delivered as one batch."
        )
        confidence: StrictFloat | Ref(FLOAT_KIND) = Field(
            default=0.5, ge=0, le=1, description="Minimum detection confidence."
        )
        max_detections: StrictInt | Ref(INTEGER_KIND) = Field(
            default=300,
            ge=1,
            description="Maximum detections per image before class filtering.",
        )

    def __init__(self, *, models: Union[Mapping[Any, Any], ModelCache]):
        self._models = models_cache(models, block=self.type)

    @classmethod
    def discover_dependent_resources(
        cls, params: BlockParams
    ) -> List[DependentResource]:
        """Report the model this step needs from the ``models`` resource."""
        resources = model_dependencies(params, task_type=PREDICTION_TYPE)

        return resources

    @phase
    def network_input(
        self,
        image: Batch,
        model_id: str,
        model_package_id: Optional[str],
        confidence: float,
        max_detections: int,
        class_filter: Optional[List[str]],
    ) -> Optional[ModelInput]:
        """Check options, resolve the call's model and preprocess all images.

        Every argument check runs before the model loads; an empty batch
        returns ``None`` and loads nothing.
        """
        tensors = rgb_tensors(image, block=self.type)
        confidence = checked_confidence(confidence, modes=(), block=self.type)
        if type(max_detections) is not int or max_detections < 1:
            raise ValueError(f"{self.type}: max_detections must be a positive integer")
        names = checked_class_filter(class_filter, block=self.type)
        request = model_request(model_id, model_package_id, block=self.type)
        if not tensors:
            return None

        model: ObjectDetectionModelWithOrientedBoxes = self._models.get(request)
        class_ids = class_filter_ids(
            names, model.class_names, block=self.type, request=request
        )

        batch, metadata = model.pre_process(tensors, input_color_format="rgb")
        model_input = ModelInput(
            request=request,
            model=model,
            batch=batch,
            metadata=metadata,
            options={"confidence": confidence, "max_detections": max_detections},
            class_ids=class_ids,
        )

        return model_input

    raw_output = forward_batch

    @phase
    def result(
        self, raw_output: Any, network_input: Optional[ModelInput], image: Batch
    ) -> List[Dict[str, Any]]:
        """Decode boxes (``post_process``); one result per image, in batch order."""
        if network_input is None:
            return []

        model = network_input.model
        batch = model.post_process(
            raw_output, network_input.metadata, **network_input.options
        )
        checked_count(
            batch,
            image_count=len(image),
            request=network_input.request,
            block=self.type,
        )

        from inference_models.models.base.object_detection import OrientedDetections

        if not all(isinstance(item, OrientedDetections) for item in batch):
            raise TypeError(f"{self.type}: expected OrientedDetections from the model")
        kept_ids = kept_class_ids(network_input.class_ids, like=batch[0].class_id)
        results = []
        for predictions, member in zip(batch, image):
            predictions = keep_classes(
                predictions, class_id=predictions.class_id, kept_ids=kept_ids
            )
            predictions = replace(
                predictions,
                image_metadata=prediction_metadata(
                    predictions.image_metadata,
                    member,
                    class_names=model.class_names,
                    prediction_type=PREDICTION_TYPE,
                ),
            )
            results.append(
                identified_result(predictions, model_id=network_input.request.model_id)
            )

        return results

    def run(
        self,
        *,
        image: Batch,
        model_id: str,
        confidence: float = 0.5,
        model_package_id: Optional[str] = None,
        class_filter: Optional[List[str]] = None,
        max_detections: int = 300,
    ) -> List[Dict[str, Any]]:
        """Run the same three phases for one RGB batch in input order."""
        network_input = self.network_input(
            image=image,
            model_id=model_id,
            model_package_id=model_package_id,
            confidence=confidence,
            max_detections=max_detections,
            class_filter=class_filter,
        )
        raw_output = self.raw_output(network_input)
        results = self.result(raw_output, network_input, image)

        return results
