"""Check the host port catalogue against the shipped block constructors."""

from inspect import signature
from typing import get_type_hints

from roboflow_workflows.v2.blocks.roboflow_platform.asset_library_attributes.v1 import (
    AssetLibraryAttributesBlock,
)
from roboflow_workflows.v2.blocks.roboflow_platform.model_monitoring_inference_aggregator.v1 import (
    ModelMonitoringInferenceAggregatorBlock,
)
from roboflow_workflows.v2.blocks.roboflow_platform.ports import platform_ports
from roboflow_workflows.v2.blocks.roboflow_platform.roboflow_custom_metadata.v1 import (
    RoboflowCustomMetadataBlock,
)
from roboflow_workflows.v2.blocks.roboflow_platform.roboflow_dataset_upload.v2 import (
    DatasetUploadBlock,
)
from roboflow_workflows.v2.blocks.roboflow_platform.roboflow_vision_events.v1 import (
    RoboflowVisionEventsBlock,
)
from roboflow_workflows.v2.blocks.roboflow_platform.vision_event_bundle.v1 import (
    VisionEventBundleBlock,
)
from roboflow_workflows.v2.blocks.roboflow_platform.visual_search.v1 import (
    VisualSearchBlock,
)
from roboflow_workflows.v2.blocks.roboflow_platform.visual_search_classifier.v1 import (
    VisualSearchClassifier,
)


def test_platform_ports_cover_constructor_resources() -> None:
    ports = platform_ports()
    seen = set()
    for block in (
        AssetLibraryAttributesBlock,
        ModelMonitoringInferenceAggregatorBlock,
        RoboflowCustomMetadataBlock,
        DatasetUploadBlock,
        RoboflowVisionEventsBlock,
        VisionEventBundleBlock,
        VisualSearchBlock,
        VisualSearchClassifier,
    ):
        (name,) = [key for key in signature(block).parameters if key.endswith("_port")]
        assert get_type_hints(block.__init__)[name] is ports[name]
        seen.add(name)

    assert seen == set(ports)
    ports.clear()
    assert set(platform_ports()) == seen
