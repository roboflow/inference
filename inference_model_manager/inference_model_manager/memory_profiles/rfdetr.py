"""Structural facts shared by offline captures and authorized cold loads."""

from typing import Literal

from pydantic import Field

from .contracts import Contract, Identifier, Positive


class SegmentationShape(Contract):
    """Execution shape of a standard RF-DETR Torch segmentation package.

    Class slots count unremapped labels, including any background slot. This
    describes the registered metadata, not a claim about checkpoint tensors.
    """

    model_type: Identifier = Field(description="Variant recorded in model_type.json.")
    queries: Positive | Literal["default"] = Field(
        description="Trained query count or variant default."
    )
    class_slots: Positive = Field(description="Class entries before postprocessing.")
    width: Positive = Field(description="Training width.")
    height: Positive = Field(description="Training height.")
    dynamic: bool = Field(description="Supports changing the network dimensions.")
    resize: Identifier = Field(description="Registered preprocessing resize mode.")
    channels: Positive = Field(description="Network input channel count.")

    @classmethod
    def from_metadata(
        cls, *, network: dict, model_type: dict, class_slots: int
    ) -> "SegmentationShape":
        """Extract only non-identifying shape facts without opening weights.

        Args:
            network: Package network_input configuration.
            model_type: Registered model_type.json fields.
            class_slots: Number of entries in the registered class list.

        Returns:
            Validated package metadata.
        """
        size = network["training_input_size"]
        queries = model_type.get("num_queries")
        return cls(
            model_type=model_type["model_type"],
            queries="default" if queries is None else queries,
            class_slots=class_slots,
            width=size["width"],
            height=size["height"],
            dynamic=network["dynamic_spatial_size_supported"],
            resize=network["resize_mode"],
            channels=network["input_channels"],
        )

    def structural_key(self, *, variant: str, static_batch: int | None) -> dict:
        """Describe a validated Torch FP32 dedicated worker independently of its owner.

        Args:
            variant: Model registry variant.
            static_batch: Fixed package batch or None for dynamic batching.

        Returns:
            Flat wire key shared by serving and publication.
        """
        if variant != self.model_type or not variant.startswith("rfdetr-seg-"):
            raise ValueError("RF-DETR variant differs from registered model type")

        return {
            "architecture": "rfdetr",
            "modelVariant": variant,
            "taskType": "instance-segmentation",
            "backendType": "torch",
            "quantization": "fp32",
            "batchPolicy": (
                "dynamic" if static_batch is None else f"static:{static_batch}"
            ),
            "entrypointMethod": "infer",
            "memoryBehaviorKey": "standard",
            "processLayout": "one-new-model-process",
            "executionConstraintsId": "torch-fp32",
            "familyConstraintsId": "rfdetr-segmentation",
            "trainingWidth": self.width,
            "trainingHeight": self.height,
            "dynamicSpatial": self.dynamic,
            "resizeMode": self.resize,
            "inputChannels": self.channels,
            "numQueries": self.queries,
            "classSlots": self.class_slots,
        }
