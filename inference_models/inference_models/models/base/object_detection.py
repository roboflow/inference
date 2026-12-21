from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, Iterator, List, Optional, Tuple, Union

import numpy as np
import supervision as sv
import torch

from inference_models.models.base.types import (
    PreprocessedInputs,
    PreprocessingMetadata,
    RawPrediction,
)


@dataclass
class Detections:
    xyxy: torch.Tensor  # (n_boxes, 4)
    class_id: torch.Tensor  # (n_boxes, )
    confidence: torch.Tensor  # (n_boxes, )
    image_metadata: Optional[dict] = None
    bboxes_metadata: Optional[List[dict]] = (
        None  # if given, list of size equal to # of bboxes
    )

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def __iter__(self) -> Iterator[Tuple]:
        """Iterates detections yielding 7-tuples:
        (xyxy, mask, class_id, confidence, tracker_id, data, metadata)

        - xyxy: torch.Tensor of shape (4,) - single bbox [x1, y1, x2, y2]
        - mask: always None for object detection
        - class_id: scalar tensor (0-dim)
        - confidence: scalar tensor (0-dim)
        - tracker_id: value of `bboxes_metadata[i]["tracker_id"]` or None
        - data: per-detection dict (`bboxes_metadata[i]`, `{}` if not set)
        - metadata: per-image dict (`image_metadata`, `{}` if not set)
        """
        bboxes_metadata = self.bboxes_metadata
        if bboxes_metadata is None:
            bboxes_metadata = [{} for _ in range(len(self))]
        image_metadata = self.image_metadata or {}
        for index in range(len(self)):
            data = bboxes_metadata[index]
            yield (
                self.xyxy[index],
                None,
                self.class_id[index],
                self.confidence[index],
                data.get("tracker_id"),
                data,
                image_metadata,
            )

    def to_supervision(self) -> sv.Detections:
        """Convert detections to Supervision Detections format.

        Converts the PyTorch tensor-based detections to Supervision's NumPy-based
        format for visualization and analysis. This enables use of Supervision's
        rich ecosystem of annotators, trackers, and utilities.

        Returns:
            sv.Detections: Supervision Detections object with:

                - xyxy: Bounding boxes as NumPy array (N, 4) in [x1, y1, x2, y2] format

                - class_id: Class IDs as NumPy array (N,)

                - confidence: Confidence scores as NumPy array (N,)

        Examples:
            Convert and visualize detections:

            >>> import cv2
            >>> import supervision as sv
            >>> from inference_models import AutoModel
            >>>
            >>> model = AutoModel.from_pretrained("yolov8n-640")
            >>> image = cv2.imread("image.jpg")
            >>> predictions = model(image)
            >>>
            >>> # Convert to Supervision format
            >>> detections = predictions[0].to_supervision()
            >>>
            >>> # Use Supervision annotators
            >>> annotator = sv.BoxAnnotator()
            >>> annotated = annotator.annotate(image.copy(), detections)

            Filter by confidence:

            >>> detections = predictions[0].to_supervision()
            >>> high_conf = detections[detections.confidence > 0.7]

        See Also:
            - Supervision documentation: https://supervision.roboflow.com
        """
        return sv.Detections(
            xyxy=self.xyxy.cpu().numpy(),
            class_id=self.class_id.cpu().numpy(),
            confidence=self.confidence.cpu().numpy(),
        )


class ObjectDetectionModel(
    ABC, Generic[PreprocessedInputs, PreprocessingMetadata, RawPrediction]
):

    @classmethod
    @abstractmethod
    def from_pretrained(
        cls, model_name_or_path: str, **kwargs
    ) -> "ObjectDetectionModel":
        pass

    @property
    @abstractmethod
    def class_names(self) -> List[str]:
        pass

    def infer(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[Detections]:
        pre_processed_images, pre_processing_meta = self.pre_process(images, **kwargs)
        model_results = self.forward(pre_processed_images, **kwargs)
        return self.post_process(model_results, pre_processing_meta, **kwargs)

    @abstractmethod
    def pre_process(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> Tuple[PreprocessedInputs, PreprocessingMetadata]:
        pass

    @abstractmethod
    def forward(
        self, pre_processed_images: PreprocessedInputs, **kwargs
    ) -> RawPrediction:
        pass

    @abstractmethod
    def post_process(
        self,
        model_results: RawPrediction,
        pre_processing_meta: PreprocessingMetadata,
        **kwargs,
    ) -> List[Detections]:
        pass

    def __call__(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[Detections]:
        return self.infer(images, **kwargs)


class OpenVocabularyObjectDetectionModel(
    ABC, Generic[PreprocessedInputs, PreprocessingMetadata, RawPrediction]
):

    @classmethod
    @abstractmethod
    def from_pretrained(
        cls, model_name_or_path: str, **kwargs
    ) -> "OpenVocabularyObjectDetectionModel":
        pass

    def infer(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        classes: Union[str, List[str]],
        **kwargs,
    ) -> List[Detections]:
        pre_processed_images, pre_processing_meta = self.pre_process(images, **kwargs)
        model_results = self.forward(pre_processed_images, classes, **kwargs)
        return self.post_process(model_results, pre_processing_meta, **kwargs)

    @abstractmethod
    def pre_process(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> Tuple[PreprocessedInputs, PreprocessingMetadata]:
        pass

    @abstractmethod
    def forward(
        self,
        pre_processed_images: PreprocessedInputs,
        classes: List[str],
        **kwargs,
    ) -> RawPrediction:
        pass

    @abstractmethod
    def post_process(
        self,
        model_results: RawPrediction,
        pre_processing_meta: PreprocessingMetadata,
        **kwargs,
    ) -> List[Detections]:
        pass

    def __call__(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        classes: List[str],
        **kwargs,
    ) -> List[Detections]:
        return self.infer(images=images, classes=classes, **kwargs)


@dataclass
class OrientedDetections:
    """Rotated boxes for a single image.

    `obb` is the only geometry stored. `xyxyxyxy` (ordered corners) and `xyxy`
    (axis-aligned bounds) are derived from it.

    A rotated rectangle does not say which end is the front. Models that predict
    a front set `heading`; other models leave it `None`. Model-specific facts
    about the whole image (for example a per-class "has a front" table) go into
    `image_metadata`.
    """

    obb: (
        torch.Tensor
    )  # (n_boxes, 5) - [cx, cy, width, height, theta], pixels, clockwise radians
    class_id: torch.Tensor  # (n_boxes, )
    confidence: torch.Tensor  # (n_boxes, )
    heading: Optional[torch.Tensor] = (
        None  # (n_boxes, ) bool - True when the box's +x axis points to the object's front
    )
    image_metadata: Optional[dict] = None
    bboxes_metadata: Optional[List[dict]] = (
        None  # if given, list of size equal to # of bboxes
    )

    def __len__(self) -> int:
        return int(self.obb.shape[0])

    @property
    def xyxyxyxy(self) -> torch.Tensor:
        """Box corners, shape (n_boxes, 4, 2).

        Order in the box's own frame: (-x, -y), (+x, -y), (+x, +y), (-x, +y).
        """
        signs = self.obb.new_tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        local = signs[None] * self.obb[:, None, 2:4] / 2
        cos, sin = self.obb[:, 4].cos(), self.obb[:, 4].sin()
        x = local[:, :, 0] * cos[:, None] - local[:, :, 1] * sin[:, None]
        y = local[:, :, 0] * sin[:, None] + local[:, :, 1] * cos[:, None]
        return torch.stack((x, y), dim=-1) + self.obb[:, None, :2]

    @property
    def xyxy(self) -> torch.Tensor:
        """Axis-aligned bounds of the rotated boxes, shape (n_boxes, 4)."""
        corners = self.xyxyxyxy
        return torch.cat((corners.amin(dim=1), corners.amax(dim=1)), dim=-1)

    def to_supervision(self) -> sv.Detections:
        """Convert to Supervision detections.

        Returns:
            sv.Detections with axis-aligned `xyxy`, and in `data`: the ordered
            corners under `xyxyxyxy` (n_boxes, 4, 2), the rotated boxes under
            `obb` (n_boxes, 5) and, when the model predicts a front, the
            `heading` flags (n_boxes,). `metadata` is `image_metadata`.
        """
        data = {
            "xyxyxyxy": self.xyxyxyxy.detach().cpu().numpy(),
            "obb": self.obb.detach().cpu().numpy(),
        }
        if self.heading is not None:
            data["heading"] = self.heading.detach().cpu().numpy()
        return sv.Detections(
            xyxy=self.xyxy.detach().cpu().numpy(),
            class_id=self.class_id.detach().cpu().numpy(),
            confidence=self.confidence.detach().cpu().numpy(),
            data=data,
            metadata=self.image_metadata or {},
        )


class ObjectDetectionModelWithOrientedBoxes(
    ABC, Generic[PreprocessedInputs, PreprocessingMetadata, RawPrediction]
):
    """Template for models that predict rotated boxes.

    Deliberately not an `ObjectDetectionModel`: code that dispatches on that
    class expects axis-aligned `Detections` and would drop the angle.
    """

    @classmethod
    @abstractmethod
    def from_pretrained(
        cls, model_name_or_path: str, **kwargs
    ) -> "ObjectDetectionModelWithOrientedBoxes":
        pass

    @property
    @abstractmethod
    def class_names(self) -> List[str]:
        pass

    def infer(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[OrientedDetections]:
        pre_processed_images, pre_processing_meta = self.pre_process(images, **kwargs)
        model_results = self.forward(pre_processed_images, **kwargs)
        return self.post_process(model_results, pre_processing_meta, **kwargs)

    @abstractmethod
    def pre_process(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> Tuple[PreprocessedInputs, PreprocessingMetadata]:
        pass

    @abstractmethod
    def forward(
        self, pre_processed_images: PreprocessedInputs, **kwargs
    ) -> RawPrediction:
        pass

    @abstractmethod
    def post_process(
        self,
        model_results: RawPrediction,
        pre_processing_meta: PreprocessingMetadata,
        **kwargs,
    ) -> List[OrientedDetections]:
        pass

    def __call__(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[OrientedDetections]:
        return self.infer(images, **kwargs)
