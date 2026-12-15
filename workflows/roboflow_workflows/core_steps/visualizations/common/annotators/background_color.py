import cv2
import numpy as np
from supervision import Color, Detections
from supervision.annotators.base import BaseAnnotator


class BackgroundColorAnnotator(BaseAnnotator):
    """
    A class for drawing background colors outside of detected box or mask regions.
    !!! warning
        This annotator uses `sv.Detections.mask`.
    """

    def __init__(
        self,
        color: Color = Color.BLACK,
        opacity: float = 0.5,
        force_box: bool = False,
    ):
        """
        Args:
            color (Color): The color to use for annotating detections.
            opacity (float): Opacity of the overlay mask. Must be between `0` and `1`.
        """
        self.color: Color = color
        self.opacity = opacity
        self.force_box = force_box

    def annotate(self, scene: np.ndarray, detections: Detections) -> np.ndarray:
        """Tint the background and restore the original foreground pixels.

        Args:
            scene: BGR image to annotate.
            detections: Foreground masks or boxes to preserve.

        Returns:
            A new image with the background color blended into the scene.
        """
        colored_mask = np.empty(scene.shape, dtype=np.uint8)
        cv2.rectangle(
            colored_mask,
            (0, 0),
            (scene.shape[1] - 1, scene.shape[0] - 1),
            self.color.as_bgr(),
            cv2.FILLED,
        )

        cv2.addWeighted(
            scene, 1 - self.opacity, colored_mask, self.opacity, 0, dst=colored_mask
        )

        if detections.mask is None or self.force_box:
            for detection_idx in range(len(detections)):
                x1, y1, x2, y2 = detections.xyxy[detection_idx].astype(int)
                colored_mask[y1:y2, x1:x2] = scene[y1:y2, x1:x2]
        elif (
            isinstance(detections.mask, np.ndarray)
            and detections.mask.dtype == bool
            and detections.mask.shape[1:] == scene.shape[:2]
        ):
            # All masks restore the same source pixels, including at overlaps.
            covered = detections.mask.any(axis=0)
            cv2.copyTo(scene, covered.view(np.uint8), colored_mask)
        else:
            for mask in detections.mask:
                colored_mask[mask] = scene[mask]

        return colored_mask
