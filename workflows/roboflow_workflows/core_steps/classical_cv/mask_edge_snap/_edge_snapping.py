"""Edge snapping shared by both Mask Edge Snap v2 implementations."""

from typing import List, Sequence, Tuple

import cv2
import numpy as np
from roboflow_workflows.core_steps.classical_cv.mask_edge_snap.v1 import (
    _zhang_suen_one_iteration,
)

_TANGENT_WINDOW = 5


def _snap_masks_to_edges(
    image: np.ndarray,
    *,
    masks: Sequence[np.ndarray],
    pixel_tolerance: int,
    sigma: float,
    min_contour_area: float,
    dilation_iterations: int,
    boundary_band_width: int,
    adaptive_window_size: int,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Return the snapped masks and the mask of edge pixels they could snap to."""
    height, width = image.shape[:2]
    resized_masks = []
    for mask in masks:
        mask = mask.astype(np.uint8)
        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        resized_masks.append(mask)

    magnitude, edges = _detect_edges(
        image,
        sigma=sigma,
        dilation_iterations=dilation_iterations,
        adaptive_window_size=adaptive_window_size,
    )
    if resized_masks:
        edges *= _get_boundary_band(resized_masks, band_width=boundary_band_width)
    edges = _remove_small_edges(edges, min_contour_area=min_contour_area)

    snapped_masks = [
        _snap_mask(
            mask, magnitude=magnitude, edges=edges, tolerance=int(pixel_tolerance)
        )
        for mask in resized_masks
    ]

    return snapped_masks, edges


def _detect_edges(
    image: np.ndarray,
    *,
    sigma: float,
    dilation_iterations: int,
    adaptive_window_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        gray = image[:, :, 0]

    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gradient_x, gradient_y)

    window = max(3, int(adaptive_window_size)) | 1
    mean = cv2.boxFilter(magnitude, cv2.CV_32F, (window, window))
    squared_mean = cv2.boxFilter(magnitude * magnitude, cv2.CV_32F, (window, window))
    std = np.sqrt(np.maximum(squared_mean - mean * mean, 0.0))
    edges = (magnitude > mean + float(sigma) * std).astype(np.uint8) * 255

    iterations = max(0, int(dilation_iterations))
    if iterations > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        edges = _zhang_suen_one_iteration(edges)

    return magnitude, edges


def _get_boundary_band(masks: Sequence[np.ndarray], *, band_width: int) -> np.ndarray:
    radius = max(1, int(band_width))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)
    )
    band = np.zeros_like(masks[0])
    for mask in masks:
        outer = cv2.dilate(mask, kernel)
        inner = cv2.erode(mask, kernel)
        band |= (outer > 0) & (inner == 0)

    return band


def _remove_small_edges(edges: np.ndarray, *, min_contour_area: float) -> np.ndarray:
    min_area = max(0.0, float(min_contour_area))
    num_labels, labels = cv2.connectedComponents(edges, connectivity=8)
    # RETR_EXTERNAL would miss components enclosed by another one.
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    kept_labels = np.zeros(num_labels, dtype=bool)
    for index, contour in enumerate(contours):
        is_outer_contour = hierarchy[0][index][3] == -1
        if is_outer_contour and cv2.contourArea(contour) >= min_area:
            x, y = contour[0, 0]
            kept_labels[labels[y, x]] = True

    return kept_labels[labels]


def _snap_mask(
    mask: np.ndarray, *, magnitude: np.ndarray, edges: np.ndarray, tolerance: int
) -> np.ndarray:
    height, width = mask.shape
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dilated_mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    valid_edges = edges & ((distance <= tolerance) | (dilated_mask == 0))

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    contour_groups = {}
    for index, contour in enumerate(contours):
        points = contour.reshape(-1, 2).astype(np.float32)
        number_of_points = len(points)
        snapped_points = points.copy()

        for i, (x, y) in enumerate(points):
            tangent = (
                points[(i + _TANGENT_WINDOW) % number_of_points]
                - points[(i - _TANGENT_WINDOW) % number_of_points]
            )
            tangent_length = np.linalg.norm(tangent)
            if tangent_length < 1e-6:
                continue

            tangent /= tangent_length
            normal_x, normal_y = -tangent[1], tangent[0]
            best_score = 0.0
            for sign in (1.0, -1.0):
                for offset in range(1, tolerance + 1):
                    edge_x = int(round(x + sign * normal_x * offset))
                    edge_y = int(round(y + sign * normal_y * offset))
                    if (
                        0 <= edge_x < width
                        and 0 <= edge_y < height
                        and valid_edges[edge_y, edge_x]
                    ):
                        proximity = 1.0 - offset / (tolerance + 1)
                        score = float(magnitude[edge_y, edge_x]) * proximity
                        if score > best_score:
                            best_score = score
                            snapped_points[i] = (edge_x, edge_y)

        parent = hierarchy[0][index][3]
        group = index if parent == -1 else parent
        contour_groups.setdefault(group, []).append(snapped_points.astype(np.int32))

    # One call per outer contour and its holes: snapped regions can overlap, and
    # filling them all in one call would clear the overlap.
    snapped_mask = np.zeros((height, width), dtype=np.uint8)
    for contour_group in contour_groups.values():
        cv2.fillPoly(snapped_mask, contour_group, color=1)

    return snapped_mask.astype(bool)
