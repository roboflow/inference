from __future__ import annotations

from inference_model_manager.registry_defaults import (
    _K_PREPROC,
    _P_FLORENCE2_REGION,
    _P_IMAGES,
    _P_IMAGES_CLASSES_GEN,
    _P_IMAGES_PROMPT,
    _P_MAX_NEW_TOKENS,
    _p,
)
from inference_server.framework.entities import ModelInterfaceDescription


def get_vlm_text_prompt_interface() -> ModelInterfaceDescription:
    return ModelInterfaceDescription(
        task="vlm",
        params=_p(_P_IMAGES_PROMPT, _K_PREPROC),
        output_schema={
            "type": "roboflow-text-v1",
        },
    )


def get_vlm_text_image_only_interface() -> ModelInterfaceDescription:
    return ModelInterfaceDescription(
        task="vlm",
        params=_p(_P_IMAGES),
        output_schema={
            "type": "roboflow-text-v1",
        },
    )


def get_vlm_text_region_interface() -> ModelInterfaceDescription:
    return ModelInterfaceDescription(
        task="vlm",
        params=_p(_P_FLORENCE2_REGION),
        output_schema={
            "type": "roboflow-text-v1",
        },
    )


def get_vlm_detections_prompt_interface() -> ModelInterfaceDescription:
    return ModelInterfaceDescription(
        task="vlm",
        params=_p(_P_IMAGES_PROMPT),
        output_schema={
            "type": "roboflow-object-detection-compact-v1",
        },
    )


def get_vlm_segmentation_prompt_interface() -> ModelInterfaceDescription:
    return ModelInterfaceDescription(
        task="vlm",
        params=_p(_P_IMAGES_PROMPT),
        output_schema={
            "type": "roboflow-instance-segmentation-compact-v1",
        },
    )


def get_vlm_detections_image_only_interface() -> ModelInterfaceDescription:
    return ModelInterfaceDescription(
        task="vlm",
        params=_p(
            _P_IMAGES,
            {
                "labels_mode": {"type": "str", "required": False},
                "classes": {"type": "list[str]", "required": False},
            },
            _P_MAX_NEW_TOKENS,
        ),
        output_schema={
            "type": "roboflow-object-detection-compact-v1",
        },
    )


def get_vlm_document_interface() -> ModelInterfaceDescription:
    return ModelInterfaceDescription(
        task="vlm",
        params=_p(_P_IMAGES, _P_MAX_NEW_TOKENS),
        output_schema={
            "type": "roboflow-object-detection-compact-v1",
        },
    )


def get_vlm_keypoints_image_only_interface() -> ModelInterfaceDescription:
    return ModelInterfaceDescription(
        task="vlm",
        params=_p(_P_IMAGES_CLASSES_GEN),
        output_schema={
            "type": "roboflow-keypoints-compact-v1",
        },
    )


def get_vlm_embeddings_image_only_interface() -> ModelInterfaceDescription:
    return ModelInterfaceDescription(
        task="vlm",
        params=_p(_P_IMAGES),
        output_schema={
            "type": "roboflow-embeddings-compact-v1",
        },
    )


get_vlm_interface = get_vlm_text_prompt_interface
