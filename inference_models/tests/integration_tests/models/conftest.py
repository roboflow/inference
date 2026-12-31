import hashlib
import os
import zipfile
from pathlib import Path

import pytest
import requests
from filelock import FileLock

ASSETS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "assets"))
MODELS_DIR = os.path.join(ASSETS_DIR, "models")
CLIP_RN50_TORCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/clip_packages/RN50/torch/model.pt"
CLIP_RN50_ONNX_VISUAL = "https://storage.googleapis.com/roboflow-tests-assets/clip_packages/RN50/onnx/visual.onnx"
CLIP_RN50_ONNX_TEXTUAL = "https://storage.googleapis.com/roboflow-tests-assets/clip_packages/RN50/onnx/textual.onnx"
PE_MODEL_URL = "https://storage.googleapis.com/roboflow-tests-assets/perception-encoder/pe-core-b16-224/model.pt"
PE_CONFIG_URL = "https://storage.googleapis.com/roboflow-tests-assets/perception-encoder/pe-core-b16-224/config.json"
FLORENCE2_BASE_FT_URL = "https://storage.googleapis.com/roboflow-tests-assets/florence2/florence-2-base-converted-for-transformers-056.zip"
FLORENCE2_LARGE_FT_URL = "https://storage.googleapis.com/roboflow-tests-assets/florence2/florence-2-large-converted-for-transformers-056.zip"
QWEN25VL_3B_FT_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/qwen/qwen25vl-3b.zip"
)
QWEN35_08B_FT_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/qwen/qwen35-0.8b.zip"
)
PALIGEMMA_BASE_FT_URL = "https://storage.googleapis.com/roboflow-tests-assets/paligemma/paligemma2-3b-pt-224.zip"
SMOLVLM_BASE_FT_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/smolvlm/smolvlm-256m.zip"
)
MOONDREAM2_BASE_FT_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/moondream2/moondream2-2b.zip"
)
GLM_OCR_BASE_FT_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/glm-ocr/glm-ocr.zip"
)
VJEPA_ACTION_RECOGNITION_T23_URL = "https://storage.googleapis.com/roboflow-tests-assets/vjepa2_1/action-recognition-vitb-384-t23.zip"
VJEPA_PREDICTION_VIDEO_URL = "https://storage.googleapis.com/roboflow-tests-assets/vjepa2_1/synthetic-086-first-window-h264-v1.mp4"
COIN_COUNTING_RFDETR_NANO_TORCH_CS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-rfdetr-nano-torch-cs-stretch-640.zip"
COIN_COUNTING_RFDETR_NANO_ONNX_CS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-onnx-cs-stretch-640.zip"
COIN_COUNTING_RFDETR_NANO_ONNX_STATIC_CROP_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-onnx-static-crop-letterbox-640.zip"
COIN_COUNTING_RFDETR_NANO_TORCH_STATIC_CROP_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-torch-static-crop-letterbox-640.zip"

COIN_COUNTING_RFDETR_NANO_ONNX_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-onnx-center-crop-640.zip"
COIN_COUNTING_RFDETR_NANO_TORCH_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-torch-center-crop-640.zip"
COIN_COUNTING_RFDETR_NANO_ONNX_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-onnx-static-crop-center-crop-640.zip"
COIN_COUNTING_RFDETR_NANO_TORCH_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-torch-static-crop-center-crop-640.zip"
COIN_COUNTING_RFDETR_NANO_ONNX_STATIC_BS_NONSQUARE_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-onnx-static-bs-nonsquare-letterbox.zip"
COIN_COUNTING_RFDETR_NANO_TORCH_STATIC_BS_NONSQUARE_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-torch-static-bs-nonsquare-letterbox.zip"
COIN_COUNTING_RFDETR_ATTO_TORCH_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-rfdetr-atto-torch-stretch.zip"
COIN_COUNTING_RFDETR_ATTO_ONNX_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-rfdetr-atto-onnx-stretch.zip"
COIN_COUNTING_RFDETR_FEMTO_TORCH_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-rfdetr-femto-torch-stretch.zip"
COIN_COUNTING_RFDETR_FEMTO_ONNX_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-rfdetr-femto-onnx-stretch.zip"
COIN_COUNTING_RFDETR_PICO_TORCH_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-rfdetr-pico-torch-stretch.zip"
COIN_COUNTING_RFDETR_PICO_ONNX_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-rfdetr-pico-onnx-stretch.zip"
RFDETR_KP_PREVIEW_ONNX_GLUE_STICKS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-kp-preview-onnx-glue-sticks.zip"
RFDETR_KP_PREVIEW_TRT_PACKAGE_ENV = "INFERENCE_MODELS_RFDETR_KP_TRT_PACKAGE"
RFDETR_NANO_EXECUTORCH_CS_STRETCH_PACKAGE_ENV = (
    "INFERENCE_MODELS_RFDETR_EXECUTORCH_PACKAGE"
)

OG_RFDETR_WEIGHTS_URL = "https://storage.googleapis.com/rfdetr/rf-detr-base-coco.pth"

COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-onnx-dynamic-bs-letterbox.zip"
COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_LETTERBOX_FUSED_NMS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-onnx-dynamic-bs-letterbox-fused-nms.zip"
COIN_COUNTING_YOLOV8N_ONNX_STATIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-onnx-static-bs-letterbox.zip"
COIN_COUNTING_YOLOV8N_TORCH_SCRIPT_STATIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-torchscript-static-bs-letterbox.zip"
COIN_COUNTING_YOLOV8N_TORCH_SCRIPT_STATIC_BS_LETTERBOX_FUSED_NMS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-torchscript-static-bs-letterbox-fused-nms.zip"
COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-onnx-dynamic-bs-static-crop-stretch.zip"
COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_STATIC_CROP_STRETCH_NMS_FUSED_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-onnx-dynamic-bs-static-crop-stretch-nms-fused.zip"
COIN_COUNTING_YOLOV8N_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-onnx-static-bs-static-crop-stretch.zip"
COIN_COUNTING_YOLOV8N_TORCH_SCRIPT_STATIC_BS_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-torchscript-static-bs-static-crop-stretch.zip"
COIN_COUNTING_YOLOV8N_TORCH_SCRIPT_STATIC_BS_STATIC_CROP_STRETCH_NMS_FUSED_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-torchscript-static-bs-static-crop-stretch-nms-fused.zip"
COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-onnx-dynamic-bs-center-crop.zip"
COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_CENTER_CROP_NMS_FUSED_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-onnx-dynamic-bs-center-crop-fused-nms.zip"
COIN_COUNTING_YOLOV8N_ONNX_STATIC_BS_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-onnx-static-bs-center-crop.zip"
COIN_COUNTING_YOLOV8N_TORCHSCRIPT_STATIC_BS_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-torchscript-static-bs-center-crop.zip"
COIN_COUNTING_YOLOV8N_TORCHSCRIPT_STATIC_BS_CENTER_CROP_FUSED_NMS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-torchscript-static-bs-center-crop-fused-nms.zip"
COIN_COUNTING_YOLO5_ONNX_STATIC_BS_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov5-od-static-bs-letterbox-onnx.zip"
COIN_COUNTING_YOLO5_ONNX_DYNAMIC_BS_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov5-od-dynamic-bs-letterbox-onnx.zip"

COIN_COUNTING_YOLO_NAS_ONNX_DYNAMIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolo-nas-onnx-dynamic-bs-letterbox.zip"
COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolo-nas-onnx-static-bs-letterbox.zip"
COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_STATIC_CROP_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolo-nas-onnx-static-bs-static-crop-letterbox.zip"
COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolo-nas-onnx-static-bs-static-crop-stretch.zip"
COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolo-nas-onnx-static-bs-static-crop-center-crop.zip"
COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolo-nas-onnx-static-bs-center-crop.zip"

COIN_COUNTING_YOLACT_ONNX_STATIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolact-static-bs-letterbox-onnx.zip"
COIN_COUNTING_YOLACT_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolact-static-bs-static-crop-stretch-onnx.zip"
COIN_COUNTING_YOLACT_ONNX_STATIC_BS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolact-static-bs-stretch-onnx.zip"

COIN_COUNTING_YOLOLITE_EDGE_N_ONNX_STATIC_BS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-yololite-edge-n-onnx-static-bs-stretch.zip"
COIN_COUNTING_YOLOLITE_EDGE_N_ONNX_DYNAMIC_BS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-yololite-edge-n-onnx-dynamic-bs-stretch.zip"
COIN_COUNTING_YOLOLITE_EDGE_N_ONNX_DYNAMIC_BS_STRETCH_FUSED_NMS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/coin-counting-yololite-edge-n-onnx-dynamic-bs-stretch-fused-nms.zip"

ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-dynamic-bs-stretch.zip"
ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STRETCH_FUSED_NMS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-dynamic-bs-stretch-fused-nms.zip"
ASL_YOLOV8N_SEG_ONNX_STATIC_BS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-static-bs-stretch.zip"
ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-torchscript-static-bs-stretch.zip"
ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STRETCH_FUSED_NMS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-torchscript-static-bs-stretch-fused-nms.zip"
ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-dynamic-bs-static-crop-stretch.zip"
ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_STRETCH_FUSED_NMS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-dynamic-bs-static-crop-stretch-fused-nms.zip"
ASL_YOLOV8N_SEG_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-static-bs-static-crop-stretch.zip"
ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-torchscript-static-bs-static-crop-stretch.zip"
ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STATIC_CROP_STRETCH_FUSED_NMS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-torchscript-static-bs-static-crop-stretch-fused-nms.zip"
ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-dynamic-bs-static-crop-center-crop.zip"
ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_CENTER_CROP_FUSED_NMS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-dynamic-bs-static-crop-center-crop-fused-nms.zip"
ASL_YOLOV8N_SEG_ONNX_STATIC_BS_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-static-bs-static-crop-center-crop.zip"
ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-torchscript-static-bs-static-crop-center-crop.zip"
ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-dynamic-bs-center-crop.zip"
ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-torchscript-static-bs-center-crop.zip"
ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-onnx-dynamic-bs-static-crop-letterbox.zip"
ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STATIC_CROP_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-seg-torchscript-static-bs-static-crop-letterbox.zip"
ASL_YOLOv5_SEG_ONNX_STATIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov5-seg-static-bs-letterbox-onnx.zip"
ASL_YOLOv7_SEG_ONNX_STATIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov7-seg-static-bs-letterbox-onnx.zip"

DEEP_LAB_V3_SEGMENTATION_ONNX_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/deep-lab-v3-plus-segmentation-stretch-onnx.zip"
DEEP_LAB_V3_SEGMENTATION_TORCH_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/deep-lab-v3-plus-segmentation-stretch-torch.zip"
DEEP_LAB_V3_SEGMENTATION_ONNX_STATIC_CROP_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/deep-lab-v3-plus-segmentation-center-crop-letterbox-onnx.zip"
DEEP_LAB_V3_SEGMENTATION_TORCH_STATIC_CROP_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/deep-lab-v3-plus-segmentation-center-crop-letterbox-torch.zip"
DEEP_LAB_V3_SEGMENTATION_ONNX_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/deep-lab-v3-plus-segmentation-static-crop-center-crop-onnx.zip"
DEEP_LAB_V3_SEGMENTATION_TORCH_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/deep-lab-v3-plus-segmentation-static-crop-center-crop-torch.zip"

FLOWERS_MULTI_LABEL_VIT_HF_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/vit-multi-label-hugging-face.zip"
FLOWERS_MULTI_LABEL_VIT_ONNX_DYNAMIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/vit-multi-label-onnx-dynamic-bs.zip"
FLOWERS_MULTI_LABEL_VIT_ONNX_STATIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/vit-multi-label-onnx-static-bs.zip"

FLOWERS_MULTI_LABEL_RES_NET_TORCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/res-net-multi-label-torch.zip"
FLOWERS_MULTI_LABEL_RES_NET_ONNX_DYNAMIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/res-net-multi-label-onnx-dynamic-bs.zip"
FLOWERS_MULTI_LABEL_RES_NET_ONNX_STATIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/res-net-multi-label-onnx-static-bs.zip"

VEHICLES_MULTI_CLASS_VIT_HF_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/vit-multi-class-hugging-face.zip"
VEHICLES_MULTI_CLASS_VIT_ONNX_DYNAMIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/vit-multi-class-onnx-dynamic-bs.zip"
VEHICLES_MULTI_CLASS_VIT_ONNX_STATIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/vit-multi-class-onnx-static-bs.zip"

VEHICLES_MULTI_CLASS_RES_NET_TORCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/res-net-multi-class-torch.zip"
VEHICLES_MULTI_CLASS_RES_NET_ONNX_DYNAMIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/res-net-multi-class-onnx-dynamic-bs.zip"
VEHICLES_MULTI_CLASS_RES_NET_ONNX_STATIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/res-net-multi-class-onnx-static-bs.zip"

YOLOV8N_POSE_ONNX_STATIC_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-static-center-crop.zip"
YOLOV8N_POSE_ONNX_STATIC_STATIC_CROP_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-static-static-crop-center-crop.zip"
YOLOV8N_POSE_ONNX_STATIC_STATIC_CROP_LETTERBOX_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-static-static-crop-letterbox.zip"
YOLOV8N_POSE_ONNX_STATIC_STATIC_CROP_STRETCH_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-static-static-crop-stretch.zip"
YOLOV8N_POSE_ONNX_DYNAMIC_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-dynamic-center-crop.zip"
YOLOV8N_POSE_ONNX_DYNAMIC_STATIC_CROP_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-dynamic-static-crop-center-crop.zip"
YOLOV8N_POSE_ONNX_DYNAMIC_STATIC_CROP_LETTERBOX_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-dynamic-static-crop-letterbox.zip"
YOLOV8N_POSE_ONNX_DYNAMIC_STATIC_CROP_STRETCH_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-dynamic-static-crop-stretch.zip"
YOLOV8N_POSE_ONNX_DYNAMIC_NMS_FUSED_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-dynamic-nms-fused-center-crop.zip"
YOLOV8N_POSE_ONNX_DYNAMIC_NMS_FUSED_STATIC_CROP_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-onnx-dynamic-nms-fused-static-crop-center-crop.zip"
YOLOV8N_POSE_TORCHSCRIPT_STATIC_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-torchscript-static-center-crop.zip"
YOLOV8N_POSE_TORCHSCRIPT_STATIC_STATIC_CROP_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-torchscript-static-static-crop-center-crop.zip"
YOLOV8N_POSE_TORCHSCRIPT_STATIC_STATIC_CROP_LETTERBOX_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-torchscript-static-static-crop-letterbox.zip"
YOLOV8N_POSE_TORCHSCRIPT_STATIC_STATIC_CROP_STRETCH_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-torchscript-static-static-crop-stretch.zip"
YOLOV8N_POSE_TORCHSCRIPT_STATIC_NMS_FUSED_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-torchscript-static-nms-fused-center-crop.zip"
YOLOV8N_POSE_TORCHSCRIPT_STATIC_NMS_FUSED_STATIC_CROP_CENTER_CROP_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-torchscript-static-nms-fused-static-crop-center-crop.zip"

YOLOV8_CLS_ONNX_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8-cls-onnx-static-bs.zip"

SNAKES_RFDETR_SEG_TORCH_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-torch-stretch.zip"
SNAKES_RFDETR_SEG_ONNX_STATIC_BS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-onnx-static-bs-stretch.zip"
SNAKES_RFDETR_SEG_TORCH_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-torch-letterbox.zip"
SNAKES_RFDETR_SEG_ONNX_STATIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-onnx-static-bs-letterbox.zip"
FORKLIFTS_RFDETR_OBB_2XL_ONNX_STATIC_BS_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/forklifts-rfdetr-obb-2xl-onnx-static-bs-letterbox-1024.zip"
SNAKES_RFDETR_SEG_TORCH_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-torch-center-crop.zip"
SNAKES_RFDETR_SEG_ONNX_STATIC_BS_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-onnx-static-bs-center-crop.zip"
SNAKES_RFDETR_SEG_TORCH_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-torch-static-crop-stretch.zip"
SNAKES_RFDETR_SEG_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-onnx-static-bs-static-crop-stretch.zip"
SNAKES_RFDETR_SEG_TORCH_STATIC_CROP_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-torch-static-crop-letterbox.zip"
SNAKES_RFDETR_SEG_ONNX_STATIC_BS_STATIC_CROP_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-onnx-static-bs-static-crop-letterbox.zip"
SNAKES_RFDETR_SEG_TORCH_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-torch-static-crop-center-crop.zip"
SNAKES_RFDETR_SEG_ONNX_STATIC_BS_STATIC_CROP_CENTER_CROP_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-onnx-static-bs-static-crop-center-crop.zip"
SNAKES_RFDETR_SEG_ONNX_STATIC_BS_NONSQUARE_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-onnx-static-bs-nonsquare-letterbox.zip"
SNAKES_RFDETR_SEG_TORCH_STATIC_BS_NONSQUARE_LETTERBOX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-torch-static-bs-nonsquare-letterbox.zip"

BALLOONS_RFDETR_SEM_NANO_ONNX_STATIC_BS_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-sem-nano-onnx-static-bs-stretch.zip"
BALLOONS_RFDETR_SEM_NANO_TORCH_STRETCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-sem-nano-torch-stretch.zip"
BALLOONS_RFDETR_SEM_NANO_T4_TRT_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-sem-nano-t4-trt.zip"

DINOV3_CLASSIFICATION_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/dinov3-classification-onnx.zip"
DINOV3_MULTI_LABEL_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/dinov3-multi-label-onnx.zip"
DINOV3_CLASSIFICATION_TORCH_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/dinov3-classification-torch.zip"
DINOV3_MULTI_LABEL_TORCH_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/dinov3-multi-label-torch.zip"

CONVNEXT_SINGLE_LABEL_ONNX_STATIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/convnext-single-label-onnx-static-bs.zip"
CONVNEXT_SINGLE_LABEL_ONNX_DYNAMIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/convnext-single-label-onnx-dynamic-bs.zip"
CONVNEXT_SINGLE_LABEL_TORCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/convnext-single-label-torch.zip"
CONVNEXT_MULTI_LABEL_ONNX_STATIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/convnext-multi-label-onnx-static-bs.zip"
CONVNEXT_MULTI_LABEL_ONNX_DYNAMIC_BS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/convnext-multi-label-onnx-dynamic-bs.zip"
CONVNEXT_MULTI_LABEL_TORCH_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/convnext-multi-label-torch.zip"

YOLO26N_SEG_SNAKES_STRETCH_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-seg-snakes-stretch-onnx-static.zip"
YOLO26N_SEG_SNAKES_STRETCH_ONNX_DYNAMIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-seg-snakes-stretch-onnx-dynamic.zip"
YOLO26N_SEG_SNAKES_STRETCH_TORCH_SCRIPT_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-seg-snakes-stretch-torch-script.zip"
YOLO26N_SEG_SNAKES_LETTERBOX_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-seg-snakes-letterbox-onnx-static.zip"
YOLO26N_SEG_SNAKES_LETTERBOX_ONNX_DYNAMIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-seg-snakes-letterbox-onnx-dynamic.zip"
YOLO26N_SEG_SNAKES_LETTERBOX_TORCH_SCRIPT_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-seg-snakes-letterbox-torch-script.zip"
YOLO26N_SEM_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-sem-onnx-static.zip"
YOLO26N_SEM_ONNX_DYNAMIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-sem-onnx-dynamic.zip"
YOLO26N_SEM_TORCH_SCRIPT_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-sem-torch-script.zip"
YOLO26N_DEPTH_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-depth-onnx-static.zip"
YOLO26N_DEPTH_ONNX_DYNAMIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-depth-onnx-dynamic.zip"
YOLO26N_DEPTH_TORCH_SCRIPT_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-depth-torch-script.zip"
YOLO26N_POSE_BASKETBALL_LETTERBOX_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-pose-basketball-letterbox-onnx-static.zip"
YOLO26N_POSE_BASKETBALL_LETTERBOX_ONNX_DYNAMIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-pose-basketball-letterbox-onnx-dynamic.zip"
YOLO26N_POSE_BASKETBALL_LETTERBOX_TORCH_SCRIPT_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-pose-basketball-letterbox-torch-script.zip"
YOLO26N_POSE_BASKETBALL_STRETCH_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-pose-basketball-stretch-onnx-static.zip"
YOLO26N_POSE_BASKETBALL_STRETCH_ONNX_DYNAMIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-pose-basketball-stretch-onnx-dynamic.zip"
YOLO26N_POSE_BASKETBALL_STRETCH_TORCH_SCRIPT_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-pose-basketball-stretch-torch-script.zip"
YOLO26N_object_detection_sunflowers_STRETCH_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-object-detection-sunflowers-stretch-onnx-static.zip"
YOLO26N_object_detection_sunflowers_STRETCH_ONNX_DYNAMIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-object-detection-sunflowers-stretch-onnx-dynamic.zip"
YOLO26N_object_detection_sunflowers_STRETCH_TORCH_SCRIPT_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-object-detection-sunflowers-stretch-torch-script.zip"
YOLO26N_object_detection_sunflowers_LETTERBOX_ONNX_STATIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-object-detection-sunflowers-letterbox-onnx-static.zip"
YOLO26N_object_detection_sunflowers_LETTERBOX_ONNX_DYNAMIC_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-object-detection-sunflowers-letterbox-onnx-dynamic.zip"
YOLO26N_object_detection_sunflowers_LETTERBOX_TORCH_SCRIPT_URL = "https://storage.googleapis.com/roboflow-tests-assets/yolo26n-packages/yolo26n-object-detection-sunflowers-letterbox-torch-script.zip"

DEPTH_ANYTHING_V2_SMALL_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/depth-anything-v2.zip"
DEPTH_ANYTHING_V3_SMALL_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/depth-anything-v3-small.zip"
DEPTH_ANYTHING_V3_BASE_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/depth-anything-v3-base.zip"
DOCTR_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/doctr-dbnet-rn50-crnn-vgg16-v2.zip"
EASY_OCR_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/easy-ocr-english.zip"
TROCR_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/tr-ocr-small-printed.zip"
L2CS_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/l2cs-net.zip"
OWLv2_PACKAGE_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/owlv2.zip"
)
INSTANT_MODEL_COIN_COUNTING_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/instant-model-coin-counting.zip"
SAM_PACKAGE_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/sam.zip"
)
SAM2_PACKAGE_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/sam2.zip"
)
SAM2_VIDEO_PACKAGE_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/"
    "sam2video-small.zip"
)

RFDETR_NANO_T4_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-nano-t4-trt.zip"
RFDETR_SEG_NANO_T4_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-seg-nano-t4-trt.zip"
YOLOV8N_640_T4_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-640-t4-trt.zip"
COIN_COUNTING_TRT_PACKAGE_YOLO_V8_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8-coin-counting-trt-t4-package.zip"
COIN_COUNTING_TRT_PACKAGE_RF_DETR_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rfdetr-coin-counting-trt-t4-package.zip"
FORKLIFTS_RFDETR_OBB_2XL_T4_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/forklifts-rfdetr-obb-2xl-t4-trt.zip"
COIN_COUNTING_TRT_PACKAGE_YOLO_NAS_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolo-nas-coin-counting-trt-t4-package.zip"
COIN_COUNTING_TRT_PACKAGE_YOLO_26_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolo26-coin-counting-trt-t4-package.zip"

ASL_TRT_PACKAGE_RFDETR_SEG_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/rf-detr-seg-asl-trt-t4-package.zip"
ASL_TRT_PACKAGE_YOLO26_SEG_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolo26-seg-asl-trt-t4-package.zip"
ASL_TRT_PACKAGE_YOLOV8_SEG_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8-seg-asl-trt-t4-package.zip"

YOLOV8N_POSE_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov8n-pose-trt-t4-package.zip"
YOLO26N_POSE_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov26n-pose-trt-t4-package.zip"

RESNET_SINGLE_LABEL_CLS_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/resnet-single-label-cls-trt-t4-package.zip"
RESNET_MULTI_LABEL_CLS_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/resnet-multi-label-cls-trt-t4-package.zip"

VIT_SINGLE_LABEL_CLS_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/vit-single-label-cls-trt-t4-package.zip"
VIT_MULTI_LABEL_CLS_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/vit-multi-label-cls-trt-t4-package.zip"

YOLOV10_TRT_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/yolov10-trt-t4-package.zip"
SAM3_PACKAGE_URL = (
    "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/sam3.zip"
)
DINOV2_SMALL_EMBEDDING_ONNX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/dinov2-small-embedding-onnx.zip"
DINOV3_VITS16_EMBEDDING_ONNX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/dinov3-vits16-embedding-onnx.zip"
SIGLIP2_BASE_PATCH16_224_EMBEDDING_ONNX_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/siglip2-base-patch16-224-embedding-onnx.zip"


@pytest.fixture(scope="module")
def original_clip_download_dir() -> str:
    clip_dir = os.path.join(MODELS_DIR, "clip_original")
    os.makedirs(clip_dir, exist_ok=True)
    return clip_dir


@pytest.fixture(scope="module")
def clip_rn50_pytorch_path() -> str:
    package_path = os.path.join(MODELS_DIR, "clip_rn50", "torch")
    os.makedirs(package_path, exist_ok=True)
    model_path = os.path.join(package_path, "model.pt")
    _download_if_not_exists(file_path=model_path, url=CLIP_RN50_TORCH_URL)
    return package_path


@pytest.fixture(scope="module")
def clip_rn50_onnx_path() -> str:
    package_path = os.path.join(MODELS_DIR, "clip_rn50", "onnx")
    os.makedirs(package_path, exist_ok=True)
    visual_path = os.path.join(package_path, "visual.onnx")
    textual_path = os.path.join(package_path, "textual.onnx")
    _download_if_not_exists(file_path=visual_path, url=CLIP_RN50_ONNX_VISUAL)
    _download_if_not_exists(file_path=textual_path, url=CLIP_RN50_ONNX_TEXTUAL)
    return package_path


@pytest.fixture(scope="module")
def perception_encoder_path() -> str:
    package_path = os.path.join(MODELS_DIR, "perception_encoder")
    os.makedirs(package_path, exist_ok=True)
    model_path = os.path.join(package_path, "model.pt")
    config_path = os.path.join(package_path, "config.json")
    _download_if_not_exists(file_path=model_path, url=PE_MODEL_URL)
    _download_if_not_exists(file_path=config_path, url=PE_CONFIG_URL)
    return package_path


def _download_if_not_exists(file_path: str, url: str, lock_timeout: int = 180) -> None:
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    lock_path = f"{file_path}.lock"
    with FileLock(lock_file=lock_path, timeout=lock_timeout):
        if os.path.exists(file_path):
            return None
        with requests.get(url, stream=True) as response:
            response.raise_for_status()
            with open(file_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)


@pytest.fixture(scope="module")
def dinov2_small_embedding_onnx_package() -> str:
    return download_model_package(
        model_package_zip_url=DINOV2_SMALL_EMBEDDING_ONNX_URL,
        package_name="dinov2-small-embedding-onnx",
    )


@pytest.fixture(scope="module")
def dinov3_vits16_embedding_onnx_package() -> str:
    return download_model_package(
        model_package_zip_url=DINOV3_VITS16_EMBEDDING_ONNX_URL,
        package_name="dinov3-vits16-embedding-onnx",
    )


@pytest.fixture(scope="module")
def siglip2_base_patch16_224_embedding_onnx_package() -> str:
    return download_model_package(
        model_package_zip_url=SIGLIP2_BASE_PATCH16_224_EMBEDDING_ONNX_URL,
        package_name="siglip2-base-patch16-224-embedding-onnx",
    )


@pytest.fixture(scope="module")
def florence2_base_ft_path() -> str:
    package_dir = os.path.join(MODELS_DIR, "florence2")
    unzipped_package_path = os.path.join(package_dir, "florence-2-base")
    os.makedirs(package_dir, exist_ok=True)
    zip_path = os.path.join(package_dir, "base-ft.zip")
    _download_if_not_exists(file_path=zip_path, url=FLORENCE2_BASE_FT_URL)
    lock_path = f"{unzipped_package_path}.lock"
    with FileLock(lock_path, timeout=180):
        if not os.path.exists(unzipped_package_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(package_dir)
    return unzipped_package_path


@pytest.fixture(scope="module")
def florence2_large_ft_path() -> str:
    package_dir = os.path.join(MODELS_DIR, "florence2")
    unzipped_package_path = os.path.join(package_dir, "florence-2-base")
    os.makedirs(package_dir, exist_ok=True)
    zip_path = os.path.join(package_dir, "large-ft.zip")
    _download_if_not_exists(file_path=zip_path, url=FLORENCE2_LARGE_FT_URL)
    lock_path = f"{unzipped_package_path}.lock"
    with FileLock(lock_path, timeout=180):
        if not os.path.exists(unzipped_package_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(package_dir)
    return unzipped_package_path


@pytest.fixture(scope="module")
def qwen25vl_3b_path() -> str:
    package_dir = os.path.join(MODELS_DIR, "qwen25vl-3b")
    unzipped_package_path = os.path.join(package_dir, "weights")
    os.makedirs(package_dir, exist_ok=True)
    zip_path = os.path.join(package_dir, "qwen25vl-3b.zip")
    _download_if_not_exists(file_path=zip_path, url=QWEN25VL_3B_FT_URL)
    lock_path = f"{unzipped_package_path}.lock"
    with FileLock(lock_path, timeout=180):
        if not os.path.exists(unzipped_package_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(package_dir)
    return unzipped_package_path


@pytest.fixture(scope="module")
def qwen35_08b_path() -> str:
    package_dir = os.path.join(MODELS_DIR, "qwen35-0.8b")
    unzipped_package_path = os.path.join(package_dir, "weights")
    os.makedirs(package_dir, exist_ok=True)
    zip_path = os.path.join(package_dir, "qwen35-0.8b.zip")
    _download_if_not_exists(file_path=zip_path, url=QWEN35_08B_FT_URL)
    lock_path = f"{unzipped_package_path}.lock"
    with FileLock(lock_path, timeout=180):
        if not os.path.exists(unzipped_package_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(package_dir)
    return unzipped_package_path


@pytest.fixture(scope="module")
def paligemma_3b_224_path() -> str:
    package_dir = os.path.join(MODELS_DIR, "paligemma2-3b-pt-224")
    unzipped_package_path = os.path.join(package_dir, "weights")
    os.makedirs(package_dir, exist_ok=True)
    zip_path = os.path.join(package_dir, "paligemma2-3b-pt-224.zip")
    _download_if_not_exists(file_path=zip_path, url=PALIGEMMA_BASE_FT_URL)
    lock_path = f"{unzipped_package_path}.lock"
    with FileLock(lock_path, timeout=180):
        if not os.path.exists(unzipped_package_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(package_dir)
    return unzipped_package_path


@pytest.fixture(scope="module")
def smolvlm_256m_path() -> str:
    package_dir = os.path.join(MODELS_DIR, "smolvlm-256m")
    unzipped_package_path = os.path.join(package_dir, "weights")
    os.makedirs(package_dir, exist_ok=True)
    zip_path = os.path.join(package_dir, "smolvlm-256m.zip")
    _download_if_not_exists(file_path=zip_path, url=SMOLVLM_BASE_FT_URL)
    lock_path = f"{unzipped_package_path}.lock"
    with FileLock(lock_path, timeout=180):
        if not os.path.exists(unzipped_package_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(package_dir)
    return unzipped_package_path


@pytest.fixture(scope="module")
def moondream2_path() -> str:
    package_dir = os.path.join(MODELS_DIR, "moondream2")
    unzipped_package_path = os.path.join(package_dir, "moondream2-2b")
    os.makedirs(package_dir, exist_ok=True)
    zip_path = os.path.join(package_dir, "moondream2-2b.zip")
    _download_if_not_exists(file_path=zip_path, url=MOONDREAM2_BASE_FT_URL)
    lock_path = f"{unzipped_package_path}.lock"
    with FileLock(lock_path, timeout=180):
        if not os.path.exists(unzipped_package_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(unzipped_package_path)
    return unzipped_package_path


@pytest.fixture(scope="module")
def glm_ocr_path() -> str:
    package_dir = os.path.join(MODELS_DIR, "glm-ocr")
    unzipped_package_path = os.path.join(package_dir, "weights")
    os.makedirs(package_dir, exist_ok=True)
    zip_path = os.path.join(package_dir, "glm-ocr.zip")
    _download_if_not_exists(file_path=zip_path, url=GLM_OCR_BASE_FT_URL)
    lock_path = f"{unzipped_package_path}.lock"
    with FileLock(lock_path, timeout=180):
        if not os.path.exists(unzipped_package_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(package_dir)
    return unzipped_package_path


def download_model_package(
    model_package_zip_url: str,
    package_name: str,
) -> str:
    package_dir = os.path.join(MODELS_DIR, package_name)
    unzipped_package_path = os.path.join(package_dir, "unpacked")
    os.makedirs(package_dir, exist_ok=True)
    zip_path = os.path.join(package_dir, "package.zip")
    _download_if_not_exists(file_path=zip_path, url=model_package_zip_url)
    lock_path = f"{unzipped_package_path}.lock"
    with FileLock(lock_path, timeout=180):
        if not os.path.exists(unzipped_package_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(unzipped_package_path)
    return unzipped_package_path


@pytest.fixture(scope="module")
def vjepa_action_recognition_package() -> Path:
    """Locate the trained t23 package, or download the published test fixture.

    Returns:
        Directory containing the flat V-JEPA export.
    """
    local_dir = os.environ.get("VJEPA_ACTION_RECOGNITION_PACKAGE_DIR")
    if local_dir:
        package_dir = Path(local_dir).expanduser().resolve()
    else:
        package_dir = Path(
            download_model_package(
                model_package_zip_url=VJEPA_ACTION_RECOGNITION_T23_URL,
                package_name="vjepa2-1-action-recognition-t23",
            )
        ).resolve()

    return package_dir


@pytest.fixture(scope="module")
def vjepa_prediction_video() -> Path:
    """Locate the H.264 clip for the prediction regression.

    Returns:
        Path to the 16-second clip at 4 fps from synthetic test video 086.
    """
    local_path = os.environ.get("VJEPA_ACTION_RECOGNITION_VIDEO_PATH")
    if local_path:
        path = Path(local_path).expanduser()
    else:
        path = Path(ASSETS_DIR) / "synthetic-086-first-window-h264-v1.mp4"
        _download_if_not_exists(file_path=str(path), url=VJEPA_PREDICTION_VIDEO_URL)

    return path


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_torch_cs_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_TORCH_CS_STRETCH_URL,
        package_name="coin-counting-rfdetr-nano-torch-cs-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_atto_torch_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_ATTO_TORCH_STRETCH_URL,
        package_name="coin-counting-rfdetr-atto-torch-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_atto_onnx_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_ATTO_ONNX_STRETCH_URL,
        package_name="coin-counting-rfdetr-atto-onnx-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_femto_torch_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_FEMTO_TORCH_STRETCH_URL,
        package_name="coin-counting-rfdetr-femto-torch-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_femto_onnx_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_FEMTO_ONNX_STRETCH_URL,
        package_name="coin-counting-rfdetr-femto-onnx-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_pico_torch_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_PICO_TORCH_STRETCH_URL,
        package_name="coin-counting-rfdetr-pico-torch-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_pico_onnx_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_PICO_ONNX_STRETCH_URL,
        package_name="coin-counting-rfdetr-pico-onnx-stretch",
    )


@pytest.fixture(scope="module")
def rfdetr_kp_preview_onnx_glue_sticks_package() -> str:
    return download_model_package(
        model_package_zip_url=RFDETR_KP_PREVIEW_ONNX_GLUE_STICKS_URL,
        package_name="rfdetr-kp-preview-onnx-glue-sticks",
    )


@pytest.fixture(scope="module")
def rfdetr_kp_preview_trt_package() -> str:
    package_path = os.getenv(RFDETR_KP_PREVIEW_TRT_PACKAGE_ENV)
    if not package_path or not os.path.isdir(package_path):
        pytest.skip(
            "RF-DETR keypoint TRT package is not published yet. Set "
            f"{RFDETR_KP_PREVIEW_TRT_PACKAGE_ENV} to a local flat package directory "
            "(class_names.txt, inference_config.json, trt_config.json, engine.plan, "
            "keypoints_metadata.json) or wait for Core-team Surface 2 upload."
        )
    return package_path


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_executorch_cs_stretch_package() -> str:
    package_path = os.getenv(RFDETR_NANO_EXECUTORCH_CS_STRETCH_PACKAGE_ENV)
    if not package_path or not os.path.isdir(package_path):
        pytest.skip(
            "RF-DETR ExecuTorch package is not published. Set "
            f"{RFDETR_NANO_EXECUTORCH_CS_STRETCH_PACKAGE_ENV} to a local package directory "
            "(model_config.json, class_names.txt, inference_config.json, weights.pte and "
            "weights.ptd if the program has one) exported from the coin-counting RF-DETR "
            "Nano torch package."
        )
    return package_path


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_onnx_cs_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_ONNX_CS_STRETCH_URL,
        package_name="coin-counting-rfdetr-nano-onnx-cs-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_onnx_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_ONNX_STATIC_CROP_LETTERBOX_URL,
        package_name="coin-counting-rfdetr-nano-onnx-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_torch_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_TORCH_STATIC_CROP_LETTERBOX_URL,
        package_name="coin-counting-rfdetr-nano-torch-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_onnx_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_ONNX_CENTER_CROP_URL,
        package_name="coin-counting-rfdetr-nano-onnx-center-crop",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_torch_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_TORCH_CENTER_CROP_URL,
        package_name="coin-counting-rfdetr-nano-torch-center-crop",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_onnx_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_ONNX_STATIC_CROP_CENTER_CROP_URL,
        package_name="coin-counting-rfdetr-nano-onnx-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_torch_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_TORCH_STATIC_CROP_CENTER_CROP_URL,
        package_name="coin-counting-rfdetr-nano-torch-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def rfdetr_nano_t4_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=RFDETR_NANO_T4_TRT_PACKAGE_URL,
        package_name="rfdetr-nano-t4-trt",
    )


@pytest.fixture(scope="module")
def rfdetr_seg_nano_t4_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=RFDETR_SEG_NANO_T4_TRT_PACKAGE_URL,
        package_name="rfdetr-seg-nano-t4-trt",
    )


@pytest.fixture(scope="module")
def yolov8n_640_t4_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_640_T4_TRT_PACKAGE_URL,
        package_name="yolov8n-640-t4-trt",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_onnx_static_bs_nonsquare_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_ONNX_STATIC_BS_NONSQUARE_LETTERBOX_URL,
        package_name="coin-counting-rfdetr-nano-onnx-static-bs-nonsquare-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_rfdetr_nano_torch_static_bs_nonsquare_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_RFDETR_NANO_TORCH_STATIC_BS_NONSQUARE_LETTERBOX_URL,
        package_name="coin-counting-rfdetr-nano-torch-static-bs-nonsquare-letterbox",
    )


@pytest.fixture(scope="module")
def og_rfdetr_base_weights() -> str:
    package_path = os.path.join(MODELS_DIR, "og-rfdetr-base")
    os.makedirs(package_path, exist_ok=True)
    model_path = os.path.join(package_path, "model.pt")
    _download_if_not_exists(file_path=model_path, url=OG_RFDETR_WEIGHTS_URL)
    return model_path


@pytest.fixture(scope="module")
def coin_counting_yolov8n_onnx_dynamic_bs_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_LETTERBOX_URL,
        package_name="coin-counting-yolov8n-onnx-dynamic-bs-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_onnx_dynamic_bs_letterbox_fused_nms_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_LETTERBOX_FUSED_NMS_URL,
        package_name="coin-counting-yolov8n-onnx-dynamic-bs-letterbox-fused-nms",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_onnx_static_bs_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_ONNX_STATIC_BS_LETTERBOX_URL,
        package_name="coin-counting-yolov8n-onnx-static-bs-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_torch_script_static_bs_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_TORCH_SCRIPT_STATIC_BS_LETTERBOX_URL,
        package_name="coin-counting-yolov8n-torchscript-static-bs-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_torch_script_static_bs_letterbox_fused_nms_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_TORCH_SCRIPT_STATIC_BS_LETTERBOX_FUSED_NMS_URL,
        package_name="coin-counting-yolov8n-torchscript-static-bs-fused-nms-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_onnx_dynamic_bs_static_crop_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_STATIC_CROP_STRETCH_URL,
        package_name="coin-counting-yolov8n-onnx-dynamic-bs-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_onnx_dynamic_bs_static_crop_stretch_nms_fused_package() -> (
    str
):
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_STATIC_CROP_STRETCH_NMS_FUSED_URL,
        package_name="coin-counting-yolov8n-onnx-dynamic-bs-static-crop-stretch-nms-fused",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_onnx_static_bs_static_crop_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL,
        package_name="coin-counting-yolov8n-onnx-static-bs-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_torch_script_dynamic_bs_static_crop_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_TORCH_SCRIPT_STATIC_BS_STATIC_CROP_STRETCH_URL,
        package_name="coin-counting-yolov8n-torchscript-static-bs-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_torch_script_static_bs_static_crop_stretch_fused_nms_package() -> (
    str
):
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_TORCH_SCRIPT_STATIC_BS_STATIC_CROP_STRETCH_NMS_FUSED_URL,
        package_name="coin-counting-yolov8n-torchscript-static-bs-static-crop-stretch-fused-nms",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_onnx_dynamic_bs_center_crop_package() -> str:
    # THIS MODEL IS KIND OF SHITTY IN TERMS OF OUTPUTS, IT'S HERE JUST TO VERIFY PRE- / POST- processing
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_CENTER_CROP_URL,
        package_name="coin-counting-yolov8n-onnx-dynamic-bs-center-crop",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_onnx_dynamic_bs_center_crop_fused_nms_package() -> str:
    # THIS MODEL IS KIND OF SHITTY IN TERMS OF OUTPUTS, IT'S HERE JUST TO VERIFY PRE- / POST- processing
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_ONNX_DYNAMIC_BS_CENTER_CROP_NMS_FUSED_URL,
        package_name="coin-counting-yolov8n-onnx-dynamic-bs-center-crop-fused-nms",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_onnx_static_bs_center_crop_package() -> str:
    # THIS MODEL IS KIND OF SHITTY IN TERMS OF OUTPUTS, IT'S HERE JUST TO VERIFY PRE- / POST- processing
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_ONNX_STATIC_BS_CENTER_CROP_URL,
        package_name="coin-counting-yolov8n-onnx-static-bs-center-crop",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_toch_script_static_bs_center_crop_package() -> str:
    # THIS MODEL IS KIND OF SHITTY IN TERMS OF OUTPUTS, IT'S HERE JUST TO VERIFY PRE- / POST- processing
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_TORCHSCRIPT_STATIC_BS_CENTER_CROP_URL,
        package_name="coin-counting-yolov8n-torchscript-static-bs-center-crop",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov8n_toch_script_static_bs_center_crop_fused_nms_package() -> str:
    # THIS MODEL IS KIND OF SHITTY IN TERMS OF OUTPUTS, IT'S HERE JUST TO VERIFY PRE- / POST- processing
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOV8N_TORCHSCRIPT_STATIC_BS_CENTER_CROP_FUSED_NMS_URL,
        package_name="coin-counting-yolov8n-torchscript-static-bs-center-fused-nms-crop",
    )


@pytest.fixture(scope="module")
def coin_counting_yolo_nas_onnx_dynamic_bs_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLO_NAS_ONNX_DYNAMIC_BS_LETTERBOX_URL,
        package_name="coin-counting-yolo-nas-dynamic-bs-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_yolo_nas_onnx_static_bs_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_LETTERBOX_URL,
        package_name="coin-counting-yolo-nas-static-bs-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_yolo_nas_onnx_static_bs_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_STATIC_CROP_LETTERBOX_URL,
        package_name="coin-counting-yolo-nas-static-bs-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_yolo_nas_onnx_static_bs_static_crop_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL,
        package_name="coin-counting-yolo-nas-static-bs-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_yolo_nas_onnx_static_bs_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_STATIC_CROP_CENTER_CROP_URL,
        package_name="coin-counting-yolo-nas-static-bs-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def coin_counting_yolo_nas_onnx_static_bs_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLO_NAS_ONNX_STATIC_BS_CENTER_CROP_URL,
        package_name="coin-counting-yolo-nas-static-bs-center-crop",
    )


@pytest.fixture(scope="module")
def coin_counting_yololite_edge_n_onnx_static_bs_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOLITE_EDGE_N_ONNX_STATIC_BS_STRETCH_URL,
        package_name="coin-counting-yololite-edge-n-onnx-static-bs-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_yololite_edge_n_onnx_dynamic_bs_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOLITE_EDGE_N_ONNX_DYNAMIC_BS_STRETCH_URL,
        package_name="coin-counting-yololite-edge-n-onnx-dynamic-bs-stretch",
    )


@pytest.fixture(scope="module")
def coin_counting_yololite_edge_n_onnx_dynamic_bs_stretch_fused_nms_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLOLITE_EDGE_N_ONNX_DYNAMIC_BS_STRETCH_FUSED_NMS_URL,
        package_name="coin-counting-yololite-edge-n-onnx-dynamic-bs-stretch-fused-nms",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_dynamic_bs_stretch() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STRETCH_URL,
        package_name="asl-yolov8n-seg-dynamic-bs-stretch",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_dynamic_bs_stretch_fused_nms() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STRETCH_FUSED_NMS_URL,
        package_name="asl-yolov8n-seg-dynamic-bs-stretch-fused-nms",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_static_bs_stretch() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_STATIC_BS_STRETCH_URL,
        package_name="asl-yolov8n-seg-static-bs-stretch",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_torchscript_seg_static_bs_stretch() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STRETCH_URL,
        package_name="asl-yolov8n-seg-torchscript-static-bs-stretch",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_torchscript_seg_static_bs_stretch_fused_nms() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STRETCH_FUSED_NMS_URL,
        package_name="asl-yolov8n-seg-torchscript-static-bs-stretch-fused-nms",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_dynamic_bs_static_crop_stretch() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_STRETCH_URL,
        package_name="asl-yolov8n-seg-dynamic-bs-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_dynamic_bs_static_crop_stretch_fused_nms() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_STRETCH_FUSED_NMS_URL,
        package_name="asl-yolov8n-seg-dynamic-bs-static-crop-stretch-fused-nms",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_static_bs_static_crop_stretch() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL,
        package_name="asl-yolov8n-seg-static-bs-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_torchscript_seg_static_bs_static_crop_stretch() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STATIC_CROP_STRETCH_URL,
        package_name="asl-yolov8n-seg-torchscript-static-bs-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_torchscript_seg_static_bs_static_crop_stretch_fused_nms() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STATIC_CROP_STRETCH_FUSED_NMS_URL,
        package_name="asl-yolov8n-seg-torchscript-static-bs-static-crop-stretch-fised-nms",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_dynamic_bs_static_crop_center_crop() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_CENTER_CROP_URL,
        package_name="asl-yolov8n-seg-dynamic-bs-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_dynamic_bs_static_crop_center_crop_fused_nms() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_CENTER_CROP_FUSED_NMS_URL,
        package_name="asl-yolov8n-seg-dynamic-bs-static-crop-center-crop-fused-nms",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_static_bs_static_crop_center_crop() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_STATIC_BS_STATIC_CROP_CENTER_CROP_URL,
        package_name="asl-yolov8n-seg-static-bs-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_torchscript_seg_static_bs_static_crop_center_crop() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STATIC_CROP_CENTER_CROP_URL,
        package_name="asl-yolov8n-seg-torchscript-static-bs-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_dynamic_bs_center_crop() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_CENTER_CROP_URL,
        package_name="asl-yolov8n-seg-dynamic-bs-center-crop",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_torchscript_seg_static_bs_center_crop() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_CENTER_CROP_URL,
        package_name="asl-yolov8n-seg-torchscript-static-bs-center-crop",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_onnx_seg_dynamic_bs_static_crop_letterbox() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_ONNX_DYNAMIC_BS_STATIC_CROP_LETTERBOX_URL,
        package_name="asl-yolov8n-seg-dynamic-bs-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def asl_yolov8n_torchscript_seg_static_bs_static_crop_letterbox() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOV8N_SEG_TORCHSCRIPT_STATIC_BS_STATIC_CROP_LETTERBOX_URL,
        package_name="asl-yolov8n-seg-torchscript-static-bs-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def balloons_deep_lab_v3_onnx_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=DEEP_LAB_V3_SEGMENTATION_ONNX_STRETCH_URL,
        package_name="balloons-deep-lab-v3-onnx-stretch",
    )


@pytest.fixture(scope="module")
def balloons_deep_lab_v3_torch_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=DEEP_LAB_V3_SEGMENTATION_TORCH_STRETCH_URL,
        package_name="balloons-deep-lab-v3-torch-stretch",
    )


@pytest.fixture(scope="module")
def balloons_deep_lab_v3_onnx_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=DEEP_LAB_V3_SEGMENTATION_ONNX_STATIC_CROP_LETTERBOX_URL,
        package_name="balloons-deep-lab-v3-onnx-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def balloons_deep_lab_v3_torch_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=DEEP_LAB_V3_SEGMENTATION_TORCH_STATIC_CROP_LETTERBOX_URL,
        package_name="balloons-deep-lab-v3-torch-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def balloons_deep_lab_v3_onnx_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=DEEP_LAB_V3_SEGMENTATION_ONNX_STATIC_CROP_CENTER_CROP_URL,
        package_name="balloons-deep-lab-v3-onnx-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def balloons_deep_lab_v3_torch_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=DEEP_LAB_V3_SEGMENTATION_TORCH_STATIC_CROP_CENTER_CROP_URL,
        package_name="balloons-deep-lab-v3-torch-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def flowers_multi_label_vit_hf_package() -> str:
    return download_model_package(
        model_package_zip_url=FLOWERS_MULTI_LABEL_VIT_HF_URL,
        package_name="flowers-multi-label-vit-hf",
    )


@pytest.fixture(scope="module")
def flowers_multi_label_vit_onnx_static_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=FLOWERS_MULTI_LABEL_VIT_ONNX_STATIC_BS_URL,
        package_name="flowers-multi-label-vit-onnx-static-bs",
    )


@pytest.fixture(scope="module")
def flowers_multi_label_vit_onnx_dynamic_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=FLOWERS_MULTI_LABEL_VIT_ONNX_DYNAMIC_BS_URL,
        package_name="flowers-multi-label-vit-onnx-dynamic-bs",
    )


@pytest.fixture(scope="module")
def flowers_multi_label_resnet_torch_package() -> str:
    return download_model_package(
        model_package_zip_url=FLOWERS_MULTI_LABEL_RES_NET_TORCH_URL,
        package_name="flowers-multi-label-resnet-torch",
    )


@pytest.fixture(scope="module")
def flowers_multi_label_resnet_onnx_static_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=FLOWERS_MULTI_LABEL_RES_NET_ONNX_STATIC_BS_URL,
        package_name="flowers-multi-label-resnet-onnx-static-bs",
    )


@pytest.fixture(scope="module")
def flowers_multi_label_resnet_onnx_dynamic_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=FLOWERS_MULTI_LABEL_RES_NET_ONNX_DYNAMIC_BS_URL,
        package_name="flowers-multi-label-resnet-onnx-dynamic-bs",
    )


@pytest.fixture(scope="module")
def vehicles_multi_class_vit_hf_package() -> str:
    return download_model_package(
        model_package_zip_url=VEHICLES_MULTI_CLASS_VIT_HF_URL,
        package_name="vehicles-multi-class-vit-hf",
    )


@pytest.fixture(scope="module")
def vehicles_multi_class_vit_onnx_static_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=VEHICLES_MULTI_CLASS_VIT_ONNX_STATIC_BS_URL,
        package_name="vehicles-multi-class-vit-onnx-static-bs",
    )


@pytest.fixture(scope="module")
def vehicles_multi_class_vit_onnx_dynamic_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=VEHICLES_MULTI_CLASS_VIT_ONNX_DYNAMIC_BS_URL,
        package_name="vehicles-multi-class-vit-onnx-dynamic-bs",
    )


@pytest.fixture(scope="module")
def vehicles_multi_class_resenet_torch_package() -> str:
    return download_model_package(
        model_package_zip_url=VEHICLES_MULTI_CLASS_RES_NET_TORCH_URL,
        package_name="vehicles-multi-class-resnet-torch",
    )


@pytest.fixture(scope="module")
def vehicles_multi_class_resenet_onnx_static_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=VEHICLES_MULTI_CLASS_RES_NET_ONNX_STATIC_BS_URL,
        package_name="vehicles-multi-class-resnet-onnx-static-bs",
    )


@pytest.fixture(scope="module")
def vehicles_multi_class_resenet_onnx_dynamic_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=VEHICLES_MULTI_CLASS_RES_NET_ONNX_DYNAMIC_BS_URL,
        package_name="vehicles-multi-class-resnet-onnx-dynamic-bs",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_static_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_STATIC_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-static-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_static_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_STATIC_STATIC_CROP_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-static-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_static_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_STATIC_STATIC_CROP_LETTERBOX_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-static-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_static_static_crop_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_STATIC_STATIC_CROP_STRETCH_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-static-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_dynamic_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_DYNAMIC_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-dynamic-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_dynamic_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_DYNAMIC_STATIC_CROP_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-dynamic-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_dynamic_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_DYNAMIC_STATIC_CROP_LETTERBOX_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-dynamic-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_dynamic_static_crop_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_DYNAMIC_STATIC_CROP_STRETCH_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-dynamic-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_dynamic_nms_fused_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_DYNAMIC_NMS_FUSED_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-dynamic-nms-fused-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_onnx_dynamic_nms_fused_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_ONNX_DYNAMIC_NMS_FUSED_STATIC_CROP_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-onnx-dynamic-nms-fused-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_torchscript_static_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_TORCHSCRIPT_STATIC_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-torchscript-static-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_torchscript_static_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_TORCHSCRIPT_STATIC_STATIC_CROP_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-torchscript-static-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_torchscript_static_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_TORCHSCRIPT_STATIC_STATIC_CROP_LETTERBOX_PACKAGE_URL,
        package_name="yolov8n-pose-torchscript-static-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_torchscript_static_static_crop_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_TORCHSCRIPT_STATIC_STATIC_CROP_STRETCH_PACKAGE_URL,
        package_name="yolov8n-pose-torchscript-static-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_torchscript_static_nms_fused_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_TORCHSCRIPT_STATIC_NMS_FUSED_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-torchscript-static-nms-fused-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8n_pose_torchscript_static_nms_fused_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_TORCHSCRIPT_STATIC_NMS_FUSED_STATIC_CROP_CENTER_CROP_PACKAGE_URL,
        package_name="yolov8n-pose-torchscript-static-nms-fused-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def yolov8_cls_static_bs_onnx_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8_CLS_ONNX_PACKAGE_URL,
        package_name="yolov8-cls-static-onnx",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov5_onnx_static_bs_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLO5_ONNX_STATIC_BS_CENTER_CROP_URL,
        package_name="coin-counting-yolov5-onnx-static-bs-letterbox",
    )


@pytest.fixture(scope="module")
def coin_counting_yolov5_onnx_dynamic_bs_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLO5_ONNX_DYNAMIC_BS_CENTER_CROP_URL,
        package_name="coin-counting-yolov5-onnx-dynamic-bs-letterbox",
    )


@pytest.fixture(scope="module")
def asl_yolov5_onnx_seg_static_bs_letterbox() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOv5_SEG_ONNX_STATIC_BS_LETTERBOX_URL,
        package_name="asl-yolov5-onnx-static-bs-letterbox",
    )


@pytest.fixture(scope="module")
def asl_yolov7_onnx_seg_static_bs_letterbox() -> str:
    return download_model_package(
        model_package_zip_url=ASL_YOLOv7_SEG_ONNX_STATIC_BS_LETTERBOX_URL,
        package_name="asl-yolov7-onnx-static-bs-letterbox",
    )


@pytest.fixture(scope="module")
def asl_yolact_onnx_seg_static_bs_letterbox() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLACT_ONNX_STATIC_BS_LETTERBOX_URL,
        package_name="asl-yolact-onnx-static-bs-letterbox",
    )


@pytest.fixture(scope="module")
def asl_yolact_onnx_seg_static_bs_stretch() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLACT_ONNX_STATIC_BS_STRETCH_URL,
        package_name="asl-yolact-onnx-static-bs-stretch",
    )


@pytest.fixture(scope="module")
def asl_yolact_onnx_seg_static_bs_static_crop_stretch() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_YOLACT_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL,
        package_name="asl-yolact-onnx-static-bs-static_crop-stretch",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_torch_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_TORCH_STRETCH_URL,
        package_name="snakes-rfdetr-seg-torch-stretch",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_onnx_static_bs_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_ONNX_STATIC_BS_STRETCH_URL,
        package_name="snakes-rfdetr-seg-onnx-static-bs-stretch",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_torch_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_TORCH_LETTERBOX_URL,
        package_name="snakes-rfdetr-seg-torch-letterbox",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_onnx_static_bs_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_ONNX_STATIC_BS_LETTERBOX_URL,
        package_name="snakes-rfdetr-seg-onnx-static-bs-letterbox",
    )


@pytest.fixture(scope="module")
def forklifts_rfdetr_obb_onnx_static_bs_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=FORKLIFTS_RFDETR_OBB_2XL_ONNX_STATIC_BS_LETTERBOX_URL,
        package_name="forklifts-rfdetr-obb-2xl-onnx-static-bs-letterbox",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_torch_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_TORCH_CENTER_CROP_URL,
        package_name="snakes-rfdetr-seg-torch-center-crop",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_onnx_static_bs_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_ONNX_STATIC_BS_CENTER_CROP_URL,
        package_name="snakes-rfdetr-seg-onnx-static-bs-center-crop",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_torch_static_crop_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_TORCH_STATIC_CROP_STRETCH_URL,
        package_name="snakes-rfdetr-seg-torch-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_onnx_static_bs_static_crop_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_ONNX_STATIC_BS_STATIC_CROP_STRETCH_URL,
        package_name="snakes-rfdetr-seg-onnx-static-bs-static-crop-stretch",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_torch_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_TORCH_STATIC_CROP_LETTERBOX_URL,
        package_name="snakes-rfdetr-seg-torch-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_onnx_static_bs_static_crop_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_ONNX_STATIC_BS_STATIC_CROP_LETTERBOX_URL,
        package_name="snakes-rfdetr-seg-onnx-static-bs-static-crop-letterbox",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_torch_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_TORCH_STATIC_CROP_CENTER_CROP_URL,
        package_name="snakes-rfdetr-seg-torch-center-static-crop-crop",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_onnx_static_bs_static_crop_center_crop_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_ONNX_STATIC_BS_STATIC_CROP_CENTER_CROP_URL,
        package_name="snakes-rfdetr-seg-onnx-static-bs-static-crop-center-crop",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_onnx_static_bs_nonsquare_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_ONNX_STATIC_BS_NONSQUARE_LETTERBOX_URL,
        package_name="snakes-rfdetr-seg-onnx-static-bs-nonsquare-letterbox",
    )


@pytest.fixture(scope="module")
def snakes_rfdetr_seg_torch_static_bs_nonsquare_letterbox_package() -> str:
    return download_model_package(
        model_package_zip_url=SNAKES_RFDETR_SEG_TORCH_STATIC_BS_NONSQUARE_LETTERBOX_URL,
        package_name="snakes-rfdetr-seg-torch-static-bs-nonsquare-letterbox",
    )


@pytest.fixture(scope="module")
def balloons_rfdetr_sem_nano_onnx_static_bs_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=BALLOONS_RFDETR_SEM_NANO_ONNX_STATIC_BS_STRETCH_URL,
        package_name="balloons-rfdetr-sem-nano-onnx-static-bs-stretch",
    )


@pytest.fixture(scope="module")
def balloons_rfdetr_sem_nano_torch_stretch_package() -> str:
    return download_model_package(
        model_package_zip_url=BALLOONS_RFDETR_SEM_NANO_TORCH_STRETCH_URL,
        package_name="balloons-rfdetr-sem-nano-torch-stretch",
    )


@pytest.fixture(scope="module")
def balloons_rfdetr_sem_nano_t4_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=BALLOONS_RFDETR_SEM_NANO_T4_TRT_URL,
        package_name="balloons-rfdetr-sem-nano-t4-trt",
    )


@pytest.fixture(scope="module")
def depth_anything_v2_small_package() -> str:
    return download_model_package(
        model_package_zip_url=DEPTH_ANYTHING_V2_SMALL_PACKAGE_URL,
        package_name="depth-anything-v2-small",
    )


@pytest.fixture(scope="module")
def depth_anything_v3_small_package() -> str:
    return download_model_package(
        model_package_zip_url=DEPTH_ANYTHING_V3_SMALL_PACKAGE_URL,
        package_name="depth-anything-v3-small",
    )


@pytest.fixture(scope="module")
def depth_anything_v3_base_package() -> str:
    return download_model_package(
        model_package_zip_url=DEPTH_ANYTHING_V3_BASE_PACKAGE_URL,
        package_name="depth-anything-v3-base",
    )


@pytest.fixture(scope="module")
def doctr_package() -> str:
    return download_model_package(
        model_package_zip_url=DOCTR_PACKAGE_URL, package_name="doctr"
    )


@pytest.fixture(scope="module")
def easy_ocr_package() -> str:
    return download_model_package(
        model_package_zip_url=EASY_OCR_PACKAGE_URL, package_name="easy-ocr"
    )


@pytest.fixture(scope="module")
def tr_ocr_package() -> str:
    return download_model_package(
        model_package_zip_url=TROCR_PACKAGE_URL, package_name="tr-ocr"
    )


@pytest.fixture(scope="module")
def l2cs_package() -> str:
    return download_model_package(
        model_package_zip_url=L2CS_PACKAGE_URL,
        package_name="l2cs",
    )


@pytest.fixture(scope="module")
def dinov3_classification_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=DINOV3_CLASSIFICATION_ONNX_STATIC_URL,
        package_name="dinov3-classification-onnx-static",
    )


@pytest.fixture(scope="module")
def dinov3_multi_label_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=DINOV3_MULTI_LABEL_ONNX_STATIC_URL,
        package_name="dinov3-multi-label-onnx-static",
    )


@pytest.fixture(scope="module")
def dinov3_classification_torch_static_package() -> str:
    return download_model_package(
        model_package_zip_url=DINOV3_CLASSIFICATION_TORCH_STATIC_URL,
        package_name="dinov3-classification-torch-static",
    )


@pytest.fixture(scope="module")
def dinov3_multi_label_torch_static_package() -> str:
    return download_model_package(
        model_package_zip_url=DINOV3_MULTI_LABEL_TORCH_STATIC_URL,
        package_name="dinov3-multi-label-torch-static",
    )


@pytest.fixture(scope="module")
def convnext_single_label_onnx_static_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=CONVNEXT_SINGLE_LABEL_ONNX_STATIC_BS_URL,
        package_name="convnext-single-label-onnx-static-bs",
    )


@pytest.fixture(scope="module")
def convnext_single_label_onnx_dynamic_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=CONVNEXT_SINGLE_LABEL_ONNX_DYNAMIC_BS_URL,
        package_name="convnext-single-label-onnx-dynamic-bs",
    )


@pytest.fixture(scope="module")
def convnext_single_label_torch_package() -> str:
    return download_model_package(
        model_package_zip_url=CONVNEXT_SINGLE_LABEL_TORCH_URL,
        package_name="convnext-single-label-torch",
    )


@pytest.fixture(scope="module")
def convnext_multi_label_onnx_static_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=CONVNEXT_MULTI_LABEL_ONNX_STATIC_BS_URL,
        package_name="convnext-multi-label-onnx-static-bs",
    )


@pytest.fixture(scope="module")
def convnext_multi_label_onnx_dynamic_bs_package() -> str:
    return download_model_package(
        model_package_zip_url=CONVNEXT_MULTI_LABEL_ONNX_DYNAMIC_BS_URL,
        package_name="convnext-multi-label-onnx-dynamic-bs",
    )


@pytest.fixture(scope="module")
def convnext_multi_label_torch_package() -> str:
    return download_model_package(
        model_package_zip_url=CONVNEXT_MULTI_LABEL_TORCH_URL,
        package_name="convnext-multi-label-torch",
    )


@pytest.fixture(scope="module")
def owlv2_package() -> str:
    return download_model_package(
        model_package_zip_url=OWLv2_PACKAGE_URL,
        package_name="owl-v2",
    )


@pytest.fixture(scope="module")
def rf_instant_model_coin_counting_package() -> str:
    return download_model_package(
        model_package_zip_url=INSTANT_MODEL_COIN_COUNTING_PACKAGE_URL,
        package_name="rf-instant-coin-counting",
    )


@pytest.fixture(scope="module")
def sam_package() -> str:
    return download_model_package(
        model_package_zip_url=SAM_PACKAGE_URL,
        package_name="sam",
    )


@pytest.fixture(scope="module")
def sam2_package() -> str:
    return download_model_package(
        model_package_zip_url=SAM2_PACKAGE_URL,
        package_name="sam2",
    )


@pytest.fixture(scope="module")
def sam2_video_package() -> str:
    """Streaming SAM2 via HuggingFace ``Sam2VideoModel``.

    Expected contents of the zip (standard HF transformers export):

    - ``config.json``
    - ``preprocessor_config.json``
    - ``model.safetensors`` (or sharded ``model-00001-of-NNNNN.safetensors``
      + ``model.safetensors.index.json``)
    - any additional processor files the published checkpoint ships.
    """
    return download_model_package(
        model_package_zip_url=SAM2_VIDEO_PACKAGE_URL,
        package_name="sam2video",
    )


@pytest.fixture(scope="module")
def yolo26n_seg_snakes_stretch_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_SEG_SNAKES_STRETCH_ONNX_STATIC_URL,
        package_name="yolo26n-seg-snakes-stretch-onnx-static",
    )


@pytest.fixture(scope="module")
def yolo26n_seg_snakes_stretch_onnx_dynamic_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_SEG_SNAKES_STRETCH_ONNX_DYNAMIC_URL,
        package_name="yolo26n-seg-snakes-stretch-onnx-dynamic",
    )


@pytest.fixture(scope="module")
def yolo26n_seg_snakes_stretch_torch_script_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_SEG_SNAKES_STRETCH_TORCH_SCRIPT_URL,
        package_name="yolo26n-seg-snakes-stretch-torch-script",
    )


@pytest.fixture(scope="module")
def yolo26n_seg_snakes_letterbox_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_SEG_SNAKES_LETTERBOX_ONNX_STATIC_URL,
        package_name="yolo26n-seg-snakes-letterbox-onnx-static",
    )


@pytest.fixture(scope="module")
def yolo26n_seg_snakes_letterbox_onnx_dynamic_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_SEG_SNAKES_LETTERBOX_ONNX_DYNAMIC_URL,
        package_name="yolo26n-seg-snakes-letterbox-onnx-dynamic",
    )


@pytest.fixture(scope="module")
def yolo26n_seg_snakes_letterbox_torch_script_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_SEG_SNAKES_LETTERBOX_TORCH_SCRIPT_URL,
        package_name="yolo26n-seg-snakes-letterbox-torch-script",
    )


@pytest.fixture(scope="module")
def yolo26n_sem_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_SEM_ONNX_STATIC_URL,
        package_name="yolo26n-sem-onnx-static",
    )


@pytest.fixture(scope="module")
def yolo26n_sem_onnx_dynamic_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_SEM_ONNX_DYNAMIC_URL,
        package_name="yolo26n-sem-onnx-dynamic",
    )


@pytest.fixture(scope="module")
def yolo26n_sem_torch_script_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_SEM_TORCH_SCRIPT_URL,
        package_name="yolo26n-sem-torch-script",
    )


@pytest.fixture(scope="module")
def yolo26n_depth_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_DEPTH_ONNX_STATIC_URL,
        package_name="yolo26n-depth-onnx-static",
    )


@pytest.fixture(scope="module")
def yolo26n_depth_onnx_dynamic_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_DEPTH_ONNX_DYNAMIC_URL,
        package_name="yolo26n-depth-onnx-dynamic",
    )


@pytest.fixture(scope="module")
def yolo26n_depth_torch_script_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_DEPTH_TORCH_SCRIPT_URL,
        package_name="yolo26n-depth-torch-script",
    )


@pytest.fixture(scope="module")
def yolo26n_pose_basketball_letterbox_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_POSE_BASKETBALL_LETTERBOX_ONNX_STATIC_URL,
        package_name="yolo26n-pose-basketball-letterbox-onnx-static",
    )


@pytest.fixture(scope="module")
def yolo26n_pose_basketball_letterbox_onnx_dynamic_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_POSE_BASKETBALL_LETTERBOX_ONNX_DYNAMIC_URL,
        package_name="yolo26n-pose-basketball-letterbox-onnx-dynamic",
    )


@pytest.fixture(scope="module")
def yolo26n_pose_basketball_letterbox_torch_script_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_POSE_BASKETBALL_LETTERBOX_TORCH_SCRIPT_URL,
        package_name="yolo26n-pose-basketball-letterbox-torch-script",
    )


@pytest.fixture(scope="module")
def yolo26n_pose_basketball_stretch_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_POSE_BASKETBALL_STRETCH_ONNX_STATIC_URL,
        package_name="yolo26n-pose-basketball-stretch-onnx-static",
    )


@pytest.fixture(scope="module")
def yolo26n_pose_basketball_stretch_onnx_dynamic_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_POSE_BASKETBALL_STRETCH_ONNX_DYNAMIC_URL,
        package_name="yolo26n-pose-basketball-stretch-onnx-dynamic",
    )


@pytest.fixture(scope="module")
def yolo26n_pose_basketball_stretch_torch_script_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_POSE_BASKETBALL_STRETCH_TORCH_SCRIPT_URL,
        package_name="yolo26n-pose-basketball-stretch-torch-script",
    )


@pytest.fixture(scope="module")
def yolo26n_object_detection_sunflowers_stretch_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_object_detection_sunflowers_STRETCH_ONNX_STATIC_URL,
        package_name="yolo26n-object-detection-sunflowers-stretch-onnx-static",
    )


@pytest.fixture(scope="module")
def yolo26n_object_detection_sunflowers_stretch_onnx_dynamic_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_object_detection_sunflowers_STRETCH_ONNX_DYNAMIC_URL,
        package_name="yolo26n-object-detection-sunflowers-stretch-onnx-dynamic",
    )


@pytest.fixture(scope="module")
def yolo26n_object_detection_sunflowers_stretch_torch_script_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_object_detection_sunflowers_STRETCH_TORCH_SCRIPT_URL,
        package_name="yolo26n-object-detection-sunflowers-stretch-torch-script",
    )


@pytest.fixture(scope="module")
def yolo26n_object_detection_sunflowers_letterbox_onnx_static_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_object_detection_sunflowers_LETTERBOX_ONNX_STATIC_URL,
        package_name="yolo26n-object-detection-sunflowers-letterbox-onnx-static",
    )


@pytest.fixture(scope="module")
def yolo26n_object_detection_sunflowers_letterbox_onnx_dynamic_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_object_detection_sunflowers_LETTERBOX_ONNX_DYNAMIC_URL,
        package_name="yolo26n-object-detection-sunflowers-letterbox-onnx-dynamic",
    )


@pytest.fixture(scope="module")
def yolo26n_object_detection_sunflowers_letterbox_torch_script_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_object_detection_sunflowers_LETTERBOX_TORCH_SCRIPT_URL,
        package_name="yolo26n-object-detection-sunflowers-letterbox-torch-script",
    )


@pytest.fixture(scope="module")
def yolov8_coin_counting_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_TRT_PACKAGE_YOLO_V8_URL,
        package_name="coin-counting-yolov8-trt",
    )


@pytest.fixture(scope="module")
def rfdetr_coin_counting_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_TRT_PACKAGE_RF_DETR_URL,
        package_name="coin-counting-rfdetr-trt",
    )


@pytest.fixture(scope="module")
def forklifts_rfdetr_obb_t4_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=FORKLIFTS_RFDETR_OBB_2XL_T4_TRT_PACKAGE_URL,
        package_name="forklifts-rfdetr-obb-2xl-t4-trt",
    )


@pytest.fixture(scope="module")
def yolo_nas_coin_counting_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_TRT_PACKAGE_YOLO_NAS_URL,
        package_name="coin-counting-yolo-nas-trt",
    )


@pytest.fixture(scope="module")
def rfdetr_seg_asl_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=ASL_TRT_PACKAGE_RFDETR_SEG_URL,
        package_name="asl-rfdetr-seg-trt",
    )


@pytest.fixture(scope="module")
def yolo26_seg_asl_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=ASL_TRT_PACKAGE_YOLO26_SEG_URL,
        package_name="asl-yolo26-seg-trt",
    )


@pytest.fixture(scope="module")
def yolo26_object_detections_coin_counting_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=COIN_COUNTING_TRT_PACKAGE_YOLO_26_URL,
        package_name="coin-counting-yolo26-trt",
    )


@pytest.fixture(scope="module")
def yolov8_seg_asl_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=ASL_TRT_PACKAGE_YOLOV8_SEG_URL,
        package_name="asl-yolov8-seg-trt",
    )


@pytest.fixture(scope="module")
def yolov8_pose_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV8N_POSE_TRT_PACKAGE_URL,
        package_name="yolov8-pose-trt",
    )


@pytest.fixture(scope="module")
def yolo26_pose_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLO26N_POSE_TRT_PACKAGE_URL,
        package_name="yolo26-pose-trt",
    )


@pytest.fixture(scope="module")
def resnet_single_label_cls_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=RESNET_SINGLE_LABEL_CLS_TRT_PACKAGE_URL,
        package_name="resnet-single-label-cls-trt",
    )


@pytest.fixture(scope="module")
def resnet_multi_label_cls_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=RESNET_MULTI_LABEL_CLS_TRT_PACKAGE_URL,
        package_name="resnet-multi-label-cls-trt",
    )


@pytest.fixture(scope="module")
def vit_single_label_cls_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=VIT_SINGLE_LABEL_CLS_TRT_PACKAGE_URL,
        package_name="vit-single-label-cls-trt",
    )


@pytest.fixture(scope="module")
def vit_multi_label_cls_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=VIT_MULTI_LABEL_CLS_TRT_PACKAGE_URL,
        package_name="vit-multi-label-cls-trt",
    )


@pytest.fixture(scope="module")
def yolov10_object_detection_trt_package() -> str:
    return download_model_package(
        model_package_zip_url=YOLOV10_TRT_PACKAGE_URL,
        package_name="yolov10-object-detection-trt",
    )


@pytest.fixture(scope="module")
def sam3_package() -> str:
    return download_model_package(
        model_package_zip_url=SAM3_PACKAGE_URL,
        package_name="sam3",
    )


PP_OCRV6_TINY_DET_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/pp-ocrv6-det-tiny.zip"
PP_OCRV6_TINY_REC_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/pp-ocrv6-rec-tiny.zip"
PP_OCRV6_SMALL_DET_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/pp-ocrv6-det-small.zip"
PP_OCRV6_SMALL_REC_PACKAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/rf-platform-models/pp-ocrv6-rec-small.zip"


@pytest.fixture(scope="module")
def pp_ocrv6_tiny_det_onnx_package() -> str:
    return download_model_package(
        model_package_zip_url=PP_OCRV6_TINY_DET_PACKAGE_URL,
        package_name="pp-ocrv6-det-tiny",
    )


@pytest.fixture(scope="module")
def pp_ocrv6_tiny_rec_onnx_package() -> str:
    return download_model_package(
        model_package_zip_url=PP_OCRV6_TINY_REC_PACKAGE_URL,
        package_name="pp-ocrv6-rec-tiny",
    )


@pytest.fixture(scope="module")
def pp_ocrv6_small_det_onnx_package() -> str:
    return download_model_package(
        model_package_zip_url=PP_OCRV6_SMALL_DET_PACKAGE_URL,
        package_name="pp-ocrv6-det-small",
    )


@pytest.fixture(scope="module")
def pp_ocrv6_small_rec_onnx_package() -> str:
    return download_model_package(
        model_package_zip_url=PP_OCRV6_SMALL_REC_PACKAGE_URL,
        package_name="pp-ocrv6-rec-small",
    )


# Stock MIT-licensed FastPlateOCR release assets, pinned by SHA-256 and renamed to
# the Roboflow package layout (weights.onnx + plate_config.yaml).
FAST_PLATE_OCR_RELEASE_URL = (
    "https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates"
)
FAST_PLATE_OCR_PLATE_CONFIG_SHA256 = (
    "0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6"
)
FAST_PLATE_OCR_WEIGHTS_SHA256 = {
    "xs": "8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44",
    "s": "384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b",
}


def _fast_plate_ocr_onnx_package(size: str) -> str:
    package_dir = Path(MODELS_DIR) / f"fast-plate-ocr-{size}-v2-global-onnx"
    files = {
        "weights.onnx": (
            f"cct_{size}_v2_global.onnx",
            FAST_PLATE_OCR_WEIGHTS_SHA256[size],
        ),
        "plate_config.yaml": (
            f"cct_{size}_v2_global_plate_config.yaml",
            FAST_PLATE_OCR_PLATE_CONFIG_SHA256,
        ),
    }
    for file_name, (release_name, expected_digest) in files.items():
        file_path = package_dir / file_name
        _download_if_not_exists(
            file_path=str(file_path),
            url=f"{FAST_PLATE_OCR_RELEASE_URL}/{release_name}",
        )
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        assert digest == expected_digest, f"Unexpected digest of {file_path}"
    return str(package_dir)


@pytest.fixture(scope="module")
def fast_plate_ocr_xs_v2_global_onnx_package() -> str:
    return _fast_plate_ocr_onnx_package(size="xs")


@pytest.fixture(scope="module")
def fast_plate_ocr_s_v2_global_onnx_package() -> str:
    return _fast_plate_ocr_onnx_package(size="s")


@pytest.fixture(autouse=True)
def cuda_memory_probe(request):
    # Per-test GPU memory telemetry for the integration suite: after each test, log
    # this process's torch allocator state and device-wide free memory to a
    # per-xdist-worker file (cuda_memory_probe_<worker>.log in the CWD). Kept
    # permanently to make GPU OOMs and memory growth attributable to specific tests.
    # Set CUDA_MEMORY_PROBE_EMPTY_CACHE=True to also flush the torch cache after
    # each test (counterfactual run - proves/disproves cache-growth attribution).
    yield
    try:
        from datetime import datetime, timezone

        import torch

        if not torch.cuda.is_available():
            return
        free, total = torch.cuda.mem_get_info()
        line = (
            f"{datetime.now(timezone.utc).isoformat()} | pid={os.getpid()} | "
            f"{request.node.nodeid} | "
            f"torch_reserved={torch.cuda.memory_reserved() >> 20}MiB | "
            f"torch_allocated={torch.cuda.memory_allocated() >> 20}MiB | "
            f"device_free={free >> 20}MiB | "
            f"device_total={total >> 20}MiB"
        )
        if os.environ.get("CUDA_MEMORY_PROBE_EMPTY_CACHE", "False").lower() == "true":
            torch.cuda.empty_cache()
        worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
        with open(f"cuda_memory_probe_{worker}.log", "a") as f:
            f.write(line + "\n")
    except Exception:
        pass
