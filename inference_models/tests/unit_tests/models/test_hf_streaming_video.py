"""Tests for the session state kept by ``HFStreamingVideoBase`` trackers.

They run the real transformers trackers at a tiny size with random weights. The
masks mean nothing, but every read of the session goes through the real code.
"""

from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pytest
import torch
from transformers import (
    Sam2ImageProcessor,
    Sam2VideoConfig,
    Sam2VideoModel,
    Sam2VideoProcessor,
    Sam2VideoVideoProcessor,
    Sam3ImageProcessor,
    Sam3TrackerVideoConfig,
    Sam3TrackerVideoModel,
    Sam3TrackerVideoProcessor,
)
from transformers.models.sam2_video.configuration_sam2_video import (
    Sam2VideoMaskDecoderConfig,
)

from inference_models.models.common.hf_streaming_video import (
    SESSION_KEY,
    HFStreamingVideoBase,
)
from inference_models.models.sam2_video.sam2_video_hf import SAM2Video
from inference_models.models.sam3_tracker_video.sam3_tracker_video_hf import (
    SAM3TrackerVideo,
)

NUM_MASKMEM = 3
MAX_OBJECT_POINTERS = 5
FRAMES = 14

_TRACKER_CONFIG = {
    "memory_attention_hidden_size": 128,
    "memory_attention_num_layers": 1,
    "memory_attention_feed_forward_hidden_size": 32,
    "memory_encoder_hidden_size": 128,
    "memory_encoder_output_channels": 64,
    "mask_downsampler_embed_dim": 128,
    "memory_fuser_num_layers": 1,
    "memory_fuser_embed_dim": 128,
    "memory_fuser_intermediate_dim": 32,
    "num_maskmem": NUM_MASKMEM,
    "max_object_pointers_in_encoder": MAX_OBJECT_POINTERS,
    "mask_decoder_config": {
        "hidden_size": 128,
        "mlp_dim": 32,
        "num_attention_heads": 2,
        "iou_head_hidden_dim": 32,
    },
}


def _make_sam3_tracker() -> SAM3TrackerVideo:
    size = 112
    config = Sam3TrackerVideoConfig(
        vision_config={
            "model_type": "sam3_vision_model",
            "fpn_hidden_size": 128,
            "backbone_config": {
                "model_type": "sam3_vit_model",
                "hidden_size": 32,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "window_size": 0,
                "global_attn_indexes": [0],
                "image_size": size,
                "pretrain_image_size": size,
            },
        },
        prompt_encoder_config={"hidden_size": 128, "image_size": size},
        image_size=size,
        **_TRACKER_CONFIG,
    )
    processor = Sam3TrackerVideoProcessor(
        image_processor=Sam3ImageProcessor(size={"height": size, "width": size}),
        video_processor=Sam2VideoVideoProcessor(),
    )
    return SAM3TrackerVideo(
        model=Sam3TrackerVideoModel(config).eval(),
        processor=processor,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


def _make_sam2_tracker() -> SAM2Video:
    size = 128
    config = Sam2VideoConfig(
        vision_config={
            "model_type": "sam2_vision_model",
            "fpn_hidden_size": 128,
            "backbone_channel_list": [64, 32, 16, 8],
            "backbone_feature_sizes": [[32, 32], [16, 16], [8, 8]],
            "backbone_config": {
                "model_type": "sam2_hiera_det_model",
                "hidden_size": 8,
                "image_size": [size, size],
                "blocks_per_stage": [1, 1, 1, 1],
                "embed_dim_per_stage": [8, 16, 32, 64],
                "num_attention_heads_per_stage": [1, 1, 1, 1],
                "window_size_per_stage": [4, 4, 4, 4],
                "global_attention_blocks": [],
            },
        },
        prompt_encoder_config={"hidden_size": 128, "image_size": size},
        image_size=size,
        memory_attention_rope_feat_sizes=[8, 8],
        **{
            **_TRACKER_CONFIG,
            # Sam2VideoConfig parses a mask decoder dict as a prompt encoder config.
            "mask_decoder_config": Sam2VideoMaskDecoderConfig(
                **_TRACKER_CONFIG["mask_decoder_config"]
            ),
        },
    )
    processor = Sam2VideoProcessor(
        image_processor=Sam2ImageProcessor(size={"height": size, "width": size}),
        video_processor=Sam2VideoVideoProcessor(),
    )
    return SAM2Video(
        model=Sam2VideoModel(config).eval(),
        processor=processor,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


@pytest.fixture(
    scope="module",
    params=[_make_sam2_tracker, _make_sam3_tracker],
    ids=["sam2", "sam3"],
)
def tracker(request) -> HFStreamingVideoBase:
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return request.param()


def _make_frames(count: int = FRAMES) -> List[np.ndarray]:
    rng = np.random.default_rng(0)
    return [
        rng.integers(0, 255, size=(48, 64, 3), dtype=np.uint8) for _ in range(count)
    ]


def _run(
    tracker: HFStreamingVideoBase, prompts: Dict[int, Dict[str, Any]]
) -> Tuple[List[torch.Tensor], List[np.ndarray], Any]:
    """Prompt on the frames in ``prompts`` and track on the others.

    Returns the raw mask logits and the binary masks of every frame, and the
    final session.
    """
    logits: List[torch.Tensor] = []
    masks_per_frame: List[np.ndarray] = []
    hook = tracker._model.register_forward_hook(
        lambda _module, _args, output: logits.append(output.pred_masks.clone())
    )
    state = None
    try:
        for index, frame in enumerate(_make_frames()):
            if index in prompts:
                masks, _ids, state = tracker.prompt(
                    image=frame, state_dict=state, **prompts[index]
                )
            else:
                masks, _ids, state = tracker.track(image=frame, state_dict=state)
            masks_per_frame.append(masks)
    finally:
        hook.remove()
    return logits, masks_per_frame, state[SESSION_KEY]


def _state_bytes(session: Any) -> int:
    """Bytes of every distinct tensor buffer the session keeps alive."""
    buffers: Dict[int, int] = {}

    def visit(value: Any) -> None:
        if torch.is_tensor(value):
            storage = value.untyped_storage()
            buffers[storage.data_ptr()] = storage.nbytes()
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(session.processed_frames)
    visit(session.output_dict_per_obj)
    return sum(buffers.values())


_POINT = {"points": [(40.0, 20.0, True)]}
_BOXES_AND_POINT = {
    "bboxes": [(4, 4, 30, 30), (20, 10, 60, 40)],
    "points": [(40.0, 20.0, True)],
}
_SCENARIOS = {
    "one_object": {0: _POINT},
    "three_objects": {0: _BOXES_AND_POINT},
    "new_session_mid_video": {0: _POINT, 8: _BOXES_AND_POINT},
    "prompt_added_to_live_session": {
        0: _BOXES_AND_POINT,
        8: {**_POINT, "clear_old_prompts": False, "frame_idx": 8},
    },
    # More prompted frames than SAM3's max_cond_frame_num (4).
    "many_prompted_frames": {
        0: _POINT,
        **{
            index: {**_POINT, "clear_old_prompts": False, "frame_idx": index}
            for index in range(1, 7)
        },
    },
}


@pytest.mark.parametrize("prompts", _SCENARIOS.values(), ids=_SCENARIOS.keys())
def test_releasing_state_does_not_change_masks(
    tracker: HFStreamingVideoBase,
    prompts: Dict[int, Dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logits, masks, session = _run(tracker, prompts)
    monkeypatch.setattr(tracker, "_release_unreachable_state", lambda session: None)
    reference_logits, reference_masks, reference_session = _run(tracker, prompts)

    assert _state_bytes(session) < _state_bytes(reference_session)
    assert len(logits) == len(reference_logits) == FRAMES
    for actual, expected in zip(logits, reference_logits):
        assert torch.equal(actual, expected)
    for actual, expected in zip(masks, reference_masks):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("prompt", [_POINT, _BOXES_AND_POINT], ids=["one", "three"])
def test_session_state_stops_growing(
    tracker: HFStreamingVideoBase, prompt: Dict[str, Any]
) -> None:
    sizes = []
    state = None
    for index, frame in enumerate(_make_frames()):
        if index == 0:
            _, _, state = tracker.prompt(image=frame, **prompt)
        else:
            _, _, state = tracker.track(image=frame, state_dict=state)
        sizes.append(_state_bytes(state[SESSION_KEY]))

    assert len(set(sizes[MAX_OBJECT_POINTERS:])) == 1


def test_session_keeps_only_the_window_the_model_config_declares(
    tracker: HFStreamingVideoBase,
) -> None:
    _, _, session = _run(tracker, {0: _POINT})

    last = FRAMES - 1
    # The next frame reads the memories of the last ``num_maskmem - 1`` frames
    # and the pointers of the last ``max_object_pointers_in_encoder - 1``.
    memory_frames = list(range(last - NUM_MASKMEM + 2, last + 1))
    pointer_frames = list(range(last - MAX_OBJECT_POINTERS + 2, last + 1))
    outputs = session.output_dict_per_obj[0]
    tracked = outputs["non_cond_frame_outputs"]
    assert sorted(tracked) == pointer_frames
    assert [f for f in tracked if "maskmem_features" in tracked[f]] == memory_frames
    assert sorted(session.frames_tracked_per_obj[0]) == pointer_frames
    # The prompted frame stays in memory for the whole session.
    assert list(outputs["cond_frame_outputs"]) == [0]
    assert "maskmem_features" in outputs["cond_frame_outputs"][0]
    # The session numbers the next frame by the number of keys.
    assert session.processed_frames == dict.fromkeys(range(FRAMES))
