"""Tests for the session state and the masks of ``HFStreamingVideoBase`` trackers.

They run the real transformers trackers at a tiny size with random weights. The
masks mean nothing, but every read of the session goes through the real code.
"""

from typing import Any, Dict, List, Tuple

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
    _drop_specks,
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


def _make_frames() -> List[np.ndarray]:
    rng = np.random.default_rng(0)
    return [
        rng.integers(0, 255, size=(48, 64, 3), dtype=np.uint8) for _ in range(FRAMES)
    ]


def _run(
    tracker: HFStreamingVideoBase, prompts: Dict[int, Dict[str, Any]]
) -> Tuple[List[torch.Tensor], List[Tuple[int, int]]]:
    """Prompt on the frames in ``prompts`` and track on the others.

    Returns the raw mask logits and the size of the session state per frame.
    """
    logits: List[torch.Tensor] = []
    state_sizes: List[Tuple[int, int]] = []
    hook = tracker._model.register_forward_hook(
        lambda _module, _args, output: logits.append(output.pred_masks.clone())
    )
    state = None
    try:
        for index, frame in enumerate(_make_frames()):
            if index in prompts:
                _, _, state = tracker.prompt(
                    image=frame, state_dict=state, **prompts[index]
                )
            else:
                _, _, state = tracker.track(image=frame, state_dict=state)
            state_sizes.append(_state_size(state[SESSION_KEY]))
    finally:
        hook.remove()
    return logits, state_sizes


def _state_size(session: Any) -> Tuple[int, int]:
    """Bytes of the tensors, and number of tracked frames, that the session keeps."""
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
    tracked_frames = sum(map(len, session.frames_tracked_per_obj.values()))
    return sum(buffers.values()), tracked_frames


_POINT = {"points": [(40.0, 20.0, True)]}
_BOXES_AND_POINT = {
    "bboxes": [(4, 4, 30, 30), (20, 10, 60, 40)],
    "points": [(40.0, 20.0, True)],
}
_SCENARIOS = {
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
    logits, state_sizes = _run(tracker, prompts)
    monkeypatch.setattr(tracker, "_release_old_frames", lambda session: None)
    reference_logits, reference_sizes = _run(tracker, prompts)

    assert state_sizes[-1] < reference_sizes[-1]
    assert len(logits) == len(reference_logits) == FRAMES
    for actual, expected in zip(logits, reference_logits):
        assert torch.equal(actual, expected)


def test_session_state_stops_growing(tracker: HFStreamingVideoBase) -> None:
    _, state_sizes = _run(tracker, {0: _BOXES_AND_POINT})

    assert len(set(state_sizes[MAX_OBJECT_POINTERS:])) == 1


@pytest.mark.parametrize("failing_call", ["prompt", "track"])
def test_state_is_released_when_mask_post_processing_fails(
    tracker: HFStreamingVideoBase,
    failing_call: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failing_frames = (6, 8)

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("post-processing failed")

    first_frame, *frames = _make_frames()
    _, _, state = tracker.prompt(image=first_frame, **_POINT)
    for index, frame in enumerate(frames, start=1):
        if index not in failing_frames:
            tracker.track(image=frame, state_dict=state)
            continue
        with monkeypatch.context() as patch:
            patch.setattr(tracker._processor, "post_process_masks", fail)
            with pytest.raises(RuntimeError, match="post-processing failed"):
                if failing_call == "track":
                    tracker.track(image=frame, state_dict=state)
                else:
                    tracker.prompt(
                        image=frame,
                        state_dict=state,
                        clear_old_prompts=False,
                        frame_idx=index,
                        **_POINT,
                    )

    session = state[SESSION_KEY]
    recent_frames = set(range(FRAMES - MAX_OBJECT_POINTERS + 1, FRAMES))
    assert not any(image is not None for image in session.processed_frames.values())
    for outputs in session.output_dict_per_obj.values():
        assert set(outputs["non_cond_frame_outputs"]) == recent_frames
    for tracked_frames in session.frames_tracked_per_obj.values():
        assert set(tracked_frames) == recent_frames


def _object_mask() -> np.ndarray:
    """A 20 x 20 object, so a part of 4 pixels is exactly 1% of it."""
    mask = np.zeros((48, 64), dtype=bool)
    mask[20:40, 30:50] = True
    return mask


def test_trackers_return_masks_without_specks(
    tracker: HFStreamingVideoBase, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_speck = _object_mask()
    with_speck[2, 0:3] = True
    monkeypatch.setattr(
        tracker._processor,
        "post_process_masks",
        lambda *_args, **_kwargs: [torch.from_numpy(with_speck)[None, None]],
    )
    first_frame, second_frame, *_ = _make_frames()

    prompted, _, state = tracker.prompt(image=first_frame, **_POINT)
    tracked, _, _ = tracker.track(image=second_frame, state_dict=state)

    assert np.array_equal(prompted, _object_mask()[None])
    assert np.array_equal(tracked, _object_mask()[None])


def test_drop_specks_measures_each_mask_against_its_own_largest_part() -> None:
    small_object = np.zeros((48, 64), dtype=bool)
    small_object[5:10, 5:10] = True
    small_object[30, 40:43] = True
    with_speck = _object_mask()
    with_speck[30, 4:7] = True
    masks = np.stack([small_object, with_speck, np.zeros((48, 64), dtype=bool)])
    original = masks.copy()

    cleaned = _drop_specks(masks)

    assert np.array_equal(cleaned[0], small_object)
    assert np.array_equal(cleaned[1], _object_mask())
    assert not cleaned[2].any()
    assert np.array_equal(masks, original)


def test_drop_specks_keeps_everything_that_is_not_a_speck() -> None:
    mask = _object_mask()
    # A part of 1% of the object, a hole, and pixels that touch it by a corner.
    mask[2, 0:4] = True
    mask[25:28, 35:38] = False
    mask[19, 29] = True
    mask[18, 28] = True
    masks = mask[None]

    assert _drop_specks(masks) is masks


@pytest.mark.parametrize(
    "shape",
    [(0, 48, 64), (0, 0, 0), (2, 0, 64), (2, 48, 0), (2, 0, 0)],
)
def test_drop_specks_accepts_masks_without_objects_or_pixels(
    shape: Tuple[int, int, int],
) -> None:
    masks = np.zeros(shape, dtype=bool)

    assert _drop_specks(masks) is masks
