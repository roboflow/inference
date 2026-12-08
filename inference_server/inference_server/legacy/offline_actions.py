"""Drive a whole-video detector across the model bridge without sharing file paths."""

import asyncio
import contextlib

import numpy as np

from inference_models.errors import ModelInputError
from inference_models.models.tridetplus.video import VideoLimitError, open_video
from inference_server import configuration
from inference_server.legacy.entities import (
    ActionRecognitionInferenceResponse,
    ActionRecognitionPrediction,
)
from inference_server.legacy.errors import LegacyHTTPError


async def classify_offline_video(
    path, *, route, api_key, bridge, options, class_filter, confidence
):
    """Encode bounded pixel batches on a worker, then classify the full sequence.

    Args:
        path: Local video downloaded by the gateway.
        route: Resolved Action Recognition model.
        api_key: Credential used by the existing model bridge.
        bridge: Connection to the worker that owns model weights.
        options: Validated package preprocessing policy.
        class_filter: Action names to include.
        confidence: User threshold or package recommendation selector.

    Returns:
        A timeline with inclusive source-frame indices.
    """

    def batches():
        limit = configuration.MAX_VIDEO_DURATION_SECONDS
        with open_video(
            path, options=options, duration_limit=limit if limit >= 0 else None
        ) as (reader, frames):
            yield from reader.batches(frames)
            yield reader

    iterator = batches()
    pending = None
    features = []
    try:
        while True:
            pending = asyncio.create_task(asyncio.to_thread(next, iterator))
            batch = await asyncio.shield(pending)
            pending = None
            if not isinstance(batch, np.ndarray):
                reader = batch
                break
            encoded = await bridge.infer_params_only(
                route, api_key, "encode_clips", {"clips": batch}
            )
            features.append(encoded)
    except VideoLimitError as error:
        raise LegacyHTTPError(413, str(error)) from error
    except ModelInputError as error:
        raise LegacyHTTPError(400, str(error)) from error
    finally:
        if pending is not None:
            while not pending.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait({pending})
            if not pending.cancelled():
                pending.exception()
        iterator.close()

    segments = []
    if features:
        segments = await bridge.infer_params_only(
            route,
            api_key,
            "localize",
            {
                "features": np.concatenate(features),
                "edges": reader.edges,
                "class_names": class_filter,
                "confidence": confidence if confidence is not None else "default",
            },
        )
    class_ids = {name: index for index, name in enumerate(route.class_names)}
    timeline = [
        ActionRecognitionPrediction(
            start_frame_idx=s.start_frame_idx,
            end_frame_idx=s.end_frame_idx,
            class_name=s.class_name,
            class_id=class_ids[s.class_name],
            confidence=s.confidence,
        )
        for s in segments
    ]
    return ActionRecognitionInferenceResponse(
        timeline=timeline,
        frame_count=reader.frame_count,
        source_fps=reader.fps,
        windows_classified=int(bool(features)),
    )
