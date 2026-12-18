"""Render the MediaPipe Hands Workflow frame pipeline on a local video."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import click
import cv2
import numpy as np
from roboflow_workflows.core_steps.models.foundation.mediapipe_hands.hands_pipeline import (
    HandsSession,
    ProviderHandModels,
    run_hands_on_frame,
)

from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)
from inference.core.managers.base import ModelManager
from inference.core.registries.roboflow import RoboflowModelRegistry
from inference.models.utils import ROBOFLOW_MODEL_TYPES
from inference_models.models.mediapipe_hands.hand_landmarks_onnx import (
    DEFAULT_HAND_PRESENCE_THRESHOLD,
    HAND_CLASS_NAMES,
    HAND_SKELETON,
)
from inference_models.models.mediapipe_hands.palm_detector_onnx import (
    DEFAULT_MAX_NUM_PALMS,
    DEFAULT_PALM_CONFIDENCE,
)


def _label(image, text, origin):
    for color, thickness in [((0, 0, 0), 4), ((255, 255, 255), 1)]:
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            thickness,
            cv2.LINE_AA,
        )


def _render(video, output, trace, *, models, max_num_hands):
    session = HandsSession()
    with av.open(str(video)) as source, av.open(str(output), "w") as dest:
        if not source.streams.video:
            raise click.ClickException("The file contains no video stream.")
        stream = source.streams.video[0]
        fps = stream.average_rate or stream.guessed_rate
        if not fps:
            raise click.ClickException("Could not determine the video frame rate.")

        encoded = dest.add_stream("libx264", rate=fps)
        encoded.pix_fmt = "yuv420p"
        encoded.codec_context.time_base = stream.time_base
        first_pts = None
        count = 0
        for count, frame in enumerate(source.decode(stream), start=1):
            # Display-matrix rotation is counterclockwise, in degrees.
            image = np.ascontiguousarray(
                np.rot90(frame.to_ndarray(format="bgr24"), k=frame.rotation // 90)
            )
            height, width = image.shape[:2]
            if count == 1:
                encoded.width = width + width % 2
                encoded.height = height + height % 2
                first_pts = frame.pts

            elapsed = (count - 1) / fps
            if first_pts is not None and frame.pts is not None:
                elapsed = (frame.pts - first_pts) * stream.time_base

            prior_regions = len(session.hands)
            hands = run_hands_on_frame(
                image,
                models=models,
                session=session,
                frame_number=count,
                hand_boxes=None,
                box_scores=None,
                max_num_hands=max_num_hands,
                confidence=DEFAULT_PALM_CONFIDENCE,
                hand_presence_threshold=DEFAULT_HAND_PRESENCE_THRESHOLD,
                image_is_mirrored=False,
            )
            frame_hands = []
            for hand in hands:
                points = hand.key_points_xy.astype(int)
                name = HAND_CLASS_NAMES[hand.class_id]
                color = (80, 240, 250) if name == "left_hand" else (240, 210, 50)
                for start, end in HAND_SKELETON:
                    cv2.line(
                        image,
                        tuple(points[start]),
                        tuple(points[end]),
                        color,
                        2,
                        cv2.LINE_AA,
                    )
                for point in points:
                    cv2.circle(image, tuple(point), 3, color, -1, cv2.LINE_AA)
                x, y = hand.xyxy[:2].astype(int)
                _label(
                    image,
                    f"{name} {hand.hand_presence:.2f}",
                    (max(0, x), max(20, y - 6)),
                )
                frame_hands.append(
                    dict(
                        handedness=name, presence=hand.hand_presence, xy=points.tolist()
                    )
                )

            _label(
                image,
                f"Frame {count}   {float(elapsed):.2f}s   Hands {len(hands)}",
                (8, 24),
            )
            trace.write(
                json.dumps(
                    dict(
                        frame=count,
                        seconds=float(elapsed),
                        prior_regions=prior_regions,
                        hands=frame_hands,
                    )
                )
                + "\n"
            )
            padded = cv2.copyMakeBorder(
                image, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE
            )
            annotated = av.VideoFrame.from_ndarray(padded, format="bgr24")
            annotated.time_base = stream.time_base
            annotated.pts = round(elapsed / stream.time_base)
            for packet in encoded.encode(annotated):
                dest.mux(packet)

        if not count:
            raise click.ClickException("Could not decode any video frames.")
        for packet in encoded.encode():
            dest.mux(packet)
    return count


@click.command()
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output", type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "--packages",
    type=click.Path(exists=True, file_okay=False, resolve_path=True, path_type=Path),
    required=True,
    help="Converter output directory containing the palm and landmark packages.",
)
@click.option(
    "--max-num-hands",
    type=click.IntRange(min=1),
    default=DEFAULT_MAX_NUM_PALMS,
    show_default=True,
)
def main(video: Path, output: Path, packages: Path, max_num_hands: int) -> None:
    """Track hands in VIDEO and save an annotated MP4 and per-frame JSONL.

    Args:
        video (Path): Local input video.
        output (Path): New MP4 output path.
        packages (Path): Directory containing the converted stage models.
        max_num_hands (int): Maximum simultaneous hands to track.
    """
    trace_path = output.with_suffix(".jsonl")
    if output.suffix.lower() != ".mp4" or output.exists() or trace_path.exists():
        raise click.ClickException("Choose a new .mp4 path with a free .jsonl sibling.")
    palm = packages / "mediapipe-palm-detector"
    landmarks = packages / "mediapipe-hand-landmarks"
    for package in (palm, landmarks):
        if not (package / "weights.onnx").is_file():
            raise click.ClickException(f"Missing converted weights in {package}")

    manager = ModelManager(model_registry=RoboflowModelRegistry(ROBOFLOW_MODEL_TYPES))
    models = ProviderHandModels(
        model_manager=ModelManagerModelsProvider(manager),
        api_key=None,
        palm_detector_model_id=str(palm),
        hand_landmarks_model_id=str(landmarks),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        movie = Path(tmp) / output.name
        trace = Path(tmp) / trace_path.name
        with trace.open("w", encoding="utf-8") as file:
            count = _render(
                video, movie, file, models=models, max_num_hands=max_num_hands
            )
        movie.replace(output)
        trace.replace(trace_path)
    click.echo(f"Wrote {count} frames to {output} and {trace_path}")


if __name__ == "__main__":
    main()
