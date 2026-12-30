import base64
import copy
import hashlib
import sys
import threading
import tracemalloc
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Tuple
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import ImageDraw
from pydantic import ValidationError
from roboflow_workflows.core_steps.common import vlm_reference_examples
from roboflow_workflows.core_steps.common.vlm_decoding.keypoint_detection import (
    resolve_keypoint_skeletons,
)
from roboflow_workflows.core_steps.common.vlm_reference_examples import (
    CROP_MAX_EDGE,
    CROP_MIN_EDGE,
    KEYPOINT_CROP_MIN_EDGE,
    MAX_REFERENCE_ANNOTATIONS,
    MAX_REFERENCE_DRAW_ITEMS,
    MAX_REFERENCE_EXAMPLES,
    REFERENCE_BOXED_INTRO,
    REFERENCE_CROPS_INTRO,
    REFERENCE_KEYPOINTS_LEGEND,
    REFERENCE_NUMBERED_INTRO,
    REFERENCE_NUMBERED_SKELETONS_INTRO,
    REFERENCE_SKELETON_CROPS_INTRO,
    REFERENCE_SKELETONS_INTRO,
    TARGET_IMAGE_INTRO,
    TARGET_ONLY_RULE,
    ReferencePartsCache,
    gemini_reference_parts_for,
    load_reference_example,
    openai_reference_parts_for,
    render_boxed_examples,
    render_example_crops,
    validate_reference_examples,
    with_reference_parts,
)
from roboflow_workflows.core_steps.models.foundation.google_gemini.v6 import (
    BlockManifest as GeminiManifest,
)
from roboflow_workflows.core_steps.models.foundation.google_gemini.v7 import (
    BlockManifest as GeminiV7Manifest,
)
from roboflow_workflows.core_steps.models.foundation.openai.v7 import (
    BlockManifest as OpenAIManifest,
)
from roboflow_workflows.core_steps.models.foundation.openai.v8 import (
    BlockManifest as OpenAIV8Manifest,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.prototypes.image_codec import (
    WorkflowsLocalImageCodec,
    reset_image_codec,
    set_image_codec,
)


class _ServerLikeCodec(WorkflowsLocalImageCodec):
    """Reads local files and serves URLs, like the server's codec with its defaults."""

    def __init__(self) -> None:
        self.url_images: List[np.ndarray] = []
        self.fetched_urls: List[str] = []
        self.local_reads: List[str] = []

    def load_image(
        self, value: Any, disable_preproc_auto_orient: bool = False
    ) -> Tuple[np.ndarray, bool]:
        path = value["value"] if isinstance(value, dict) else value
        is_file_type = isinstance(value, dict) and value.get("type") == "file"
        if is_file_type or (isinstance(value, str) and Path(path).is_file()):
            self.local_reads.append(path)
            return cv2.imread(path), True
        return super().load_image(
            value, disable_preproc_auto_orient=disable_preproc_auto_orient
        )

    def fetch_url(self, value: str, cv_imread_flags: int = cv2.IMREAD_COLOR):
        self.fetched_urls.append(value)
        return self.url_images.pop(0)

    def ensure_local_file_load_allowed(self, path: str) -> None:
        self.local_reads.append(path)


@pytest.fixture
def server_like_codec():
    codec = _ServerLikeCodec()
    reset_image_codec()
    set_image_codec(codec)
    yield codec
    reset_image_codec()


@pytest.fixture
def waiting_callers() -> Iterator[threading.Semaphore]:
    """Released once by every caller that starts waiting for a build in progress."""
    waiting = threading.Semaphore(0)
    wait = vlm_reference_examples._PendingBuild.wait

    def counted_wait(pending: Any, **kwargs: Any) -> List[dict]:
        waiting.release()
        return wait(pending, **kwargs)

    with patch.object(vlm_reference_examples._PendingBuild, "wait", new=counted_wait):
        yield waiting


def _recording_build(text: str, builds: List[str]) -> Callable[[], List[dict]]:
    def build() -> List[dict]:
        builds.append(text)
        return [{"text": text}]

    return build


def _image_base64(
    width: int, height: int, color: Tuple[int, int, int] = (255, 255, 255)
) -> str:
    image = np.full((height, width, 3), color, dtype=np.uint8)
    _, encoded = cv2.imencode(".png", image)
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _example(
    width: int = 200,
    height: int = 100,
    annotations: Optional[List[dict]] = None,
    color: Tuple[int, int, int] = (255, 255, 255),
) -> dict:
    return {
        "image": {"type": "base64", "value": _image_base64(width, height, color)},
        "annotations": (
            annotations
            if annotations is not None
            else [{"x": 50, "y": 50, "width": 40, "height": 20, "class": "cat"}]
        ),
    }


def _decode(data: str) -> np.ndarray:
    return cv2.imdecode(
        np.frombuffer(base64.b64decode(data), dtype=np.uint8), cv2.IMREAD_COLOR
    )


@pytest.mark.parametrize("value", [None, []])
def test_validate_reference_examples_treats_missing_examples_as_none(value) -> None:
    # when
    result = validate_reference_examples(
        value, task_type="object-detection", labels=["cat"]
    )

    # then
    assert result == []


def test_validate_reference_examples_reads_a_whole_roboflow_prediction() -> None:
    # given
    prediction = {
        "x": 50,
        "y": 50,
        "width": 40,
        "height": 20,
        "class": "cat",
        "class_id": 0,
        "confidence": 0.9,
        "detection_id": "first",
        "points": [{"x": 30, "y": 40}, {"x": 70, "y": 40}, {"x": 50, "y": 60}],
    }

    # when
    result = validate_reference_examples(
        [_example(annotations=[prediction])],
        task_type="object-detection",
        labels=["cat"],
    )

    # then
    assert len(result) == 1
    box = result[0].annotations[0]
    assert (box.x, box.y, box.width, box.height, box.class_name) == (
        50,
        50,
        40,
        20,
        "cat",
    )


def test_validate_reference_examples_rejects_more_than_ten_examples() -> None:
    with pytest.raises(ValueError, match="at most 10 examples, got 11"):
        validate_reference_examples(
            [_example()] * 11, task_type="object-detection", labels=["cat"]
        )


@pytest.mark.parametrize(
    "task_type, annotations",
    [
        ("classification", [{"class": "cat"}]),
        ("multi-label-classification", [{"class": "cat"}, {"class": "dog"}]),
        (
            "instance-segmentation",
            [
                {
                    "class": "cat",
                    "points": [
                        {"x": 30, "y": 40},
                        {"x": 70, "y": 40},
                        {"x": 50, "y": 60},
                    ],
                }
            ],
        ),
        (
            "instance-segmentation",
            [{"class": "cat", "rle_mask": {"size": [100, 200], "counts": "abc"}}],
        ),
    ],
)
def test_validate_reference_examples_rejects_other_tasks(
    task_type, annotations
) -> None:
    with pytest.raises(ValueError, match="only supported for the object-detection"):
        validate_reference_examples(
            [_example(annotations=annotations)],
            task_type=task_type,
            labels=["cat", "dog"],
        )


def test_validate_reference_examples_rejects_labels_the_block_does_not_have() -> None:
    with pytest.raises(ValueError, match=r"does not have: \['cat'\]"):
        validate_reference_examples(
            [_example()], task_type="object-detection", labels=["dog"]
        )


def test_validate_reference_examples_skips_the_label_check_for_unknown_labels() -> None:
    # when
    result = validate_reference_examples(
        [_example()], task_type="object-detection", labels=None
    )

    # then
    assert len(result) == 1


def test_validate_reference_examples_names_the_malformed_field() -> None:
    # given
    example = _example(annotations=[{"x": 50, "y": 50, "height": 20, "class": "cat"}])

    # when
    with pytest.raises(ValueError) as error:
        validate_reference_examples(
            [example], task_type="object-detection", labels=["cat"]
        )

    # then
    assert "reference_examples[0]" in str(error.value)
    assert "annotations.0.width" in str(error.value)


@pytest.mark.parametrize(
    "field, value",
    [
        ("image", "$inputs.reference_image"),
        ("image", "$steps.crop.crops"),
        ("image", {"type": "url", "value": "$inputs.reference_url"}),
        ("annotations", "$steps.detector.predictions"),
    ],
)
def test_validate_reference_examples_refuses_selectors_inside_an_example(
    field, value
) -> None:
    with pytest.raises(ValueError, match="selectors are not resolved inside"):
        validate_reference_examples(
            [{**_example(), field: value}],
            task_type="object-detection",
            labels=["cat"],
        )


# The versions that shipped in `roboflow-workflows` 0.5.0 and older ones that
# read reference examples. Workflows pin them, so their parser stays as it was.
SHIPPED_MANIFESTS = [
    (GeminiManifest, "roboflow_core/google_gemini@v6"),
    (GeminiV7Manifest, "roboflow_core/google_gemini@v7"),
    (OpenAIManifest, "roboflow_core/open_ai@v7"),
    (OpenAIV8Manifest, "roboflow_core/open_ai@v8"),
]


@pytest.mark.parametrize("manifest, block_type", SHIPPED_MANIFESTS)
def test_manifest_schema_describes_the_examples_and_their_limit(
    manifest, block_type
) -> None:
    # when
    schema = manifest.model_json_schema()

    # then
    options = schema["properties"]["reference_examples"]["anyOf"]
    literal = next(option for option in options if option.get("type") == "array")
    assert literal["items"] == {"$ref": "#/$defs/ReferenceExample"}
    assert literal["maxItems"] == MAX_REFERENCE_EXAMPLES
    example = schema["$defs"]["ReferenceExample"]
    assert sorted(example["required"]) == ["annotations", "image"]
    annotation = schema["$defs"]["ReferenceAnnotation"]
    assert sorted(annotation["required"]) == ["class", "height", "width", "x", "y"]
    assert "obb" not in annotation["properties"]
    assert "anyOf" not in annotation


FOUR_CORNER_OBBS = [
    [[40, 40], [60, 40], [60, 60], [40, 60]],
    [40, 40, 60, 40, 60, 60, 40, 60],
]


@pytest.mark.parametrize("obb", FOUR_CORNER_OBBS)
@pytest.mark.parametrize("manifest, block_type", SHIPPED_MANIFESTS)
def test_shipped_manifests_use_the_horizontal_box_of_an_annotation_with_an_extra_obb(
    manifest, block_type, obb
) -> None:
    # given: `obb` is the native box of a newer version here, and four corners in
    # this workflow. A pinned block never read it, so it is still ignored.
    annotation = {"x": 50, "y": 50, "width": 40, "height": 20, "class": "cat"}

    # when
    result = manifest.model_validate(
        {
            "type": block_type,
            "name": "vlm",
            "images": "$inputs.image",
            "task_type": "object-detection",
            "classes": ["cat"],
            "reference_examples": [_example(annotations=[{**annotation, "obb": obb}])],
        }
    )

    # then
    (parsed,) = result.reference_examples[0].annotations
    assert (parsed.x, parsed.y, parsed.width, parsed.height) == (50, 50, 40, 20)
    assert parsed.class_name == "cat"
    assert not hasattr(parsed, "obb")


@pytest.mark.parametrize("obb", FOUR_CORNER_OBBS)
def test_validate_reference_examples_ignores_an_extra_obb_by_default(obb) -> None:
    # given
    annotation = {"x": 50, "y": 50, "width": 40, "height": 20, "class": "cat"}

    # when
    result = validate_reference_examples(
        [_example(annotations=[{**annotation, "obb": obb}])],
        task_type="object-detection",
        labels=["cat"],
    )

    # then
    (parsed,) = result[0].annotations
    assert (parsed.x, parsed.y, parsed.width, parsed.height) == (50, 50, 40, 20)
    assert not hasattr(parsed, "obb")


def test_validate_reference_examples_does_not_read_oriented_examples_by_default() -> (
    None
):
    # given: a block version that does not run oriented object detection
    example = _example(annotations=[{"class": "cat", "obb": [100, 50, 60, 20, 0.5]}])

    # when
    with pytest.raises(ValueError) as error:
        validate_reference_examples(
            [example], task_type="oriented-object-detection", labels=["cat"]
        )

    # then
    assert "only supported for the object-detection and keypoint-detection" in str(
        error.value
    )


@pytest.mark.parametrize(
    "manifest, block_type",
    [
        (GeminiManifest, "roboflow_core/google_gemini@v6"),
        (OpenAIManifest, "roboflow_core/open_ai@v7"),
    ],
)
def test_manifest_rejects_more_literal_examples_than_the_limit(
    manifest, block_type
) -> None:
    with pytest.raises(ValidationError, match="at most 10 items"):
        manifest.model_validate(
            {
                "type": block_type,
                "name": "vlm",
                "images": "$inputs.image",
                "task_type": "object-detection",
                "classes": ["cat"],
                "reference_examples": [_example()] * (MAX_REFERENCE_EXAMPLES + 1),
            }
        )


def test_load_reference_example_clips_boxes_to_the_image() -> None:
    # given
    examples = validate_reference_examples(
        [
            _example(
                annotations=[
                    {"x": 190, "y": 10, "width": 40, "height": 40, "class": "cat"}
                ]
            )
        ],
        task_type="object-detection",
        labels=["cat"],
    )

    # when
    loaded = load_reference_example(examples[0], index=0)

    # then
    assert loaded.image.shape == (100, 200, 3)
    assert loaded.boxes == (("cat", 170.0, 0.0, 200.0, 30.0),)


def test_load_reference_example_rejects_a_box_outside_its_image() -> None:
    # given
    examples = validate_reference_examples(
        [
            _example(
                annotations=[
                    {"x": 500, "y": 50, "width": 40, "height": 20, "class": "cat"}
                ]
            )
        ],
        task_type="object-detection",
        labels=["cat"],
    )

    # when / then
    with pytest.raises(ValueError, match="outside its 200x100 image"):
        load_reference_example(examples[0], index=0)


@pytest.mark.parametrize(
    "as_image",
    [lambda path: path, lambda path: {"type": "file", "value": path}],
    ids=["bare path", "file dict"],
)
def test_load_reference_example_never_reads_a_local_file(
    server_like_codec: _ServerLikeCodec, tmp_path: Path, as_image
) -> None:
    # given
    path = tmp_path / "server-file.png"
    cv2.imwrite(str(path), np.full((100, 200, 3), 255, dtype=np.uint8))
    examples = validate_reference_examples(
        [{**_example(), "image": as_image(str(path))}],
        task_type="object-detection",
        labels=["cat"],
    )

    # when / then
    with pytest.raises(RuntimeInputError, match=r"reference_examples\[0\]\.image"):
        load_reference_example(examples[0], index=0)
    assert server_like_codec.local_reads == []


def test_load_reference_example_fetches_urls_through_the_codec(
    server_like_codec: _ServerLikeCodec,
) -> None:
    # given
    server_like_codec.url_images = [np.full((100, 200, 3), 7, dtype=np.uint8)]
    url = "https://example.com/labeled.jpg"
    examples = validate_reference_examples(
        [{**_example(), "image": {"type": "url", "value": url}}],
        task_type="object-detection",
        labels=["cat"],
    )

    # when
    loaded = load_reference_example(examples[0], index=0)

    # then
    assert server_like_codec.fetched_urls == [url]
    assert loaded.image[0, 0].tolist() == [7, 7, 7]


@pytest.mark.parametrize("render", [render_boxed_examples, render_example_crops])
def test_rendering_releases_each_example_image_before_the_next_one_loads(
    server_like_codec: _ServerLikeCodec, render
) -> None:
    # given
    url = {"type": "url", "value": "https://example.com/labeled.jpg"}
    examples = validate_reference_examples(
        [{**_example(), "image": url}] * 3,
        task_type="object-detection",
        labels=["cat"],
    )
    fetched_images = []
    alive_at_each_fetch = []

    def fetch_url(value: str, cv_imread_flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
        alive_at_each_fetch.append(sum(image() is not None for image in fetched_images))
        image = np.full((100, 200, 3), 255, dtype=np.uint8)
        fetched_images.append(weakref.ref(image))
        return image

    # when
    with patch.object(server_like_codec, "fetch_url", new=fetch_url):
        render(examples, labels=["cat"])

    # then
    assert alive_at_each_fetch == [0, 0, 0]


def test_render_example_crops_keeps_the_largest_boxes_in_label_order() -> None:
    # given
    boxes = [
        {"x": 30, "y": 30, "width": 10, "height": 10, "class": "cat"},
        {"x": 100, "y": 50, "width": 60, "height": 40, "class": "cat"},
        {"x": 150, "y": 50, "width": 30, "height": 30, "class": "cat"},
        {"x": 50, "y": 70, "width": 20, "height": 20, "class": "cat"},
        {"x": 180, "y": 20, "width": 20, "height": 10, "class": "dog"},
    ]
    examples = validate_reference_examples(
        [_example(annotations=boxes)],
        task_type="object-detection",
        labels=["dog", "cat", "bird"],
    )

    # when
    groups = render_example_crops(examples, labels=["dog", "cat", "bird"])

    # then
    assert [label for label, _ in groups] == ["dog", "cat"]
    cat_crops = [_decode(crop) for crop in groups[1][1]]
    assert len(cat_crops) == 3
    # The 60x40 box with its margin is the widest crop, upscaled to the minimum edge.
    assert cat_crops[0].shape[1] == CROP_MIN_EDGE
    for crop in cat_crops:
        assert CROP_MIN_EDGE <= max(crop.shape[:2]) <= CROP_MAX_EDGE


@pytest.mark.parametrize("labels", [["cat"], ["dog", "cat"]])
@pytest.mark.parametrize("equal_area", [False, True], ids=["increasing", "equal"])
def test_render_example_crops_encodes_only_three_boxes_per_label_per_image(
    labels: List[str], equal_area: bool
) -> None:
    # given
    pixels = np.random.default_rng(0).integers(
        0, 256, size=(100, 200, 3), dtype=np.uint8
    )
    _, encoded = cv2.imencode(".png", pixels)
    image = {"type": "base64", "value": base64.b64encode(encoded).decode("ascii")}
    boxes = [
        {
            "class": label,
            "x": 60 + index % 80,
            "y": 50,
            "width": 20 if equal_area else 20 + index / 10,
            "height": 20,
        }
        for index in range(1000)
        for label in reversed(labels)
    ]
    selected = []
    for label in labels:
        label_boxes = [box for box in boxes if box["class"] == label]
        selected.extend(label_boxes[:3] if equal_area else label_boxes[-3:][::-1])

    examples = validate_reference_examples(
        [{"image": image, "annotations": boxes}],
        task_type="object-detection",
        labels=labels,
    )
    expected_examples = validate_reference_examples(
        [{"image": image, "annotations": selected}],
        task_type="object-detection",
        labels=labels,
    )
    expected = render_example_crops(expected_examples, labels=labels)

    # when
    with patch.object(
        vlm_reference_examples,
        "_crop_base64",
        wraps=vlm_reference_examples._crop_base64,
    ) as encode_crop:
        groups = render_example_crops(examples, labels=labels)

    # then
    assert groups == expected
    assert encode_crop.call_count == 3 * len(labels)


def test_render_example_crops_keeps_the_largest_boxes_across_examples() -> None:
    # given
    examples = validate_reference_examples(
        [
            _example(
                annotations=[
                    {"x": 30, "y": 30, "width": 40, "height": 40, "class": "cat"},
                    {"x": 120, "y": 50, "width": 20, "height": 20, "class": "cat"},
                ],
                color=(10, 10, 10),
            ),
            _example(
                annotations=[
                    {"x": 50, "y": 50, "width": 40, "height": 40, "class": "cat"}
                ],
                color=(100, 100, 100),
            ),
            _example(
                annotations=[
                    {"x": 50, "y": 50, "width": 30, "height": 30, "class": "cat"},
                    {"x": 130, "y": 50, "width": 50, "height": 50, "class": "cat"},
                ],
                color=(200, 200, 200),
            ),
        ],
        task_type="object-detection",
        labels=["cat"],
    )

    # when
    groups = render_example_crops(examples, labels=["cat"])

    # then
    # The 50x50 box of the last example, then both 40x40 boxes in the order given.
    shades = [int(_decode(crop)[0, 0, 0]) for crop in groups[0][1]]
    assert len(shades) == 3
    for shade, expected in zip(shades, [200, 10, 100]):
        assert abs(shade - expected) < 8


def test_render_boxed_examples_downscales_and_draws_in_the_label_color() -> None:
    # given
    examples = validate_reference_examples(
        [
            _example(
                width=2048,
                height=1024,
                annotations=[
                    {
                        "x": 1024,
                        "y": 512,
                        "width": 800,
                        "height": 400,
                        "class": "dog",
                    }
                ],
            )
        ],
        task_type="object-detection",
        labels=["cat", "dog"],
    )

    # when
    rendered = render_boxed_examples(examples, labels=["cat", "dog"])

    # then
    image = _decode(rendered[0])
    assert image.shape == (512, 1024, 3)
    # The second label takes the second color, green (60, 180, 75) in RGB; the
    # right edge of the box sits at x = 1424 / 2 in the downscaled image.
    blue, green, red = (int(v) for v in image[256, 711])
    assert green > 150 and red < 110 and blue < 110
    assert min(int(v) for v in image[256, 512]) >= 250


def test_gemini_reference_parts_number_the_boxed_images() -> None:
    # when
    parts = gemini_reference_parts_for([_example(), _example()], labels=["cat"])

    # then
    assert parts[0] == {"text": REFERENCE_BOXED_INTRO}
    assert parts[1] == {"text": "Reference image 1:"}
    assert parts[2]["inline_data"]["mime_type"] == "image/jpeg"
    assert parts[3] == {"text": "Reference image 2:"}
    assert len(parts) == 5


def test_gemini_reference_parts_number_the_labels_when_one_is_outside_ascii() -> None:
    # given
    boxes = [
        {"x": 30, "y": 50, "width": 30, "height": 20, "class": "猫"},
        {"x": 100, "y": 50, "width": 30, "height": 20, "class": "狗"},
        {"x": 170, "y": 50, "width": 30, "height": 20, "class": "cat"},
    ]

    # when
    with patch.object(
        ImageDraw.ImageDraw,
        "text",
        autospec=True,
        side_effect=ImageDraw.ImageDraw.text,
    ) as draw_text:
        parts = gemini_reference_parts_for(
            [_example(annotations=boxes)], labels=["cat", "猫", "鸟", "狗"]
        )

    # then
    assert parts[0] == {
        "text": f'{REFERENCE_NUMBERED_INTRO}\n1: "cat"\n2: "猫"\n4: "狗"'
    }
    assert [call.args[2] for call in draw_text.call_args_list] == ["2", "4", "1"]


def test_openai_reference_parts_group_crops_by_label() -> None:
    # given
    boxes = [
        {"x": 50, "y": 50, "width": 40, "height": 20, "class": "cat"},
        {"x": 150, "y": 50, "width": 40, "height": 20, "class": "dog"},
    ]

    # when
    parts = openai_reference_parts_for(
        [_example(annotations=boxes)], labels=["cat", "dog"]
    )

    # then
    assert parts[0] == {"type": "input_text", "text": REFERENCE_CROPS_INTRO}
    assert parts[1] == {"type": "input_text", "text": 'Examples of "cat":'}
    assert parts[2]["type"] == "input_image"
    assert parts[2]["image_url"].startswith("data:image/jpeg;base64,")
    assert parts[3] == {"type": "input_text", "text": 'Examples of "dog":'}
    assert len(parts) == 5


@pytest.mark.parametrize(
    "parts_for", [gemini_reference_parts_for, openai_reference_parts_for]
)
def test_reference_parts_are_built_once_for_the_same_examples(parts_for) -> None:
    # given
    examples = [_example()]
    cache = ReferencePartsCache()

    # when
    with patch.object(
        vlm_reference_examples,
        "load_image",
        side_effect=vlm_reference_examples.load_image,
    ) as load_image:
        first = parts_for(examples, labels=["cat"], cache=cache)
        second = parts_for(examples, labels=["cat"], cache=cache)

    # then
    assert first == second
    assert load_image.call_count == 1


def test_reference_parts_are_built_again_for_other_labels_or_examples() -> None:
    # given
    cache = ReferencePartsCache()
    other_labels = ["dog", "cat"]
    other_example = _example(width=300)

    # when
    with patch.object(
        vlm_reference_examples,
        "load_image",
        side_effect=vlm_reference_examples.load_image,
    ) as load_image:
        gemini_reference_parts_for([_example()], labels=["cat"], cache=cache)
        gemini_reference_parts_for([_example()], labels=other_labels, cache=cache)
        gemini_reference_parts_for([other_example], labels=["cat"], cache=cache)

    # then
    assert load_image.call_count == 3


def test_reference_parts_load_on_every_call_without_a_cache() -> None:
    # when
    with patch.object(
        vlm_reference_examples,
        "load_image",
        side_effect=vlm_reference_examples.load_image,
    ) as load_image:
        gemini_reference_parts_for([_example()], labels=["cat"])
        gemini_reference_parts_for([_example()], labels=["cat"])

    # then
    assert load_image.call_count == 2


@pytest.mark.parametrize(
    "parts_for", [gemini_reference_parts_for, openai_reference_parts_for]
)
@pytest.mark.parametrize("as_dict", [False, True])
def test_large_inline_cache_reuses_equal_content_and_observes_mutation(
    parts_for, as_dict
):
    rng = np.random.default_rng(3363)
    pixels = rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)
    payloads = []
    for image in [pixels, 255 - pixels]:
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        payloads.append(base64.b64encode(encoded).decode())
    assert all(len(payload) > 64 * 1024 for payload in payloads)
    example = _example()
    example["image"] = (
        {"type": "base64", "value": payloads[0]} if as_dict else payloads[0]
    )
    original = copy.deepcopy(example)
    cache = ReferencePartsCache()

    with patch.object(
        vlm_reference_examples, "load_reference_example", wraps=load_reference_example
    ) as load:
        first = parts_for([example], labels=["cat"], cache=cache)
        assert example == original
        equal_payload = payloads[0].encode().decode()
        assert equal_payload is not payloads[0]
        example["image"] = (
            {"value": equal_payload, "type": "base64"} if as_dict else equal_payload
        )
        assert parts_for([example], labels=["cat"], cache=cache) is first
        assert load.call_count == 1
        if as_dict:
            example["image"]["value"] = payloads[1]
        else:
            example["image"] = payloads[1]
        second = parts_for([example], labels=["cat"], cache=cache)
        assert second != first
        assert load.call_count == 2


@pytest.mark.parametrize("length", [65535, 65536, 65537, 131073])
@pytest.mark.parametrize("character", ["A", "é", "😀", "\ud800", '"', "\\"])
def test_inline_cache_key_checks_every_chunk_and_unicode_character(length, character):
    payload = character * length
    example = {**_example(), "image": {"type": "base64", "value": payload}}
    key = vlm_reference_examples._cache_key(
        [example], labels=["cat"], rendering="gemini"
    )
    for position in {0, min(65535, length - 1), min(65536, length - 1), length - 1}:
        example["image"]["value"] = payload[:position] + "B" + payload[position + 1 :]
        changed = vlm_reference_examples._cache_key(
            [example], labels=["cat"], rendering="gemini"
        )
        assert changed != key


def test_large_inline_cache_key_preserves_metadata_order_and_provider():
    examples = [
        {**_example(), "image": {"type": "base64", "value": "A" * 131073}},
        _example(),
    ]
    labels = ["cat", "dog"]

    def key(value=examples, names=labels, provider="gemini"):
        return vlm_reference_examples._cache_key(
            value, labels=names, rendering=provider
        )

    original = copy.deepcopy(examples)
    expected = key()
    assert examples == original
    assert key(list(reversed(examples))) != expected
    assert key(names=list(reversed(labels))) != expected
    assert key(provider="openai") != expected
    for field, replacement in [
        ("x", 51),
        ("y", 51),
        ("width", 41),
        ("height", 21),
        ("class", "dog"),
    ]:
        changed = copy.deepcopy(examples)
        changed[0]["annotations"][0][field] = replacement
        assert key(changed) != expected
    for field, replacement in [("type", "url"), ("extra", "retained metadata")]:
        changed = copy.deepcopy(examples)
        changed[0]["image"][field] = replacement
        assert key(changed) != expected
    changed = copy.deepcopy(examples)
    changed[0]["extra"] = "caller metadata"
    assert key(changed) != expected
    changed[0]["annotations"].append({**changed[0]["annotations"][0], "class": "dog"})
    before_reorder = key(changed)
    changed[0]["annotations"].reverse()
    assert key(changed) != before_reorder
    reordered = [{name: item[name] for name in reversed(item)} for item in examples]
    assert key(reordered) == expected
    model = vlm_reference_examples.ReferenceExample.model_validate(examples[0])
    assert key([model]) == key([model.model_dump(by_alias=True)])


@pytest.mark.parametrize("as_dict", [False, True])
def test_large_inline_cache_key_cannot_be_forged_with_a_digest_or_placeholder(as_dict):
    payload = "A" * 131073
    fingerprint = hashlib.sha256(payload.encode()).hexdigest()
    image = {"type": "base64", "value": payload} if as_dict else payload
    example = {**_example(), "image": image}
    key = vlm_reference_examples._cache_key(
        [example], labels=["cat"], rendering="gemini"
    )
    cache = ReferencePartsCache()
    cache.get_or_build(key, build=lambda: [{"text": "valid cached result"}])
    for placeholder in [None, fingerprint, [fingerprint], {"sha256": fingerprint}]:
        forged = {"type": "base64", "value": placeholder} if as_dict else placeholder
        candidate = vlm_reference_examples._cache_key(
            [{**example, "image": forged}], labels=["cat"], rendering="gemini"
        )
        assert candidate != key
        assert cache.get_or_build(
            candidate, build=lambda: [{"text": "cache miss"}]
        ) == [{"text": "cache miss"}]


def test_large_inline_cache_key_still_bypasses_mutable_in_memory_images():
    examples = [
        {**_example(), "image": "A" * 131073},
        {
            **_example(),
            "image": {"type": "numpy", "value": np.zeros((20, 20, 3), dtype=np.uint8)},
        },
    ]
    assert (
        vlm_reference_examples._cache_key(examples, labels=["cat"], rendering="gemini")
        is None
    )


@pytest.mark.parametrize("count", [1, 10])
def test_large_inline_warm_lookup_has_bounded_temporary_memory(count):
    # Isolate key construction from image decoding. Inputs and retained parts
    # exist before tracing; the baseline allocates 8-80 MiB for this lookup.
    examples = [
        {**_example(), "image": {"type": "base64", "value": "A" * (4 * 1024 * 1024)}}
        for _ in range(count)
    ]
    cache = ReferencePartsCache()
    builds = []

    def render(parsed):
        builds.append(len(parsed))
        return [{"text": "rendered"}]

    def run():
        return vlm_reference_examples._reference_parts(
            examples, labels=["cat"], rendering="gemini", cache=cache, render=render
        )

    first = run()
    tracemalloc.start()
    try:
        second = run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert second is first
    assert builds == [count]
    assert peak < 1024 * 1024


def test_reference_parts_cache_keeps_nothing_from_a_failed_build(
    server_like_codec: _ServerLikeCodec,
) -> None:
    # given
    url = {"type": "url", "value": "https://example.com/labeled.jpg"}
    examples = [{**_example(), "image": url}]
    cache = ReferencePartsCache()
    server_like_codec.url_images = [np.full((100, 200, 3), 7, dtype=np.uint8)]

    # when
    with patch.object(
        server_like_codec, "fetch_url", side_effect=OSError("connection reset")
    ):
        with pytest.raises(RuntimeInputError, match="connection reset"):
            gemini_reference_parts_for(examples, labels=["cat"], cache=cache)
    parts = gemini_reference_parts_for(examples, labels=["cat"], cache=cache)

    # then
    assert parts[0] == {"text": REFERENCE_BOXED_INTRO}
    assert server_like_codec.fetched_urls == [url["value"]]


def test_reference_parts_see_the_image_a_url_serves_once_they_expire(
    server_like_codec: _ServerLikeCodec,
) -> None:
    # given
    url = {"type": "url", "value": "https://example.com/labeled.jpg"}
    examples = [{**_example(), "image": url}]
    server_like_codec.url_images = [
        np.full((100, 200, 3), 30, dtype=np.uint8),
        np.full((100, 200, 3), 220, dtype=np.uint8),
    ]
    now = [0.0]
    cache = ReferencePartsCache(ttl_seconds=60, clock=lambda: now[0])

    # when
    first = gemini_reference_parts_for(examples, labels=["cat"], cache=cache)
    now[0] = 59.0
    before_expiry = gemini_reference_parts_for(examples, labels=["cat"], cache=cache)
    now[0] = 60.0
    after_expiry = gemini_reference_parts_for(examples, labels=["cat"], cache=cache)

    # then
    assert before_expiry == first
    assert len(server_like_codec.fetched_urls) == 2
    corner = (2, 2)
    assert abs(int(_decode(first[2]["inline_data"]["data"])[corner][0]) - 30) < 8
    assert (
        abs(int(_decode(after_expiry[2]["inline_data"]["data"])[corner][0]) - 220) < 8
    )


def test_reference_parts_stay_cached_for_several_example_sets() -> None:
    # given
    cache = ReferencePartsCache()
    first_set, second_set = [_example()], [_example(width=300)]

    # when
    with patch.object(
        vlm_reference_examples,
        "load_image",
        side_effect=vlm_reference_examples.load_image,
    ) as load_image:
        for examples in (first_set, second_set, first_set, second_set):
            gemini_reference_parts_for(examples, labels=["cat"], cache=cache)

    # then
    assert load_image.call_count == 2


def test_gemini_and_openai_parts_of_the_same_examples_are_cached_apart() -> None:
    # given
    cache = ReferencePartsCache()

    # when
    gemini = gemini_reference_parts_for([_example()], labels=["cat"], cache=cache)
    openai = openai_reference_parts_for([_example()], labels=["cat"], cache=cache)

    # then
    assert gemini[0] == {"text": REFERENCE_BOXED_INTRO}
    assert openai[0] == {"type": "input_text", "text": REFERENCE_CROPS_INTRO}


def test_reference_parts_cache_drops_the_least_recently_used_entry_first() -> None:
    # given
    cache = ReferencePartsCache(max_entries=2)
    builds: List[str] = []

    # when
    for key in ["a", "b", "a", "c", "a", "b"]:
        cache.get_or_build(key, build=_recording_build(key, builds))

    # then
    assert builds == ["a", "b", "c", "b"]


def test_reference_parts_cache_keeps_its_parts_within_max_bytes() -> None:
    # given
    cache = ReferencePartsCache(max_bytes=2 * sys.getsizeof("aaaa"))
    builds: List[str] = []
    too_large = "x" * 200

    # when
    for key in ["aaaa", "bbbb", "cccc", too_large, too_large, "bbbb", "aaaa"]:
        cache.get_or_build(key, build=_recording_build(key, builds))

    # then
    assert builds == ["aaaa", "bbbb", "cccc", too_large, too_large, "aaaa"]


@pytest.mark.parametrize("text", ["a" * 100, "é" * 100, "漢" * 100, "😀" * 100])
def test_reference_parts_cache_accounts_for_unicode_storage(text: str) -> None:
    cache = ReferencePartsCache(max_bytes=sys.getsizeof(text) - 1)
    builds: List[str] = []
    for _ in range(2):
        assert cache.get_or_build("key", build=_recording_build(text, builds)) == [
            {"text": text}
        ]
    assert builds == [text, text]
    assert not cache._entries
    assert cache._size == 0


@pytest.mark.parametrize(
    "parts_for", [gemini_reference_parts_for, openai_reference_parts_for]
)
def test_rendered_unicode_labels_cannot_exceed_cache_byte_budget(parts_for) -> None:
    label = "😀" * 2000
    cache = ReferencePartsCache(max_bytes=6000)
    example = _example(
        width=120,
        height=80,
        annotations=[{"class": label, "x": 60, "y": 40, "width": 40, "height": 20}],
    )
    with patch.object(
        vlm_reference_examples,
        "load_reference_example",
        wraps=load_reference_example,
    ) as load:
        first = parts_for([example], labels=[label], cache=cache)
        second = parts_for([example], labels=[label], cache=cache)
    assert first == second
    assert load.call_count == 2
    assert not cache._entries
    assert cache._size == 0


def test_reference_parts_cache_evicts_by_unicode_bytes_and_releases_on_clear() -> None:
    text = "😀" * 100
    cache = ReferencePartsCache(max_bytes=sys.getsizeof(text))
    builds: List[str] = []
    for key in ["a", "b", "a"]:
        cache.get_or_build(key, build=_recording_build(text, builds))
        assert cache._size == sys.getsizeof(text)
        assert len(cache._entries) == 1
        cache.get_or_build(key, build=lambda: pytest.fail("newest entry was evicted"))
    assert len(builds) == 3
    cache.clear()
    assert cache._size == 0
    assert not cache._entries


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_reference_parts_cache_requires_a_finite_positive_pending_timeout(
    timeout,
) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        ReferencePartsCache(pending_timeout_seconds=timeout)


def test_waiter_times_out_and_retry_succeeds_before_original_build_finishes() -> None:
    # A fixed clock keeps the pending lease alive until the real Event wait times out.
    cache = ReferencePartsCache(pending_timeout_seconds=0.05, clock=lambda: 0.0)
    started, release = threading.Event(), threading.Event()

    def stalled_build() -> List[dict]:
        started.set()
        assert release.wait(timeout=10)
        return [{"text": "stale"}]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.get_or_build, "key", build=stalled_build)
        try:
            assert started.wait(timeout=5)
            waiter = pool.submit(
                cache.get_or_build, "key", build=lambda: pytest.fail("duplicate build")
            )
            with pytest.raises(TimeoutError, match="Timed out waiting"):
                waiter.result(timeout=5)
            fresh = cache.get_or_build("key", build=lambda: [{"text": "fresh"}])
            assert not first.done()
        finally:
            release.set()
        assert first.result(timeout=5) == [{"text": "stale"}]

    assert (
        cache.get_or_build("key", build=lambda: pytest.fail("lost replacement"))
        is fresh
    )
    assert cache._size == sys.getsizeof("fresh")


@pytest.mark.parametrize("old_fails", [False, True])
def test_expired_build_cannot_remove_or_overwrite_replacement(
    old_fails: bool, waiting_callers: threading.Semaphore
) -> None:
    now = [0.0]
    cache = ReferencePartsCache(clock=lambda: now[0])
    old_started, new_started = threading.Event(), threading.Event()
    release_old, release_new = threading.Event(), threading.Event()

    def old_build() -> List[dict]:
        old_started.set()
        assert release_old.wait(timeout=10)
        if old_fails:
            raise OSError("old failure")
        return [{"text": "old"}]

    def new_build() -> List[dict]:
        new_started.set()
        assert release_new.wait(timeout=10)
        return [{"text": "new"}]

    with ThreadPoolExecutor(max_workers=4) as pool:
        old = pool.submit(cache.get_or_build, "key", build=old_build)
        try:
            assert old_started.wait(timeout=5)
            old_waiter = pool.submit(cache.get_or_build, "key", build=new_build)
            assert waiting_callers.acquire(timeout=5)
            now[0] = 61.0
            new = pool.submit(cache.get_or_build, "key", build=new_build)
            assert new_started.wait(timeout=5)
            with pytest.raises(TimeoutError, match="Timed out waiting"):
                old_waiter.result(timeout=5)
            new_waiter = pool.submit(
                cache.get_or_build, "key", build=lambda: pytest.fail("duplicate retry")
            )
            assert waiting_callers.acquire(timeout=5)
            release_old.set()
            if old_fails:
                with pytest.raises(OSError, match="old failure"):
                    old.result(timeout=5)
            else:
                assert old.result(timeout=5) == [{"text": "old"}]
            assert not new_waiter.done()
            release_new.set()
            assert new.result(timeout=5) == [{"text": "new"}]
            assert new_waiter.result(timeout=5) is new.result()
        finally:
            release_old.set()
            release_new.set()
    assert (
        cache.get_or_build("key", build=lambda: pytest.fail("lost retry"))
        is new.result()
    )


def test_other_keys_expire_abandoned_pending_builds(
    waiting_callers: threading.Semaphore,
) -> None:
    now = [0.0]
    cache = ReferencePartsCache(clock=lambda: now[0])
    started, release = threading.Event(), threading.Event()

    def stalled_build() -> List[dict]:
        started.set()
        assert release.wait(timeout=10)
        return [{"text": "expired"}]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.get_or_build, "stalled", build=stalled_build)
        try:
            assert started.wait(timeout=5)
            waiter = pool.submit(cache.get_or_build, "stalled", build=stalled_build)
            assert waiting_callers.acquire(timeout=5)
            now[0] = 61.0
            cache.get_or_build("unrelated", build=lambda: [{"text": "healthy"}])
            with pytest.raises(TimeoutError, match="Timed out waiting"):
                waiter.result(timeout=5)
            assert not cache._pending
        finally:
            release.set()
        first.result(timeout=5)
    assert len(cache._entries) == 1
    assert cache.get_or_build(
        "unrelated", build=lambda: pytest.fail("healthy entry was evicted")
    ) == [{"text": "healthy"}]


def test_reference_parts_cache_builds_a_key_once_for_concurrent_callers(
    waiting_callers: threading.Semaphore,
) -> None:
    # given
    cache = ReferencePartsCache()
    builds: List[str] = []

    def build() -> List[dict]:
        builds.append("parts")
        # Finish only once the three other callers wait for this build.
        for _ in range(3):
            assert waiting_callers.acquire(timeout=10)
        return [{"text": "parts"}]

    # when
    with ThreadPoolExecutor(max_workers=4) as pool:
        calls = [pool.submit(cache.get_or_build, "key", build=build) for _ in range(4)]
        results = [call.result(timeout=20) for call in calls]

    # then
    assert builds == ["parts"]
    assert all(result is results[0] for result in results)


def test_reference_parts_cache_builds_other_keys_while_one_is_building() -> None:
    # given
    cache = ReferencePartsCache()
    building, release = threading.Event(), threading.Event()

    def slow_build() -> List[dict]:
        building.set()
        release.wait(timeout=10)
        return [{"text": "slow"}]

    # when
    with ThreadPoolExecutor(max_workers=1) as pool:
        slow = pool.submit(cache.get_or_build, "slow", build=slow_build)
        assert building.wait(timeout=10)
        fast = cache.get_or_build("fast", build=lambda: [{"text": "fast"}])
        slow_was_building = not slow.done()
        release.set()
        slow_parts = slow.result(timeout=10)

    # then
    assert fast == [{"text": "fast"}]
    assert slow_was_building
    assert slow_parts == [{"text": "slow"}]


def test_reference_parts_cache_gives_waiting_callers_the_error_and_keeps_nothing(
    waiting_callers: threading.Semaphore,
) -> None:
    # given
    cache = ReferencePartsCache()
    builds: List[str] = []

    def failing_build() -> List[dict]:
        builds.append("failed")
        assert waiting_callers.acquire(timeout=10)
        raise OSError("connection reset")

    # when
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [
            pool.submit(cache.get_or_build, "key", build=failing_build)
            for _ in range(2)
        ]
        errors = [call.exception(timeout=20) for call in calls]
    parts = cache.get_or_build("key", build=_recording_build("parts", builds))

    # then
    assert [str(error) for error in errors] == ["connection reset"] * 2
    assert builds == ["failed", "parts"]
    assert parts == [{"text": "parts"}]


@pytest.mark.parametrize(
    "parts_for", [gemini_reference_parts_for, openai_reference_parts_for]
)
def test_reference_parts_of_a_numpy_image_are_rendered_on_every_call(
    parts_for,
) -> None:
    # given
    pixels = np.full((100, 200, 3), 30, dtype=np.uint8)
    example = {**_example(), "image": {"type": "numpy_object", "value": pixels}}
    cache = ReferencePartsCache()

    # when
    first = parts_for([example], labels=["cat"], cache=cache)
    pixels[:] = 220
    second = parts_for([example], labels=["cat"], cache=cache)

    # then
    assert first != second


def test_numpy_image_of_a_reference_example_keeps_its_pixels() -> None:
    # given
    pixels = np.full((100, 200, 3), 30, dtype=np.uint8)
    examples = validate_reference_examples(
        [{**_example(), "image": {"type": "numpy_object", "value": pixels}}],
        task_type="object-detection",
        labels=["cat"],
    )

    # when
    loaded = load_reference_example(examples[0], index=0)

    # then
    assert np.array_equal(loaded.image, pixels)


def test_with_reference_parts_puts_references_first_and_points_at_the_target() -> None:
    # given
    image_part = {"inline_data": {"mime_type": "image/jpeg", "data": "target"}}
    parts = [
        image_part,
        {"text": "Detect all objects in this image. Only use these labels: cat"},
    ]
    reference_parts = [{"text": "references"}]

    # when
    result = with_reference_parts(
        parts,
        reference_parts=reference_parts,
        target_intro={"text": TARGET_IMAGE_INTRO},
        is_image_part=lambda part: "inline_data" in part,
    )

    # then
    assert result == [
        {"text": "references"},
        {"text": TARGET_IMAGE_INTRO},
        image_part,
        {
            "text": "Detect all objects in the target image. Only use these labels: cat"
            + TARGET_ONLY_RULE
        },
    ]
    assert "labels: cat\nThe reference images" in result[-1]["text"]
    assert parts[1]["text"].startswith("Detect all objects in this image.")


def test_with_reference_parts_keeps_text_before_the_image_in_place() -> None:
    # given
    parts = [
        {"type": "input_text", "text": "List of all classes: cat"},
        {"type": "input_image", "image_url": "data:image/png;base64,target"},
    ]

    # when
    result = with_reference_parts(
        parts,
        reference_parts=[],
        target_intro={"type": "input_text", "text": TARGET_IMAGE_INTRO},
        is_image_part=lambda part: part.get("type") == "input_image",
    )

    # then
    assert result == [
        {"type": "input_text", "text": "List of all classes: cat" + TARGET_ONLY_RULE},
        {"type": "input_text", "text": TARGET_IMAGE_INTRO},
        parts[1],
    ]


PLATE_SKELETONS = resolve_keypoint_skeletons(
    {
        "plate": {
            "keypoints": ["TL", "TR", "BR", "BL"],
            "edges": [[0, 1], [1, 2], [2, 3], [3, 0]],
        }
    },
    classes=["plate"],
)
PLATE_LEGEND = 'Keypoints of "plate" by number: 1 TL, 2 TR, 3 BR, 4 BL.'


def _plate_keypoints(scale: float = 1.0) -> List[dict]:
    return [
        {"class": "TL", "x": 40 * scale, "y": 30 * scale},
        {"class": "TR", "x": 120 * scale, "y": 30 * scale},
        {"class": "BR", "x": 120 * scale, "y": 70 * scale, "occluded": True},
        {"class": "BL", "x": 40 * scale, "y": 70 * scale},
    ]


def _plate_example(
    keypoints: Optional[List[dict]] = None,
    scale: float = 1.0,
    label: str = "plate",
) -> dict:
    return _example(
        width=round(200 * scale),
        height=round(100 * scale),
        annotations=[
            {
                "x": 80 * scale,
                "y": 50 * scale,
                "width": 100 * scale,
                "height": 50 * scale,
                "class": label,
                "keypoints": (
                    keypoints if keypoints is not None else _plate_keypoints(scale)
                ),
            }
        ],
    )


def _white_texts(draw_text: Any) -> List[str]:
    # The number tags are drawn white over a black outline drawn first.
    texts = [
        call.args[2]
        for call in draw_text.call_args_list
        if call.kwargs.get("fill") == (255, 255, 255)
    ]
    return texts


def test_validate_reference_examples_reads_the_keypoints_of_a_keypoint_prediction() -> (
    None
):
    # given
    prediction = {
        "x": 80,
        "y": 50,
        "width": 100,
        "height": 50,
        "class": "plate",
        "class_id": 0,
        "confidence": 0.9,
        "keypoints": [
            {"x": 40, "y": 30, "confidence": 0.98, "class_id": 0, "class": "TL"},
            {"x": 120, "y": 30, "confidence": 0.97, "class_id": 1, "class": "TR"},
        ],
    }

    # when
    result = validate_reference_examples(
        [_example(annotations=[prediction])],
        task_type="keypoint-detection",
        labels=["plate"],
        keypoint_skeletons=PLATE_SKELETONS,
    )

    # then
    keypoints = result[0].annotations[0].keypoints
    assert [
        (keypoint.class_name, keypoint.class_id, keypoint.x, keypoint.y)
        for keypoint in keypoints
    ] == [("TL", 0, 40, 30), ("TR", 1, 120, 30)]
    assert not any(keypoint.occluded for keypoint in keypoints)


@pytest.mark.parametrize(
    "keypoints, message",
    [
        (None, "has no `keypoints`, which keypoint-detection examples need"),
        (
            [{"class": "center", "x": 80, "y": 50}],
            "'center' is not a keypoint of the skeleton",
        ),
        (
            [{"class": "TL", "x": 40, "y": 30}, {"class": "TL", "x": 41, "y": 31}],
            "'TL' is given more times than the skeleton has it",
        ),
        (
            [{"class": "TL", "class_id": 2, "x": 40, "y": 30}],
            "'TL' has class_id 2, which is not its position in the skeleton",
        ),
        (
            [{"class": "TL", "class_id": 9, "x": 40, "y": 30}],
            "'TL' has class_id 9, which is not its position in the skeleton",
        ),
        (
            [
                {"class": "TL", "class_id": 0, "x": 40, "y": 30},
                {"class": "TL", "class_id": 0, "x": 41, "y": 31},
            ],
            r"'TL' \(class_id 0\) is given twice",
        ),
    ],
)
def test_validate_reference_examples_rejects_keypoints_outside_the_skeleton(
    keypoints, message
) -> None:
    # given
    example = _plate_example()
    if keypoints is None:
        del example["annotations"][0]["keypoints"]
    else:
        example["annotations"][0]["keypoints"] = keypoints

    # when
    with pytest.raises(ValueError, match=message) as error:
        validate_reference_examples(
            [example],
            task_type="keypoint-detection",
            labels=["plate"],
            keypoint_skeletons=PLATE_SKELETONS,
        )

    # then
    assert "`reference_examples[0].annotations[0]`" in str(error.value)


def test_validate_reference_examples_rejects_a_class_without_a_skeleton() -> None:
    with pytest.raises(ValueError, match="'car', which has no skeleton"):
        validate_reference_examples(
            [_plate_example(label="car")],
            task_type="keypoint-detection",
            labels=None,
            keypoint_skeletons=PLATE_SKELETONS,
        )


def test_validate_reference_examples_checks_keypoint_names_only_with_skeletons() -> (
    None
):
    # given
    example = _plate_example(keypoints=[{"class": "center", "x": 80, "y": 50}])

    # when
    result = validate_reference_examples(
        [example], task_type="keypoint-detection", labels=["plate"]
    )

    # then
    assert result[0].annotations[0].keypoints[0].class_name == "center"


def test_validate_reference_examples_ignores_keypoints_for_object_detection() -> None:
    # given
    example = _plate_example(keypoints=[{"class": "center", "x": 80, "y": 50}])

    # when
    result = validate_reference_examples(
        [example],
        task_type="object-detection",
        labels=["plate"],
        keypoint_skeletons=PLATE_SKELETONS,
    )

    # then
    assert len(result) == 1


def test_load_reference_example_places_keypoints_in_skeleton_order() -> None:
    # given
    keypoints = [
        {"class": "BL", "x": 40, "y": 70},
        {"class": "TR", "x": 250, "y": 30},
        {"class": "BR", "x": 120, "y": 70, "occluded": True},
    ]
    examples = validate_reference_examples(
        [_plate_example(keypoints=keypoints)],
        task_type="keypoint-detection",
        labels=["plate"],
        keypoint_skeletons=PLATE_SKELETONS,
    )

    # when
    loaded = load_reference_example(
        examples[0], index=0, keypoint_skeletons=PLATE_SKELETONS
    )

    # then
    # TL is not given and TR lies outside the 200x100 image, so neither is drawn.
    assert loaded.boxes == (("plate", 30.0, 25.0, 130.0, 75.0),)
    assert loaded.keypoints == ((None, None, (120, 70, True), (40, 70, False)),)


def test_load_reference_example_matches_repeated_keypoint_names_in_order() -> None:
    # given
    skeletons = resolve_keypoint_skeletons(
        {"car": {"keypoints": ["wheel", "roof", "wheel"]}}, classes=["car"]
    )
    keypoints = [
        {"class": "wheel", "x": 150, "y": 70},
        {"class": "wheel", "class_id": 0, "x": 50, "y": 70},
        {"class": "roof", "x": 100, "y": 30},
    ]
    examples = validate_reference_examples(
        [_plate_example(keypoints=keypoints, label="car")],
        task_type="keypoint-detection",
        labels=["car"],
        keypoint_skeletons=skeletons,
    )

    # when
    loaded = load_reference_example(examples[0], index=0, keypoint_skeletons=skeletons)

    # then
    assert loaded.keypoints == (((50, 70, False), (100, 30, False), (150, 70, False)),)


def test_load_reference_example_has_no_keypoints_without_skeletons() -> None:
    # given
    examples = validate_reference_examples(
        [_plate_example()], task_type="object-detection", labels=["plate"]
    )

    # when
    loaded = load_reference_example(examples[0], index=0)

    # then
    assert loaded.keypoints == ()


def test_render_boxed_examples_draws_each_instance_skeleton() -> None:
    # given
    examples = validate_reference_examples(
        [_plate_example(scale=5)],
        task_type="keypoint-detection",
        labels=["plate"],
        keypoint_skeletons=PLATE_SKELETONS,
    )

    # when
    with patch.object(
        ImageDraw.ImageDraw,
        "text",
        autospec=True,
        side_effect=ImageDraw.ImageDraw.text,
    ) as draw_text:
        rendered = render_boxed_examples(
            examples, labels=["plate"], keypoint_skeletons=PLATE_SKELETONS
        )

    # then
    image = _decode(rendered[0])
    assert image.shape == (500, 1000, 3)
    # The first label takes the first color, red (230, 25, 75) in RGB. TL at (200,
    # 150) is a filled dot; BR at (600, 350) is occluded, a ring around white.
    blue, green, red = (int(v) for v in image[150, 200])
    assert red > 180 and green < 90 and blue < 120
    assert min(int(v) for v in image[350, 600]) >= 230
    # The TL-TR edge runs along y = 150.
    blue, green, red = (int(v) for v in image[150, 400])
    assert red > 150 and green < 120
    # The tag on the red box is white too, and comes first.
    assert _white_texts(draw_text) == ["plate", "1", "2", "3", "4"]


def test_gemini_reference_parts_map_the_keypoint_numbers_to_names() -> None:
    # when
    parts = gemini_reference_parts_for(
        [_plate_example(), _plate_example()],
        labels=["plate"],
        keypoint_skeletons=PLATE_SKELETONS,
    )

    # then
    assert parts[0] == {
        "text": f"{REFERENCE_SKELETONS_INTRO} {REFERENCE_KEYPOINTS_LEGEND}\n"
        f"{PLATE_LEGEND}"
    }
    assert parts[1] == {"text": "Reference image 1:"}
    assert parts[2]["inline_data"]["mime_type"] == "image/jpeg"
    assert parts[3] == {"text": "Reference image 2:"}
    assert len(parts) == 5


def test_gemini_keypoint_parts_number_classes_apart_from_keypoints() -> None:
    # given
    skeletons = resolve_keypoint_skeletons(
        {"车牌": {"keypoints": ["TL", "TR", "BR", "BL"]}}, classes=["车牌"]
    )

    # when
    with patch.object(
        ImageDraw.ImageDraw,
        "text",
        autospec=True,
        side_effect=ImageDraw.ImageDraw.text,
    ) as draw_text:
        parts = gemini_reference_parts_for(
            [_plate_example(label="车牌")],
            labels=["车牌"],
            keypoint_skeletons=skeletons,
        )

    # then
    assert parts[0] == {
        "text": f"{REFERENCE_NUMBERED_SKELETONS_INTRO} {REFERENCE_KEYPOINTS_LEGEND}\n"
        'Class numbers: class 1 is "车牌".\n'
        'Keypoints of "车牌" by number: 1 TL, 2 TR, 3 BR, 4 BL.'
    }
    assert draw_text.call_args_list[0].args[2] == "class 1"


def test_openai_reference_parts_crop_each_instance_with_its_skeleton() -> None:
    # when
    with patch.object(
        ImageDraw.ImageDraw,
        "text",
        autospec=True,
        side_effect=ImageDraw.ImageDraw.text,
    ) as draw_text:
        parts = openai_reference_parts_for(
            [_plate_example()], labels=["plate"], keypoint_skeletons=PLATE_SKELETONS
        )

    # then
    assert parts[0] == {
        "type": "input_text",
        "text": f"{REFERENCE_SKELETON_CROPS_INTRO} {REFERENCE_KEYPOINTS_LEGEND}\n"
        f"{PLATE_LEGEND}",
    }
    assert parts[1] == {"type": "input_text", "text": 'Examples of "plate":'}
    assert len(parts) == 3
    crop = _decode(parts[2]["image_url"].removeprefix("data:image/jpeg;base64,"))
    assert max(crop.shape[:2]) == KEYPOINT_CROP_MIN_EDGE
    assert _white_texts(draw_text) == ["1", "2", "3", "4"]


@pytest.mark.parametrize(
    "parts_for", [gemini_reference_parts_for, openai_reference_parts_for]
)
def test_keypoint_reference_parts_are_cached_apart_by_skeleton(parts_for) -> None:
    # given
    cache = ReferencePartsCache()
    examples = [_plate_example()]
    reordered = resolve_keypoint_skeletons(
        {
            "plate": {
                "keypoints": ["TL", "TR", "BR", "BL"],
                "edges": [[0, 2], [1, 3]],
            }
        },
        classes=["plate"],
    )

    # when
    with patch.object(
        vlm_reference_examples,
        "load_image",
        side_effect=vlm_reference_examples.load_image,
    ) as load_image:
        parts_for(examples, labels=["plate"], cache=cache)
        parts_for(
            examples, labels=["plate"], cache=cache, keypoint_skeletons=PLATE_SKELETONS
        )
        parts_for(
            examples, labels=["plate"], cache=cache, keypoint_skeletons=PLATE_SKELETONS
        )
        parts_for(examples, labels=["plate"], cache=cache, keypoint_skeletons=reordered)

    # then
    assert load_image.call_count == 3


def test_validate_reference_examples_rejects_too_many_annotations_in_an_example() -> (
    None
):
    # given
    annotation = {"x": 50, "y": 50, "width": 40, "height": 20, "class": "cat"}
    accepted = _example(annotations=[annotation] * MAX_REFERENCE_ANNOTATIONS)
    refused = _example(annotations=[annotation] * (MAX_REFERENCE_ANNOTATIONS + 1))

    # when
    examples = validate_reference_examples(
        [accepted], task_type="object-detection", labels=["cat"]
    )

    # then
    assert len(examples[0].annotations) == MAX_REFERENCE_ANNOTATIONS
    with pytest.raises(ValueError, match=f"at most {MAX_REFERENCE_ANNOTATIONS} items"):
        validate_reference_examples(
            [refused], task_type="object-detection", labels=["cat"]
        )


def _plate_instances(count: int) -> dict:
    instance = _plate_example()["annotations"][0]
    return _example(annotations=[instance] * count)


def test_validate_reference_examples_limits_the_keypoints_and_edges_to_draw() -> None:
    # given
    # A plate draws 4 keypoints and 4 edges.
    instances = MAX_REFERENCE_DRAW_ITEMS // 8
    per_example = instances // 5
    accepted = [_plate_instances(per_example)] * 5
    refused = accepted[:4] + [_plate_instances(per_example + 1)]

    # when
    examples = validate_reference_examples(
        accepted,
        task_type="keypoint-detection",
        labels=["plate"],
        keypoint_skeletons=PLATE_SKELETONS,
    )

    # then
    assert sum(len(example.annotations) for example in examples) == instances
    with pytest.raises(
        ValueError, match=f"{MAX_REFERENCE_DRAW_ITEMS + 8} keypoints and skeleton edges"
    ):
        validate_reference_examples(
            refused,
            task_type="keypoint-detection",
            labels=["plate"],
            keypoint_skeletons=PLATE_SKELETONS,
        )


def test_validate_reference_examples_limits_the_keypoints_without_skeletons() -> None:
    # given
    # The skeletons come from a selector, so only the keypoints are counted.
    per_example = MAX_REFERENCE_DRAW_ITEMS // 4 // 10
    accepted = [_plate_instances(per_example)] * 10
    refused = accepted[:9] + [_plate_instances(per_example + 1)]

    # when
    examples = validate_reference_examples(
        accepted, task_type="keypoint-detection", labels=["plate"]
    )

    # then
    assert len(examples) == 10
    with pytest.raises(
        ValueError, match=f"{MAX_REFERENCE_DRAW_ITEMS + 4} keypoints and skeleton edges"
    ):
        validate_reference_examples(
            refused, task_type="keypoint-detection", labels=["plate"]
        )


def test_validate_reference_examples_counts_a_repeated_edge_once() -> None:
    # given
    skeletons = resolve_keypoint_skeletons(
        {
            "plate": {
                "keypoints": ["TL", "TR", "BR", "BL"],
                "edges": [[0, 1], [1, 0], [2, 2]] * MAX_REFERENCE_DRAW_ITEMS,
            }
        },
        classes=["plate"],
    )

    # when
    examples = validate_reference_examples(
        [_plate_example()],
        task_type="keypoint-detection",
        labels=["plate"],
        keypoint_skeletons=skeletons,
    )

    # then
    assert len(examples) == 1


@pytest.mark.parametrize("render", ["boxed", "crops"])
def test_reference_examples_draw_a_repeated_edge_once(render: str) -> None:
    # given
    skeletons = resolve_keypoint_skeletons(
        {
            "plate": {
                "keypoints": ["TL", "TR", "BR", "BL"],
                "edges": [[0, 1], [1, 0], [0, 1], [2, 2], [1, 2]],
            }
        },
        classes=["plate"],
    )
    examples = validate_reference_examples(
        [_plate_example(scale=5)],
        task_type="keypoint-detection",
        labels=["plate"],
        keypoint_skeletons=skeletons,
    )

    # when
    with patch.object(
        ImageDraw.ImageDraw,
        "line",
        autospec=True,
        side_effect=ImageDraw.ImageDraw.line,
    ) as draw_line:
        if render == "boxed":
            render_boxed_examples(
                examples, labels=["plate"], keypoint_skeletons=skeletons
            )
        else:
            render_example_crops(
                examples, labels=["plate"], keypoint_skeletons=skeletons
            )

    # then
    # TL-TR once, although given three times, and TR-BR; BR-BR joins nothing.
    assert draw_line.call_count == 2
