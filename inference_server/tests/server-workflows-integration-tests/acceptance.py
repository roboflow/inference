"""Paired live HTTP graphs. Each collected class sets its own engine version."""

import base64

import cv2
import numpy as np
import pytest
from scenarios import ASSETS, _image, request_workflow

IMAGE = "$inputs.image"
DOGS = cv2.imread(str(ASSETS / "dogs.jpg"))


def _decode(value):
    assert {"type", "value", "video_metadata"} <= value.keys()
    assert value["type"] == "base64"
    data = base64.b64decode(value["value"], validate=True)
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert pixels is not None
    return pixels


def _matches(value, expected):
    actual = _decode(value)
    assert actual.shape == expected.shape
    # The server encodes images as JPEG.
    assert cv2.absdiff(actual, expected).mean() < 7


def _step(name, block, **fields):
    return dict(name=name, type=f"roboflow_core/{block}", **fields)


def _detect(name="model", image=IMAGE, **options):
    return _step(
        name,
        "roboflow_object_detection_model@v3",
        image=image,
        model_id="yolov8n-640",
        **options,
    )


def _segment():
    return _step(
        "model",
        "roboflow_instance_segmentation_model@v4",
        image=IMAGE,
        model_id="yolov8n-seg-640",
    )


PRED = "$steps.model.predictions"


class Acceptance:
    def _run(
        self,
        steps,
        outputs,
        *,
        images="dogs",
        parameters=None,
        exclude=(),
        extra_images=None,
    ):
        inputs = {
            "image": (
                _image(images)
                if isinstance(images, str)
                else [_image(i) for i in images]
            )
        }
        declarations = [dict(type="WorkflowImage", name="image")]
        for name, asset in (extra_images or {}).items():
            inputs[name] = _image(asset)
            declarations.append(dict(type="WorkflowImage", name=name))
        for name, value in (parameters or {}).items():
            inputs[name] = value
            declarations.append(dict(type="WorkflowParameter", name=name))
        graph = dict(
            version=self.version,
            inputs=declarations,
            steps=steps,
            outputs=[
                dict(type="JsonField", name=name, selector=selector)
                for name, selector in outputs.items()
            ],
        )
        rows = request_workflow(graph, inputs=inputs, excluded_fields=list(exclude))
        assert len(rows) == (1 if isinstance(images, str) else len(images))
        for row in rows:
            assert set(row) == outputs.keys() - set(exclude)
        return rows

    @pytest.mark.parametrize(
        "task,options",
        [
            ("resize", dict(width=320, height=180)),
            ("rotate", dict(rotation_degrees=90)),
            ("flip", dict(flip_type="horizontal")),
            ("flip", dict(flip_type="vertical")),
        ],
        ids=["resize", "rotate", "mirror", "vertical_flip"],
    )
    def test_preprocessing(self, task, options):
        transform = _step(
            "transform",
            "image_preprocessing@v1",
            image=IMAGE,
            task_type=task,
            **options,
        )
        (row,) = self._run([transform], {"result": "$steps.transform.image"})
        if task == "resize":
            expected = cv2.resize(DOGS, (320, 180), interpolation=cv2.INTER_AREA)
        elif task == "rotate":
            expected = cv2.rotate(DOGS, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            expected = cv2.flip(DOGS, int(options["flip_type"] == "horizontal"))
        _matches(row["result"], expected)

    @pytest.mark.parametrize("kind", ["average", "median", "gaussian"])
    def test_blur(self, kind):
        blur = _step(
            "blur", "image_blur@v1", image=IMAGE, blur_type=kind, kernel_size=11
        )
        (row,) = self._run([blur], {"image": "$steps.blur.image"})
        expected = {
            "average": cv2.blur(DOGS, (11, 11)),
            "median": cv2.medianBlur(DOGS, 11),
            "gaussian": cv2.GaussianBlur(DOGS, (11, 11), 0),
        }[kind]
        _matches(row["image"], expected)
        assert (
            cv2.Laplacian(_decode(row["image"]), cv2.CV_64F).var()
            < cv2.Laplacian(DOGS, cv2.CV_64F).var()
        )

    @pytest.mark.parametrize(
        "operation", ["Erosion", "Dilation", "Opening", "Gradient"]
    )
    def test_morphology(self, operation):
        steps = [
            _step("gray", "convert_grayscale@v1", image=IMAGE),
            _step(
                "binary",
                "threshold@v1",
                image="$steps.gray.image",
                threshold_type="binary",
                thresh_value=127,
            ),
            _step(
                "morph",
                "morphological_transformation@v2",
                image="$steps.binary.image",
                operation=operation,
                kernel_size=5,
            ),
        ]
        (row,) = self._run(
            steps, {"binary": "$steps.binary.image", "morph": "$steps.morph.image"}
        )
        binary = _decode(row["binary"])[:, :, 0] > 127
        result = _decode(row["morph"])[:, :, 0] > 127
        assert 0 < result.sum() < result.size
        if operation == "Dilation":
            assert result.sum() > binary.sum()
        elif operation == "Gradient":
            assert (result != binary).mean() > 0.1
        else:
            assert result.sum() < binary.sum()

    @pytest.mark.parametrize("block", ["contrast_enhancement", "contrast_equalization"])
    def test_contrast(self, block):
        options = (
            dict(contrast_multiplier=1.6) if block == "contrast_enhancement" else {}
        )
        (row,) = self._run(
            [_step("contrast", block + "@v1", image=IMAGE, **options)],
            {"image": "$steps.contrast.image"},
        )
        changed = _decode(row["image"])
        assert changed.shape == DOGS.shape
        assert cv2.absdiff(changed, DOGS).mean() > 5

    def test_color_count(self):
        step = _step(
            "count",
            "pixel_color_count@v1",
            image=IMAGE,
            target_color="#000000",
            tolerance=0,
        )
        (row,) = self._run([step], {"count": "$steps.count.matching_pixels_count"})
        assert row["count"] == int((DOGS == 0).all(axis=2).sum())

    def test_dominant_color(self):
        step = _step("color", "dominant_color@v1", image=IMAGE, color_clusters=1)
        (row,) = self._run([step], {"rgb": "$steps.color.rgb_color"})
        assert row["rgb"] == pytest.approx(DOGS.mean(axis=(0, 1))[::-1], abs=5)

    def test_deskew(self):
        step = _step("rotate", "auto_rotate_on_edges@v1", image=IMAGE)
        (row,) = self._run(
            [step], {"angle": "$steps.rotate.angle", "image": "$steps.rotate.image"}
        )
        assert abs(row["angle"]) <= 90
        assert _decode(row["image"]).size > 0

    @pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
    @pytest.mark.parametrize("infer", [False, True], ids=["pixels", "model"])
    def test_static_crop(self, relative, infer):
        if relative:
            block = "relative_statoic_crop@v1"
            params = dict(x_center=0.5, y_center=0.5, width=0.75, height=0.8)
        else:
            block = "absolute_static_crop@v1"
            params = dict(x_center=320, y_center=213, width=560, height=400)
        steps = [_step("crop", block, image=IMAGE, **params)]
        outputs = {"crop": "$steps.crop.crops"}
        if infer:
            steps.append(_detect(image=outputs["crop"]))
            outputs["detections"] = PRED
        (row,) = self._run(steps, outputs)
        expected = DOGS[43:385, 80:560] if relative else DOGS[13:413, 40:600]
        assert row["crop"]["parent_id"] != row["crop"]["root_parent_id"]
        assert row["crop"]["parent_origin"] == row["crop"]["root_parent_origin"]
        assert row["crop"]["parent_origin"] == dict(
            offset_x=80 if relative else 40,
            offset_y=43 if relative else 13,
            width=640,
            height=427,
        )
        _matches(row["crop"], expected)
        if infer:
            items = row["detections"]["predictions"]
            assert [item["class"] for item in items] == ["dog", "dog"]
            assert all(0 < item["x"] < 640 and 0 < item["y"] < 427 for item in items)

    @pytest.mark.parametrize(
        "block",
        [
            "circle",
            "corner",
            "dot",
            "ellipse",
            "triangle",
            "color",
            "blur",
            "pixelate",
            "crop",
            "background_color",
            "polygon",
        ],
    )
    def test_visualization(self, block):
        mask = block in ("polygon", "background_color")
        painter = _step(
            "paint",
            block + "_visualization@" + ("v2" if block == "polygon" else "v1"),
            image=IMAGE,
            predictions=PRED,
        )
        (row,) = self._run(
            [_segment() if mask else _detect(), painter],
            {"image": "$steps.paint.image"},
        )
        image = _decode(row["image"])
        assert image.shape == DOGS.shape
        assert (cv2.absdiff(image, DOGS).max(axis=2) > 45).sum() > 25

    @pytest.mark.parametrize(
        "block,field", [("reference_path", "reference_path"), ("polygon_zone", "zone")]
    )
    def test_zone_overlay(self, block, field):
        options = dict(opacity=0.8) if field == "zone" else {}
        painter = _step(
            "paint",
            block + "_visualization@v1",
            image=IMAGE,
            **options,
            **{field: [[10, 10], [300, 10], [300, 200], [10, 200]]},
        )
        (row,) = self._run([painter], {"image": "$steps.paint.image"})
        changed = cv2.absdiff(_decode(row["image"]), DOGS)
        assert (
            changed[20:180, 20:290].mean() > 10
            if field == "zone"
            else changed[8:13, 20:290].mean() > 10
        )

    def test_compare_models(self):
        paint = _step(
            "paint",
            "model_comparison_visualization@v1",
            image=IMAGE,
            predictions_a=PRED,
            predictions_b="$steps.second.predictions",
        )
        (row,) = self._run(
            [_segment(), _detect("second"), paint], {"image": "$steps.paint.image"}
        )
        assert cv2.absdiff(_decode(row["image"]), DOGS).mean() > 3

    @pytest.mark.parametrize("multi", [False, True], ids=["single", "multilabel"])
    def test_classification_label(self, multi):
        model = (
            _step(
                "model",
                "roboflow_multi_label_classification_model@v3",
                image=IMAGE,
                model_id="deepfashion2-1000-items/1",
            )
            if multi
            else _step(
                "model",
                "roboflow_classification_model@v3",
                image=IMAGE,
                model_id="dog-breed-xpaq6/1",
            )
        )
        if self.version == "1.0" and not multi:
            model.update(confidence_mode="custom", custom_confidence=0.0)
        paint = _step(
            "paint",
            "classification_label_visualization@v1",
            image=IMAGE,
            predictions=PRED,
            text="Class and Confidence",
            text_position="CENTER",
        )
        (row,) = self._run(
            [model, paint], {"image": "$steps.paint.image", "classification": PRED}
        )
        assert row["classification"]["predictions"]
        assert _decode(row["image"]).shape == DOGS.shape

    @pytest.mark.parametrize(
        "thresholds,default,count",
        [({"dog": 1.0}, 0.0, 0), ({"dog": 0.0}, 1.0, 2), ({"cat": 0.1}, 1.0, 0)],
        ids=["drop", "keep", "fallback"],
    )
    def test_class_filter(self, thresholds, default, count):
        filter_step = _step(
            "filter",
            "per_class_confidence_filter@v1",
            predictions=PRED,
            class_thresholds="$inputs.thresholds",
            default_threshold=default,
        )
        (row,) = self._run(
            [_detect(), filter_step],
            {"before": PRED, "after": "$steps.filter.predictions"},
            parameters={"thresholds": thresholds},
        )
        assert len(row["before"]["predictions"]) == 2
        assert len(row["after"]["predictions"]) == count

    @pytest.mark.parametrize(
        "mode,ascending", [("confidence", True), ("center_x", False), ("size", True)]
    )
    def test_sort(self, mode, ascending):
        operation = dict(type="SortDetections", mode=mode, ascending=ascending)
        sort = _step(
            "sort",
            "detections_transformation@v1",
            predictions=PRED,
            operations=[operation],
        )
        (row,) = self._run(
            [_detect(), sort], {"before": PRED, "after": "$steps.sort.predictions"}
        )
        items = row["after"]["predictions"]
        assert {box["detection_id"] for box in items} == {
            box["detection_id"] for box in row["before"]["predictions"]
        }
        values = [
            {
                "confidence": box["confidence"],
                "center_x": box["x"],
                "size": box["width"] * box["height"],
            }[mode]
            for box in items
        ]
        assert len(set(values)) == 2
        assert values == sorted(values, reverse=not ascending)

    def test_rename(self):
        rename = _step(
            "rename",
            "detections_transformation@v1",
            predictions=PRED,
            operations=[
                dict(type="DetectionsRename", class_map={"dog": "pet"}, strict=True)
            ],
        )
        (row,) = self._run(
            [_detect(), rename], {"before": PRED, "after": "$steps.rename.predictions"}
        )
        assert [x["class"] for x in row["before"]["predictions"]] == ["dog", "dog"]
        assert [x["class"] for x in row["after"]["predictions"]] == ["pet", "pet"]

    @pytest.mark.parametrize("units", ["Pixels", "Percent (%)"])
    def test_offset(self, units):
        offset = _step(
            "offset",
            "detection_offset@v1",
            predictions=PRED,
            offset_width=10,
            offset_height=10,
            units=units,
        )
        (row,) = self._run(
            [_detect(), offset], {"before": PRED, "after": "$steps.offset.predictions"}
        )
        assert len(row["before"]["predictions"]) == 2
        for a, b in zip(
            row["before"]["predictions"], row["after"]["predictions"], strict=True
        ):
            for field in ("width", "height"):
                expected = a[field] + 10 if units == "Pixels" else a[field] * 1.1
                assert b[field] == pytest.approx(expected, abs=2)

    @pytest.mark.parametrize("empty", [False, True])
    def test_merge(self, empty):
        merge = _step(
            "merge", "detections_merge@v1", predictions=PRED, class_name="pack"
        )
        (row,) = self._run(
            [_detect(class_filter=["cat" if empty else "dog"]), merge],
            {"before": PRED, "after": "$steps.merge.predictions"},
        )
        merged = row["after"]["predictions"]
        if empty:
            assert merged == []
            return
        (box,) = merged
        assert box["class"] == "pack"
        assert box["width"] > max(
            item["width"] for item in row["before"]["predictions"]
        )

    @pytest.mark.parametrize("kind", ["combine", "consensus", "difference"])
    def test_fusion(self, kind):
        second = "$steps.second.predictions"
        steps = [
            _detect(),
            _detect("second", class_filter=["cat" if kind == "difference" else "dog"]),
        ]
        outputs = {"result": "$steps.fuse.predictions"}
        if kind == "combine":
            options = dict(prediction_one=PRED, prediction_two=second)
        elif kind == "consensus":
            options = dict(predictions_batches=[PRED, second], required_votes=2)
            outputs["present"] = "$steps.fuse.object_present"
        else:
            options = dict(reference_predictions=PRED, candidate_predictions=second)
            outputs = {
                "result": "$steps.fuse.removed_detections",
                "count": "$steps.fuse.removed_count",
            }
        steps.append(_step("fuse", "detections_" + kind + "@v1", **options))
        (row,) = self._run(steps, outputs)
        assert len(row["result"]["predictions"]) == (4 if kind == "combine" else 2)
        if kind == "difference":
            assert row["count"] == 2
        if kind == "consensus":
            assert row["present"]

    def test_mask_rectangle(self):
        rect = _step("rect", "bounding_rect@v1", predictions=PRED)
        output = "detections_with_rect" if self.version == "1.0" else "predictions"
        (row,) = self._run([_segment(), rect], {"boxes": f"$steps.rect.{output}"})
        items = row["boxes"]["predictions"]
        assert len(items) == 2
        for item in items:
            assert len(item["rect"]) == 4
            assert -90 <= item["angle"] <= 90
            assert "rle_mask" not in item

    @pytest.mark.parametrize("task", ["detection", "segmentation", "pose", "empty"])
    def test_dynamic_crops(self, task):
        model = _detect(class_filter=["cat" if task == "empty" else "dog"])
        if task == "segmentation":
            model = _segment()
        if task == "pose":
            model = _step(
                "model",
                "roboflow_keypoint_detection_model@v3",
                image=IMAGE,
                model_id="yolov8n-pose-640",
            )
        crop = _step("crop", "dynamic_crop@v1", image=IMAGE, predictions=PRED)
        (row,) = self._run(
            [model, crop],
            {"boxes": PRED, "crops": "$steps.crop.crops"},
            images="crowd" if task == "pose" else "dogs",
        )
        items = row["boxes"]["predictions"]
        if task == "empty":
            assert items == [] and row["crops"] == []
            return
        assert items
        for item, image in zip(items, row["crops"], strict=True):
            assert image["parent_id"] == item["detection_id"]
            assert _decode(image).shape[:2] == pytest.approx(
                [item["height"], item["width"]], abs=2
            )

    def test_replace_classes(self):
        crop = _step("crop", "dynamic_crop@v1", image=IMAGE, predictions=PRED)
        classify = _step(
            "breed",
            "roboflow_classification_model@v3",
            image="$steps.crop.crops",
            model_id="dog-breed-xpaq6/1",
        )
        if self.version == "1.0":
            classify.update(confidence_mode="custom", custom_confidence=0.0)
        replace = _step(
            "replace",
            "detections_classes_replacement@v1",
            object_detection_predictions=PRED,
            classification_predictions="$steps.breed.predictions",
            crops="$steps.crop.crops",
        )
        (row,) = self._run(
            [_detect(), crop, classify, replace],
            {
                "breeds": "$steps.breed.predictions",
                "replaced": "$steps.replace.predictions",
            },
        )
        classes = [x["class"] for x in row["replaced"]["predictions"]]
        assert len(classes) == 2
        assert classes == [x["top"] for x in row["breeds"]]

    @pytest.mark.parametrize("route", ["detect", "focus", "unknown"])
    def test_switch(self, route):
        switch = _step(
            "switch",
            "switch_case@v1",
            value="$inputs.route",
            cases={"detect": "$steps.model", "focus": "$steps.focus"},
            default_next_steps=["$steps.gray"],
        )
        steps = [
            switch,
            _detect(),
            _step("focus", "camera_focus@v2", image=IMAGE),
            _step("gray", "convert_grayscale@v1", image=IMAGE),
        ]
        (row,) = self._run(
            steps,
            {
                "detect": PRED,
                "focus": "$steps.focus.focus_measure",
                "unknown": "$steps.gray.image",
            },
            parameters={"route": route},
        )
        assert [key for key, value in row.items() if value is not None] == [route]

    @pytest.mark.parametrize("empty", [False, True])
    def test_properties(self, empty):
        count = _step(
            "count",
            "property_definition@v1",
            data=PRED,
            operations=[dict(type="SequenceLength")],
        )
        names = _step(
            "names",
            "property_definition@v1",
            data=PRED,
            operations=[
                dict(type="DetectionsPropertyExtract", property_name="class_name")
            ],
        )
        template = _step(
            "message",
            "string_template@v1",
            template="{count} dogs",
            data={"count": "$steps.count.output"},
        )
        (row,) = self._run(
            [_detect(class_filter=["cat" if empty else "dog"]), count, names, template],
            {"classes": "$steps.names.output", "message": "$steps.message.output"},
        )
        assert row["classes"] == ([] if empty else ["dog", "dog"])
        assert row["message"] == ("0 dogs" if empty else "2 dogs")

    @pytest.mark.parametrize(
        "option,value,expected",
        [
            ("max_detections", 1, 1),
            ("confidence", 1.0, 0),
            ("class_filter", ["dog"], 2),
        ],
    )
    def test_parameter(self, option, value, expected):
        model = _detect(**{option: "$inputs.setting"})
        if option == "confidence" and self.version == "1.0":
            model.update(
                confidence_mode="custom", custom_confidence=model.pop("confidence")
            )
        (row,) = self._run([model], {"boxes": PRED}, parameters={"setting": value})
        assert len(row["boxes"]["predictions"]) == expected

    def test_two_inputs(self):
        steps = [_detect(), _detect("other", image="$inputs.second")]
        (row,) = self._run(
            steps,
            {"dogs": PRED, "car": "$steps.other.predictions"},
            extra_images={"second": "car"},
        )
        assert {x["class"] for x in row["dogs"]["predictions"]} == {"dog"}
        assert "car" in {x["class"] for x in row["car"]["predictions"]}

    @pytest.mark.parametrize("task", ["segmentation", "classification", "crops"])
    def test_batch(self, task):
        if task == "segmentation":
            steps = [_segment()]
            result = PRED
        elif task == "classification":
            steps = [
                _step(
                    "model",
                    "roboflow_classification_model@v3",
                    image=IMAGE,
                    model_id="dog-breed-xpaq6/1",
                )
            ]
            result = PRED
        else:
            steps = [
                _detect(class_filter=["dog"]),
                _step("crop", "dynamic_crop@v1", image=IMAGE, predictions=PRED),
            ]
            result = "$steps.crop.crops"
        first, middle, last = self._run(
            steps, {"item": result}, images=["dogs", "car", "dogs"]
        )
        values = [r["item"] for r in (first, middle, last)]
        if task == "crops":
            assert list(map(len, values)) == [2, 0, 2]
        elif task == "classification":
            assert values[0]["top"] == values[2]["top"]
            assert all(item["inference_id"] for item in values)
            assert values[0]["image"] != values[1]["image"]
        else:
            classes = [[x["class"] for x in item["predictions"]] for item in values]
            assert classes[0] == classes[2] == ["dog", "dog"]
            assert "car" in classes[1]

    @pytest.mark.parametrize("excluded", ["image", "boxes", "crops"])
    def test_exclusion(self, excluded):
        steps = [
            _detect(),
            _step("crop", "dynamic_crop@v1", image=IMAGE, predictions=PRED),
            _step(
                "paint", "bounding_box_visualization@v1", image=IMAGE, predictions=PRED
            ),
        ]
        (row,) = self._run(
            steps,
            {
                "boxes": PRED,
                "crops": "$steps.crop.crops",
                "image": "$steps.paint.image",
            },
            exclude=[excluded],
        )
        assert all(row.values())

    def test_stitch_crops(self):
        crop = _step("crop", "dynamic_crop@v1", image=IMAGE, predictions=PRED)
        child = _detect("child", image="$steps.crop.crops")
        stitch = _step(
            "stitch",
            "detections_stitch@v1",
            reference_image=IMAGE,
            predictions="$steps.child.predictions",
            overlap_filtering_strategy="nms",
        )
        (row,) = self._run(
            [_detect(), crop, child, stitch], {"dogs": "$steps.stitch.predictions"}
        )
        assert row["dogs"]["image"] == {"width": 640, "height": 427}
        assert (
            len(
                {
                    int(x["x"] > 320)
                    for x in row["dogs"]["predictions"]
                    if x["class"] == "dog"
                }
            )
            == 2
        )
