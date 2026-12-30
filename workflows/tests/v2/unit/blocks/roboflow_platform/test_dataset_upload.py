"""Dataset collection wiring and deferred reservation boundary."""

from dataclasses import fields
from threading import Event

import pytest
import torch
from roboflow_workflows.v2.blocks.platform import PlatformUnavailableError
from roboflow_workflows.v2.blocks.roboflow_platform.roboflow_dataset_upload import v2 as upload
from roboflow_workflows.v2.blocks.roboflow_platform.roboflow_dataset_upload.v2 import DatasetUploadBlock
from roboflow_workflows.v2.blocks.sinks.runtime import (
    BACKGROUND_MESSAGE,
    FULL_MESSAGE,
    BackgroundEffects,
    EffectStats,
)
from roboflow_workflows.v2.data.batch import Batch
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.secrets import Secret, SecretUnavailableError

NO_EFFECTS = EffectStats(**{field.name: 0 for field in fields(EffectStats)})


def image():
    return ImageData.from_tensor(
        torch.full((3, 8, 12), 90, dtype=torch.uint8), image_id="fixture"
    )


def arguments(**changes):
    args = dict(
        images=Batch.of([image()]),
        predictions=None,
        target_project="project",
        usage_quota_name="shared",
        data_percentage=100,
        minutely_usage_limit=1,
        hourly_usage_limit=10,
        daily_usage_limit=100,
        max_image_size=(10, 10),
        compression_level=95,
        registration_tags=["tag"],
        persist_predictions=True,
        disable_sink=False,
        fire_and_forget=False,
        labeling_batch_prefix="collection",
        labeling_batches_recreation_frequency="never",
        image_name=None,
        metadata={"camera": 2},
    )
    args.update(changes)
    return args


class Port:
    def __init__(self):
        self.calls = []

    def upload(self, request, *, api_key):
        assert isinstance(api_key, Secret)
        self.calls.append(request)
        return False, "Successfully registered image"


def test_v1_short_name_does_not_silently_change_upload_defaults():
    from roboflow_workflows.v2.blocks import create_catalogue

    catalogue = create_catalogue()
    assert catalogue.entry("roboflow_core/roboflow_dataset_upload@v2")
    assert "RoboflowDatasetUpload" not in catalogue


def test_row_order_scalar_batch_values_and_snapshots():
    port = Port()
    args = arguments(
        images=Batch.of([image(), image()]),
        image_name=Batch.of(["first", "last"]),
        metadata=Batch.of([{"x": 1}, {"x": 2}]),
        registration_tags=["static", Batch.of(["a", "b"])],
    )
    result = DatasetUploadBlock(dataset_upload_port=port, api_key="invented").run(
        **args
    )
    assert len(result) == 2
    assert [call.image_name for call in port.calls] == ["first", "last"]
    assert [call.registration_tags for call in port.calls] == [
        ["static", "a"],
        ["static", "b"],
    ]
    assert [call.metadata for call in port.calls] == [{"x": 1}, {"x": 2}]
    args["images"][0].tensor_image.zero_()
    assert port.calls[0].image.tensor_image.max().item() == 90


def test_sampling_skip_before_port_or_image_copy(monkeypatch):
    port = Port()
    monkeypatch.setattr(
        "roboflow_workflows.v2.blocks.roboflow_platform.roboflow_dataset_upload.v2.random.random",
        lambda: 0.5,
    )
    result = DatasetUploadBlock(dataset_upload_port=port, api_key="invented").run(
        **arguments(data_percentage=50)
    )
    assert result == [
        {
            "error_status": False,
            "message": "Registration skipped due to sampling settings",
        }
    ]
    assert not port.calls


@pytest.mark.parametrize(
    "policy,step,key",
    [
        (True, False, None),
        (True, True, None),
        (False, True, "invented"),
        (False, True, None),
        (False, True, Secret.unavailable("RF_KEY")),
    ],
)
def test_disabled_writes_nothing(policy, step, key):
    port = Port()
    result = DatasetUploadBlock(
        dataset_upload_port=port, api_key=key, disable_sinks=policy
    ).run(**arguments(disable_sink=step))
    assert result[0]["error_status"] is False
    assert ("execution policy" if policy else "disable_sink") in result[0]["message"]
    assert not port.calls


def test_key_validation_and_empty_batch():
    with pytest.raises(ValueError, match="API key"):
        DatasetUploadBlock().run(**arguments(disable_sink=False))
    with pytest.raises(SecretUnavailableError):
        DatasetUploadBlock(api_key=Secret.unavailable("RF_KEY")).run(**arguments())
    assert (
        DatasetUploadBlock(api_key="invented").run(**arguments(images=Batch.of([])))
        == []
    )


OFFLINE_MESSAGE = (
    "The host provided no 'dataset_upload_port' resource. Pass "
    "resources={'dataset_upload_port': "
    "RoboflowAssetsAdapter(cache=shared_cache)} when creating the session. "
    "Import RoboflowAssetsAdapter from "
    "inference.roboflow_workflows_plugin.v2.platform_assets_adapter; "
    "shared_cache must be a caller-owned BaseCache with quota locks."
)


def test_persist_false_removes_prediction():
    port = Port()
    DatasetUploadBlock(dataset_upload_port=port, api_key="invented").run(
        **arguments(predictions=object(), persist_predictions=False)
    )
    assert port.calls[0].prediction is None


@pytest.mark.parametrize("with_runner", [False, True])
@pytest.mark.parametrize("fire_and_forget", [False, True])
def test_missing_port_raises_before_sampling_or_admission(
    with_runner, fire_and_forget, monkeypatch
):
    sampled = []
    monkeypatch.setattr(
        "roboflow_workflows.v2.blocks.roboflow_platform.roboflow_dataset_upload.v2.random.random",
        lambda: sampled.append(True) or 0.0,
    )
    with BackgroundEffects() as effects:
        block = DatasetUploadBlock(
            api_key="invented", sink_effects=effects if with_runner else None
        )
        with pytest.raises(PlatformUnavailableError) as caught:
            block.run(**arguments(fire_and_forget=fire_and_forget))
        assert effects.drain(5)
    assert str(caught.value) == OFFLINE_MESSAGE
    assert not sampled
    assert effects.stats() == NO_EFFECTS
    assert effects.failures() == ()


def test_missing_port_keeps_disabled_empty_and_validation_outcomes():
    with BackgroundEffects() as effects:
        block = DatasetUploadBlock(api_key="invented", sink_effects=effects)
        disabled = block.run(**arguments(disable_sink=True, fire_and_forget=True))
        empty = block.run(**arguments(images=Batch.of([]), fire_and_forget=True))
        by_policy = DatasetUploadBlock(disable_sinks=True, sink_effects=effects).run(
            **arguments(fire_and_forget=True)
        )
        with pytest.raises(ValueError, match="API key"):
            DatasetUploadBlock(sink_effects=effects).run(**arguments())
        with pytest.raises(ValueError, match="batch length"):
            block.run(**arguments(image_name=Batch.of(["a", "b"])))
    assert disabled[0]["error_status"] is False and "disabled" in disabled[0]["message"]
    assert empty == []
    assert by_policy[0]["error_status"] is False
    assert effects.stats() == NO_EFFECTS


def test_configured_port_unavailability_stays_a_row_or_runner_failure():
    class UnavailablePort:
        def upload(self, request, *, api_key):
            raise PlatformUnavailableError("configured host adapter is down")

    port = UnavailablePort()
    inline = DatasetUploadBlock(dataset_upload_port=port, api_key="invented").run(
        **arguments()
    )
    assert inline[0]["error_status"] is True
    assert "configured host adapter is down" in inline[0]["message"]
    with BackgroundEffects() as effects:
        admitted = DatasetUploadBlock(
            dataset_upload_port=port, api_key="invented", sink_effects=effects
        ).run(**arguments(fire_and_forget=True))
        assert effects.drain(5)
    assert admitted == [{"error_status": False, "message": BACKGROUND_MESSAGE}]
    assert effects.stats().failed == 1


def test_rejected_scheduling_never_calls_upload():
    started, release = Event(), Event()

    def held():
        started.set()
        assert release.wait(5)
        return False, "done"

    port = Port()
    with BackgroundEffects(max_pending=1, when_full="reject") as effects:
        effects.deliver(held, label="held")
        assert started.wait(5)
        try:
            result = DatasetUploadBlock(
                dataset_upload_port=port, api_key="invented", sink_effects=effects
            ).run(**arguments(fire_and_forget=True))
            assert result == [{"error_status": True, "message": FULL_MESSAGE}]
            assert not port.calls
        finally:
            release.set()


def test_background_calls_port_after_admission_and_drains():
    port = Port()
    with BackgroundEffects() as effects:
        result = DatasetUploadBlock(
            dataset_upload_port=port, api_key="invented", sink_effects=effects
        ).run(**arguments(fire_and_forget=True))
        assert result[0]["error_status"] is False
    assert len(port.calls) == 1
    assert effects.stats().completed == 1


def test_inline_quota_port_can_borrow_without_copying():
    args = arguments(predictions=Batch.of([{"row": 42}]))

    class BorrowingPort:
        borrow_inline = True

        def upload(self, request, *, api_key):
            assert request.image is args["images"][0]
            assert request.prediction is args["predictions"][0]
            return False, "quota exhausted"

    block = DatasetUploadBlock(dataset_upload_port=BorrowingPort(), api_key="fixture")
    assert block.run(**args)[0]["message"] == "quota exhausted"


class DeniedPort(Port):
    def upload(self, request, *, api_key):
        self.calls.append(request)
        return upload.QUOTA_DENIED


def test_background_denial_skips_snapshots_until_fixed_deadline(monkeypatch):
    now = 10.0
    monkeypatch.setattr(upload, "monotonic", lambda: now)
    port = DeniedPort()
    args = arguments(fire_and_forget=True)
    with BackgroundEffects() as effects:
        block = DatasetUploadBlock(
            dataset_upload_port=port, api_key="fixture", sink_effects=effects
        )
        assert block.run(**args)[0]["message"] == BACKGROUND_MESSAGE
        assert effects.drain(5)
        now = 10.99
        with monkeypatch.context() as patch:
            def unexpected_copy(*args, **kwargs):
                pytest.fail("quota skip copied a payload")

            patch.setattr(ImageData, "copy", unexpected_copy)
            patch.setattr(upload.copy, "deepcopy", unexpected_copy)
            assert block.run(**args) == [
                {"error_status": False, "message": upload.QUOTA_DENIED[1]}
            ]

        assert effects.stats().completed == 1
        now = 11.0
        assert block.run(**args)[0]["message"] == BACKGROUND_MESSAGE

    assert len(port.calls) == 2


def test_denial_scope_and_inline_bypass(monkeypatch):
    monkeypatch.setattr(upload, "monotonic", lambda: 10.0)
    port = DeniedPort()
    with BackgroundEffects() as effects:
        block = DatasetUploadBlock(
            dataset_upload_port=port, api_key="fixture", sink_effects=effects
        )
        other = DatasetUploadBlock(
            dataset_upload_port=port, api_key="other", sink_effects=effects
        )
        for target, changes in [
            (block, {}),
            (other, {}),
            (block, {"target_project": "other"}),
            (block, {"usage_quota_name": "other"}),
            (block, {"minutely_usage_limit": 2}),
            (block, {"hourly_usage_limit": 20}),
            (block, {"daily_usage_limit": 200}),
        ]:
            result = target.run(**arguments(fire_and_forget=True, **changes))
            assert result[0]["message"] == BACKGROUND_MESSAGE
            assert effects.drain(5)

        assert block.run(**arguments())[0]["message"] == upload.QUOTA_DENIED[1]
        assert len(port.calls) == 8


@pytest.mark.parametrize("error", [True, False])
def test_message_alone_never_suppresses_uploads(error):
    class OtherPort(Port):
        def upload(self, request, *, api_key):
            self.calls.append(request)
            return error, upload.QUOTA_DENIED[1]

    port = OtherPort()
    with BackgroundEffects() as effects:
        block = DatasetUploadBlock(
            dataset_upload_port=port, api_key="fixture", sink_effects=effects
        )
        for _ in range(2):
            block.run(**arguments(fire_and_forget=True))
            assert effects.drain(5)

    assert len(port.calls) == 2


def test_denial_cache_evicts_oldest_project(monkeypatch):
    monkeypatch.setattr(upload, "monotonic", lambda: 10.0)
    monkeypatch.setattr(upload, "_MAX_DENIALS", 2)
    port = DeniedPort()
    with BackgroundEffects() as effects:
        block = DatasetUploadBlock(
            dataset_upload_port=port, api_key="fixture", sink_effects=effects
        )
        for project in ("a", "b", "c", "b", "a"):
            block.run(**arguments(fire_and_forget=True, target_project=project))
            assert effects.drain(5)

    assert [call.target_project for call in port.calls] == ["a", "b", "c", "a"]
