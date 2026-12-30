"""Verify the client at its HTTP boundary, without a GPU or a cloud credential."""

import json
from unittest.mock import patch

import pytest

from inference_model_manager.memory_profiles.client import (
    MemoryProfileError,
    MemoryProfilesClient,
)
from inference_model_manager.memory_profiles.contracts import (
    Envelope,
    Family,
    Request,
    RuntimeIdentity,
    Template,
    Workload,
    WorkloadRange,
)

PROJECT = "roboflow-staging"
DIGEST = "a" * 64
CONTEXT = {"modelId": "org/model", "packageId": "pkg", "registryProject": PROJECT}
GPU = "estimatedGpuPeakBytes"
RSS = "estimatedHostRssPeakBytes"


@pytest.fixture
def connection():
    with patch(
        "inference_model_manager.memory_profiles.client.HTTPSConnection"
    ) as factory:
        factory.return_value.getresponse.return_value.status = 200
        yield factory


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("INFERENCE_MEMORY_TEMPLATE_PROJECT", PROJECT)
    monkeypatch.setenv("INFERENCE_MEMORY_RESOLVER_TOKEN", "reader")
    monkeypatch.setenv("MODELS_SERVICE_INTERNAL_SECRET", "writer")
    return MemoryProfilesClient.from_env()


@pytest.fixture
def query():
    return Request(
        request_id="q",
        package_context=CONTEXT,
        family_contract_id="seg",
        structural_key={"modelVariant": "small"},
        environment={"gpuSku": "L40S"},
        runtime=RuntimeIdentity(
            components={"cuda": "13"},
            inference_models_version="1",
            inference_models_build="test",
        ),
    )


@pytest.fixture
def estimate():
    return {
        "status": "success",
        "requestId": "q",
        "structuralKey": {"modelVariant": "small"},
        "policyId": "pilot",
        GPU: 900,
        RSS: 2100,
        "contributingRanges": [
            {"templateId": DIGEST, "rangeId": "a", GPU: 900, RSS: 1500},
            {"templateId": DIGEST, "rangeId": "b", GPU: 800, RSS: 2100},
        ],
        "evidenceRefs": [
            {
                "bucket": "test",
                "object": "evidence/sha256/" + DIGEST,
                "generation": "1",
                "sha256": DIGEST,
            }
        ],
    }


def _reply(connection, data, *, status=200):
    response = connection.return_value.getresponse.return_value
    response.status = status
    response.read.return_value = json.dumps(data).encode()


def test_resolve_uses_deployment_credential_and_independent_peaks(
    client, query, connection, estimate
):
    _reply(connection, estimate)
    result = client.resolve(query, deployment_group="demo", batch_limit=4)
    assert (result[GPU], result[RSS]) == (900, 2100)
    connection.assert_called_once_with("api.roboflow.one", timeout=3)
    call = connection.return_value.request.call_args
    assert call.args == ("POST", "/models/v1/internal/memory/resolve")
    assert call.kwargs["headers"] == {
        "Content-Type": "application/json",
        "x-memory-resolver-token": "reader",
    }
    assert json.loads(call.kwargs["body"]) == {
        "request": query.model_dump(exclude={"package_context"}),
        "registry_project": PROJECT,
        "deployment_group": "demo",
        "batch_limit": 4,
    }
    connection.return_value.close.assert_called_once()


@pytest.mark.parametrize(
    "key,value",
    [
        ("structuralKey", {}),
        ("requestId", "other"),
        (RSS, 1500),
        (GPU, 900.0),
        (GPU, True),
        ("policyId", None),
        ("contributingRanges", []),
        ("evidenceRefs", [{}]),
        ("status", "unknown"),
    ],
)
def test_bad_estimate_never_grants_fallback(
    client, query, connection, estimate, key, value
):
    _reply(connection, {**estimate, key: value})
    with pytest.raises(MemoryProfileError) as error:
        client.resolve(query, deployment_group="demo", batch_limit=1)
    assert not error.value.fallback_allowed


@pytest.mark.parametrize(
    "status,code,grant,expected",
    [
        (404, "missing_device", True, True),
        (404, "missing_template", True, True),
        (404, "missing_device", False, False),
        (422, "outside_profile_envelope", True, False),
        (503, "missing_device", True, False),
        (403, "missing_template", True, False),
        (404, "missing_template", "true", False),
        (302, "missing_device", True, False),
    ],
)
def test_only_explicit_permission_for_missing_coverage(
    client, query, connection, status, code, grant, expected
):
    _reply(
        connection,
        {
            "status": "failure",
            "error": {"code": code, "message": "secret", "fallback_allowed": grant},
        },
        status=status,
    )
    with pytest.raises(MemoryProfileError) as caught:
        client.resolve(query, deployment_group="demo", batch_limit=1)
    assert caught.value.fallback_allowed is expected
    assert "secret" not in str(caught.value.to_result("q"))
    connection.return_value.request.assert_called_once()


def test_timeout_is_retryable_without_fallback(client, query, connection):
    connection.return_value.getresponse.side_effect = TimeoutError()
    with pytest.raises(MemoryProfileError) as caught:
        client.resolve(query, deployment_group="demo", batch_limit=1)
    assert caught.value.retryable and not caught.value.fallback_allowed
    connection.return_value.close.assert_called_once()


def test_roles_and_projects_fail_before_sending(client, query, connection):
    with pytest.raises(ValueError):
        MemoryProfilesClient(
            project="roboflow-platform", publisher=True, token="service"
        )
    with pytest.raises(ValueError):
        MemoryProfilesClient(project="attacker.example", token="service")
    with pytest.raises(MemoryProfileError):
        client.withdraw(DIGEST, reason="withdrawal")
    for caller in [
        MemoryProfilesClient.from_env(publisher=True),
        MemoryProfilesClient.from_env(project="roboflow-platform"),
    ]:
        with pytest.raises(MemoryProfileError):
            caller.resolve(query, deployment_group="demo", batch_limit=1)
    connection.assert_not_called()


def _band():
    return WorkloadRange(
        id="band",
        lower=Workload(values={"batch": 1, "confidence": 0.1, "mask": "rle"}),
        upper=Workload(values={"batch": 4, "confidence": 1.0, "mask": "rle"}),
    )


def test_registered_evidence_and_reviews_are_independent(
    client, query, connection, estimate
):
    writer = MemoryProfilesClient.from_env(publisher=True)
    family = Family(
        id="seg",
        required_fields=list(query.structural_key),
        runtime_components=["cuda"],
        behavior_keys=["standard"],
        workload_parameters={"batch": "higher", "confidence": "lower", "mask": "exact"},
    )
    envelope = Envelope(id="hd", ranges=[_band()])
    template = Template(
        **query.model_dump(
            include={"family_contract_id", "structural_key", "environment", "runtime"}
        ),
        id="t",
        version=DIGEST,
        envelope_id="hd",
        validation_status="validated",
        limitations=[],
        range_estimates=[
            {
                "range_id": "band",
                "estimated_gpu_peak_bytes": 900,
                "estimated_host_rss_peak_bytes": 2100,
                "evidence": estimate["evidenceRefs"],
            }
        ],
    )
    receipt = {"status": "success", "template_id": DIGEST}
    _reply(connection, {**receipt, "state": "draft"})
    writer.register(
        template=template, family=family, envelope=envelope, source_registry="staging"
    )
    call = connection.return_value.request.call_args
    assert call.kwargs["headers"]["x-models-service-internal-secret"] == "writer"
    assert json.loads(call.kwargs["body"])["template"]["version"] == DIGEST
    _reply(connection, {**receipt, "state": "approved"})
    writer.approve(DIGEST, approval="review", supersedes="b" * 64)
    assert (
        json.loads(connection.return_value.request.call_args.kwargs["body"])[
            "supersedes"
        ]
        == "b" * 64
    )
    _reply(connection, {**receipt, "state": "withdrawn"})
    writer.withdraw(DIGEST, reason="correction")
    with pytest.raises(MemoryProfileError):
        writer.withdraw("c" * 64, reason="correction")


def test_coverage_retains_larger_measurements_without_claiming_exact_evidence(
    connection, client
):
    writer = MemoryProfilesClient.from_env(publisher=True)
    row = {
        "template_id": DIGEST,
        "bounds": _band().model_dump(),
        "case_hashes": [],
        "structural_transfer": {"trainingWidth": 768, "classSlots": 91},
    }
    _reply(connection, {"status": "success", "ranges": [row]})
    request = dict(
        family_contract_id="seg",
        structural_key={"trainingWidth": 384, "classSlots": 11},
        environment={"gpuSku": "L40S"},
        runtime={},
        higher_axes=["trainingResolution", "classSlots"],
    )
    assert writer.coverage(**request) == [row]
    body = json.loads(connection.return_value.request.call_args.kwargs["body"])
    assert body == request

    row["structural_transfer"] = {"inputChannels": 3}
    _reply(connection, {"status": "success", "ranges": [row]})
    with pytest.raises(MemoryProfileError):
        writer.coverage(**request)


def test_joint_boundary_and_range_integrity():
    rules = {"batch": "higher", "confidence": "lower", "mask": "exact"}
    band = _band()
    assert band.profiled_values(rules) == {"batch": 4, "confidence": 0.1, "mask": "rle"}
    with pytest.raises(ValueError, match="Duplicate"):
        Envelope(id="dup", ranges=[band, band])
    with pytest.raises(ValueError, match="ordered"):
        WorkloadRange(id="bad", lower=band.upper, upper=band.lower).profiled_values(
            rules
        )
    with pytest.raises(ValueError, match="identical"):
        band.profiled_values({**rules, "batch": "exact"})
    with pytest.raises(ValueError, match="every"):
        band.profiled_values({"batch": "higher"})


def test_rfdetr_matches_structure_across_owners_and_rejects_ambiguous_shape():
    from inference_model_manager.memory_profiles.rfdetr import SegmentationShape

    network = dict(
        training_input_size={"width": 384, "height": 384},
        dynamic_spatial_size_supported=True,
        resize_mode="stretch",
        input_channels=3,
    )
    variant = "rfdetr-seg-small"

    def key(queries=None, slots=3):
        shape = SegmentationShape.from_metadata(
            network=network,
            model_type={"model_type": variant, "num_queries": queries},
            class_slots=slots,
        )
        return shape.structural_key(variant=variant, static_batch=None)

    assert key()["numQueries"] == "default"
    assert key(100) != key()
    assert key(slots=27) != key()
    with pytest.raises(ValueError):
        key(True)
    with pytest.raises(ValueError):
        key(slots=0)
