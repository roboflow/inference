"""Offline checks for the load comparison, independent of server speed."""

import pytest
from load.latency import report_pair


def test_paired_results_record_percentiles_and_enforce_relative_limit(monkeypatch):
    measurements = {}
    monkeypatch.setenv("WORKFLOWS_MAX_V2_V1_P50_RATIO", "1.5")
    report_pair("detect", [1, 3], [2, 4], record_property=measurements.__setitem__)
    assert measurements == pytest.approx(
        {
            "detect.V1.p50_seconds": 2,
            "detect.V1.p95_seconds": 2.9,
            "detect.V2.p50_seconds": 3,
            "detect.V2.p95_seconds": 3.9,
            "detect.v2_over_v1_p50": 1.5,
        }
    )
    with pytest.raises(AssertionError, match="detect V2/V1 p50"):
        report_pair("detect", [1], [2], record_property=measurements.__setitem__)

    monkeypatch.delenv("WORKFLOWS_MAX_V2_V1_P50_RATIO")
    report_pair("detect", [1], [2], record_property=measurements.__setitem__)
    assert measurements["detect.V2.p95_seconds"] == 2
