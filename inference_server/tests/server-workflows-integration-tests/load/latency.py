"""Record paired HTTP timings in pytest's JUnit report.

Set WORKFLOWS_MAX_V2_V1_P50_RATIO to a measured limit for the reference host
to fail on regressions. Without a limit, report only.
"""

import math
import os
from statistics import median, quantiles


def report_pair(name, legacy, native, *, record_property):
    medians = []
    for version, samples in (("V1", legacy), ("V2", native)):
        midpoint = median(samples)
        upper = (
            quantiles(samples, n=100, method="inclusive")[94]
            if len(samples) > 1
            else midpoint
        )
        medians.append(midpoint)
        record_property(f"{name}.{version}.p50_seconds", midpoint)
        record_property(f"{name}.{version}.p95_seconds", upper)
        print(f"{name} {version} n={len(samples)} p50={midpoint:.3f}s p95={upper:.3f}s")
    assert medians[0] > 0, f"{name} has no measurable V1 baseline"
    ratio = medians[1] / medians[0]
    record_property(f"{name}.v2_over_v1_p50", ratio)
    print(f"{name} V2/V1 p50={ratio:.2f}")
    limit = os.getenv("WORKFLOWS_MAX_V2_V1_P50_RATIO")
    if limit is not None:
        maximum = float(limit)
        assert math.isfinite(maximum) and maximum > 0, "Invalid V2/V1 limit"
        assert ratio <= maximum, f"{name} V2/V1 p50 {ratio:.3f} exceeds {maximum}"
