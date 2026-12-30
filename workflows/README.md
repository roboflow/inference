# roboflow-workflows

Roboflow Workflows execution engine and block library.

`roboflow-workflows` is the Python distribution for the Workflows engine that
powers [Roboflow Inference](https://github.com/roboflow/inference).  It can be
installed independently for use in standalone pipelines or embedded in the
full Inference server.

The `roboflow_workflows.v2` Python API is **alpha**. Its contracts can change
before general release. Server feature flags govern server execution only.
See the [V2 migration guide](V2_MIGRATION.md) before changing a definition.

## Changelog and versions

[CHANGELOG.md](CHANGELOG.md) records package changes, including an Execution
engine subsection for compile/run behavior changes. Each release records its
bundled engine version, starting with package `0.2.2`. The package version
identifies the distribution; the separate engine version controls workflow and
block compatibility. Block-only releases can leave the engine version unchanged.

Earlier engine changes and migration examples remain in the
[historical engine changelog](https://docs.roboflow.com/workflows/developer-guide/developer-guide/execution-engine-changelog).

## Installation

```bash
pip install roboflow-workflows
```

Optional extras:

```bash
pip install "roboflow-workflows[enterprise]"  # enterprise sink blocks
pip install "roboflow-workflows[test]"        # test-only dependencies
```

## Local development (from this repository)

```bash
# Provision font assets (required by visualization blocks).
python workflows/build_scripts/download_fonts.py

# Install the package in editable mode with test + enterprise deps.
pip install -e './workflows[test,enterprise]'

# Run package unit and isolation tests.
cd workflows
python -m pytest tests/unit_tests tests/isolation

# Build a wheel from the same project directory (fonts already provisioned).
uv lock --check
uv build --out-dir ../dist
```

For editing `roboflow_workflows` source while running the full Inference
server, install both projects together from the repository root:

```bash
pip install -e ./inference_models -e './workflows[test,enterprise]' -e .
```

The dev images also support mounting `workflows/roboflow_workflows` at
`/app/roboflow_workflows`, alongside the existing `/app/inference` mount.
Provision local fonts first, since a bind mount replaces bundled image files.

## Font assets

Visualization blocks require pre-provisioned font files.  Font binaries are
downloaded by `workflows/build_scripts/download_fonts.py` (or
`make download_fonts` at the repository root) and are gitignored.  They are
embedded as package-data in the published wheel so that offline environments
work without a checkout.

## Running event counts on video

[Running count workflow](examples/running_count.json) takes a frame and the
list of class names emitted **on that frame**. Pass one list per image, e.g.
`runtime_parameters={"image": [frame], "events": [["A", "A"]]}`.
Run every frame through the same engine, including frames with an empty list.
Pass the list directly. Its length would count as one numeric input, and a
growing timeline would count earlier events again.

| New events | JSON total and Text Display count |
| --- | --- |
| [] | 0 |
| [A] | 1 |
| [] | 1 |
| [B, C] | 3 |
| [] | 3 |

To count new tracks in a video without a model, remove the `events` input
from the example and prepend both entries below to the `steps` array.

```json
[
  {"type": "roboflow_core/motion_detection@v1", "name": "motion", "image": "$inputs.image"},
  {"type": "roboflow_core/byte_tracker@v3", "name": "tracker", "image": "$inputs.image", "detections": "$steps.motion.detections"}
]
```

In `totals`, set `"data": {"events": "$steps.tracker.new_instances"}` and keep
`"aggregation_mode": {"events": ["count"]}`. Pass only `{"image": [frame]}` to
each run. Allow 30 frames for Motion Detection to learn the background.
ByteTrack emits detections with new track IDs in `new_instances`. An object
can receive another ID if tracking is lost.

Choosing **Cumulative** under **Interval Unit** hides **Interval**.
Set **Video Reference Image** to the original stream image (`$inputs.image`).
Images from `$steps.crop.crops` have separate identifiers, so the total
would restart for each crop. To count one result per crop, group the results
by frame with a Dimension Collapse step named `collapse`. In `totals`, use
`"data": {"events": "$steps.collapse.output"}`. Frames with no crops can skip
the step and return `null` instead of the running total.

Use a periodic interval for `distinct`, `count_distinct` and `values_counts`
because they retain unique values.

Use stable video identifiers and ordered frame numbers. A lower frame number
resets only that stream before counting the current frame. Each identifier
retains state until the engine closes. Start a fresh engine for independent runs.
