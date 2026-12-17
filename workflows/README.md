# roboflow-workflows

Roboflow Workflows execution engine and block library.

`roboflow-workflows` is the Python distribution for the Workflows engine that
powers [Roboflow Inference](https://github.com/roboflow/inference).  It can be
installed independently for use in standalone pipelines or embedded in the
full Inference server.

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

| New events | JSON total and Text Display count |
| --- | --- |
| [] | 0 |
| [A] | 1 |
| [] | 1 |
| [B, C] | 3 |
| [] | 3 |

For a step emitting completed action instances, remove the `events` workflow
input and set `"data": {"events": "$steps.model.completed_actions"}` in Data
Aggregator. Supply the list directly. Taking its length first turns the list
into a single number. Feeding the full timeline counts old events again.

Choose **Cumulative** under **Interval Unit** and connect the stream image
to **Video Reference Image**. The builder hides **Interval** in this mode.
Use `count` for events, or `sum`, `avg`, `min`, `max` and `values_difference`
for numeric inputs. Each statistic keeps a fixed number of values per stream.
Use a periodic interval for `distinct`, `count_distinct` and `values_counts`
because they retain unique values. Periodic reporting defaults to seconds
and requires a positive interval.

Use stable video identifiers and ordered frame numbers. A lower frame number
resets just that stream before counting the current frame. A failed cumulative
update preserves the previous totals and frame number. Start a fresh engine
for independent runs. Each identifier retains state for the engine's lifetime.
