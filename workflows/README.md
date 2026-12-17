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

## One report per recorded video

Use [the action summary workflow](examples/action_summary.json) with a local
video file. Replace `horse-actions/1` with your deployed action model ID. Run
from the Inference checkout with both packages installed.

```sh
inference workflows process-video --video_path riding.mp4 \
  --workflow_spec workflows/examples/action_summary.json \
  --output_dir report --output_file_type jsonl --skip-empty-rows
```

Connect Data Aggregator v2 to the **original image** and to the model's
**completed_actions**. Each item is one completed range. A growing timeline
would count earlier ranges again. Keep the aggregator on the unconditional
path so it receives the final frame even when there are no actions.

- Set `interval_unit` to `end_of_video` and omit `interval`. Each selected
  summary field is null until the final frame has been included. Use a new
  workflow instance or video identifier for each file. Use periodic reports
  for live streams.
- `group_by` selects a string field such as `class`. `value_field` selects
  the measurement on the same record after any `data_operations`. At 30 FPS,
  frames 31 through 45 give one jump lasting 0.5 seconds, from 1 s to 1.5 s.
  Times use the initial source FPS and can be approximate for variable-rate
  files. `count` counts each record once.
- `collect` appends individual items. Action ranges are sorted by start, end
  and class. Each collection fails above 10,000 items or 8 MiB of JSON.
  Omit the index to keep only statistics. `last` keeps the latest non-null
  value, including a whole list, up to 8 MiB. Use separate variables for
  ungrouped `collect` and `last`.
- Select individual fields as shown in the example. A quiet file produces
  empty maps and an empty list. Check `frames_with_errors` and
  `analyzed_until_frame` before interpreting these as negative results.
  A null bound means no window succeeded. The latest bound does not prove
  that every earlier frame was analyzed.

The local video adapter reads the entire file for these reports. With
`--max_fps`, it samples after decoding and also runs the last source frame
once even when it falls between samples. A missing or inconsistent frame
count fails the report. Other hosts must supply accurate one-based frame
numbers, a file flag, a frame count and the last frame. A live stop or
pipeline shutdown does not emit a report.

JSONL is dense by default. `--skip-empty-rows` skips a frame only when
every top-level non-image value is null. Zero, false, empty strings, lists
and objects all keep a row. Adding a per-frame timeline or a wildcard object
can therefore keep every row. Video writing and callbacks still see all
processed frames. This option applies to the local command, not hosted jobs.
