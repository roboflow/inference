# Move a V1 workflow to V2

Keep the original V1 definition and a small set of representative inputs.
Make a separate copy for V2. Start with a recorded example and omit steps
that send events or write data until you have compared the outputs.

## Port the definition

Set the copy's top-level `version` to `"2.0"`. A block's `@vN` suffix
identifies its own revision. Check each full identifier against
`create_catalogue().block_types` in the target environment. A shared
identifier can still have different parameters or defaults. If a needed
block is missing, verify that its plugin is installed and registered or
keep that workflow on V1 until a replacement is available.

| V1 example | V2 change |
| --- | --- |
| `absolute_static_crop@v1` with `images` | Use `image`. Keep the `crops` output selector. |
| `roboflow_object_detection_model@v3` with `images`, `confidence_mode: "custom"` and `custom_confidence: 0.5` | Use `image` and `confidence: 0.5`. |
| `velocity@v1` or `time_in_zone@v3` with `detections` | Use `predictions` and keep the selector for tracked detections. |
| Annotation blocks with `copy_image` | Remove the option. Use the block's output image for subsequent drawing. |

Apply these changes per block. Some V2 blocks still take `images`.

V2 assigns a VLM classification label outside the supplied list the class ID
`len(classes)`, as in V1 tensor mode. V1 NumPy mode used `-1`. Check label
membership when detecting unknown classes.

## Run the same crop in Python

The [executable comparison](tests/compatibility/v2/test_static_crop_migration.py)
defines a 4×4 crop centered at (3, 3). It runs two images through both
engines and checks each result against the expected slice in input order.
The example below uses its `legacy` definition and BGR NumPy `frames`.

```python
from copy import deepcopy

from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.engine import compile_workflow

migrated = deepcopy(legacy)
migrated["version"] = "2.0"
step = migrated["steps"][0]
step["image"] = step.pop("images")

plan = compile_workflow(migrated, catalogue=create_catalogue())
images = [ImageData.from_numpy_rgb(frame[:, :, ::-1].copy()) for frame in frames]
with plan.create_session() as session:
    rows = session.run({"image": images}).rows()
```

V1 uses `ExecutionEngine.init(...).run(runtime_parameters=...)`. For V2,
compile the plan once, then use a session per independent run history.
Convert the V2 crop's RGB tensor from channels-first to channels-last
before comparing with V1's BGR `numpy_image`. The test reverses the channel
order as well. If you already have V1 `WorkflowImageData`, use
`ImageData.from_workflow_image_data` to carry its metadata forward.

## Check behavior before switching

- Compare detections, coordinates and rendered images on ordinary and empty
  frames. Match overlays to the image that produced the predictions. Use
  `coordinates_system: "own"` for predictions on a mosaic.
- For video, replay a sequence with source IDs and timing metadata. Compare
  track continuity, counts and time in zone. A live pipeline that drops
  frames under load can change those results. Keep lossless file jobs on V1
  when the V2 adapter cannot guarantee every frame.
- Verify the target host provides the model and integration resources used by
  the graph. Test output serialization and failure handling before enabling
  any external writes.
