"""Tensor-native PTZ tracking with an explicit host-owned ONVIF controller.

The host constructs one ``OnvifController`` per logical camera stream, injects
it as ``onvif_controller``, and closes it after all sessions stop. Sharing an
owner intentionally shares target, PID, zoom and rate-limit state. Sessions do
not close it. Before a processing reset: stop submitting runs, drain those runs,
call ``quiesce()``, apply the engine update, then ``resume()``. An engine reset
alone does not cancel the owner's delayed preset or retire its tracking state.

Calls wait for camera commands; only the idle preset is delayed. An acknowledged
preset keeps travelling: empty, dead-zone and rate-limited preset frames send no
Stop until new motion, quiesce or close. Command errors fail the call; delayed
errors remain in ``failures`` and fail the next call or quiesce/close. Failed
local checks (geometry, boxes, preset name, profile, service address) name
their cause; earlier work in that call, such as connecting or a preparatory
Stop, may still have happened. Other errors report only their type, and their
outcome may be uncertain. No command is retried after an uncertain network
result. Closing waits for
admitted work, attempts Stop, closes acquired clients and joins the loop. HTTP
timeouts bound individual I/O, not total shutdown time.

Only a selected box's four coordinates, a confidence argmax index and optional
tracker scalar cross the device boundary. Aligned selection preserves masks,
row identity, local coordinates and metadata; camera geometry uses the root
mapping without expanding masks. V1 differences include tracker zero support,
correct per-axis velocity ranges, cancellation on any motion axis, and keeping
the segmentation family for empty/preset output. See the offline example.
"""

from importlib import metadata
from typing import Literal, Optional
from pydantic import Field, StrictBool, StrictFloat, StrictInt, StrictStr
from roboflow_workflows.execution_engine.entities.workload import (
    Runtime,
    RuntimeRestriction,
    Severity,
    WorkOperation,
)
from roboflow_workflows.v2.blocks import workload as work
from roboflow_workflows.v2.data.kinds import (
    BOOLEAN_KIND,
    FLOAT_KIND,
    INTEGER_KIND,
    STRING_KIND,
)
from roboflow_workflows.v2.data.masks import INSTANCE_SEGMENTATION_VIEW_KIND
from roboflow_workflows.v2.data.predictions import (
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
)
from roboflow_workflows.v2.data.secrets import SECRET_KIND
from roboflow_workflows.v2.engine.declaration import Block, BlockParams, Output, Ref
from roboflow_workflows.v2.blocks.industrial.onvif_sink.controller import (
    OnvifController,
)
from roboflow_workflows.v2.blocks.industrial.onvif_sink.transport import (
    CameraPort,
    OnvifCameraPort,
    OnvifError,
    OnvifTarget,
    TrackingOptions,
    _LocalFailure,
)

__all__ = [
    "CameraPort",
    "OnvifCameraPort",
    "OnvifController",
    "OnvifError",
    "OnvifTarget",
    "TrackingOptions",
    "OnvifTrackingBlock",
    "_LocalFailure",
]

PREDICTION_KINDS = (
    OBJECT_DETECTION_PREDICTION_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    INSTANCE_SEGMENTATION_VIEW_KIND,
)

class OnvifTrackingBlock(Block):
    """Follow tensor predictions through a borrowed, host-owned controller.

    Args:
        onvif_controller: Explicit owner. Required only for enabled use.
        disable_sinks: Host policy; disabled calls pass through without Secrets/I/O.
    """

    type = "roboflow_core/onvif_sink@v1"
    workload = work.EXTERNAL_REQUEST
    metadata = {
        "name": "PTZ Tracking (ONVIF)",
        "section": "industrial",
        "license": "Apache-2.0",
        "local_only": True,
        "port_of": "roboflow_core/onvif_sink@v1",
    }
    outputs = {
        "predictions": Output(
            *PREDICTION_KINDS,
            source="predictions",
            description="Selected target, or aligned empty rows in preset mode.",
        ),
        "seeking": Output(
            BOOLEAN_KIND,
            description="Whether the last acknowledged command has nonzero velocity.",
        ),
    }

    class Params(BlockParams):
        predictions: Ref(*PREDICTION_KINDS) = Field(
            description="Detection or segmentation predictions to track."
        )
        camera_ip: StrictStr | Ref(STRING_KIND) = Field(
            description="Camera host, matching the injected owner."
        )
        camera_port: StrictInt | Ref(INTEGER_KIND) = Field(
            default=80, description="ONVIF service port."
        )
        camera_username: StrictStr | Ref(STRING_KIND) = Field(
            description="Camera account, matching the owner."
        )
        camera_password: StrictStr | Ref(STRING_KIND, SECRET_KIND) = Field(
            description="Camera password or Secret, matching the owner."
        )
        camera_scheme: Literal["http", "https"] = Field(
            default="http",
            description="ONVIF device-service scheme; HTTPS verifies certificates.",
        )
        request_timeout: StrictFloat | StrictInt = Field(
            default=10.0, gt=0, description="Per-I/O HTTP timeout, matching the owner."
        )
        profile_index: StrictInt = Field(
            default=0, ge=0, description="Media profile index, matching the owner."
        )
        disable_sink: StrictBool | Ref(BOOLEAN_KIND) = Field(
            default=False,
            description="Pass through without camera resources or Secret reveal.",
        )
        movement_type: Literal["Follow", "Go To Preset"] = Field(
            default="Follow", description="Track detections or move to a named preset."
        )
        default_position_preset: StrictStr | Ref(STRING_KIND) = Field(
            default="", description="Named preset for direct or idle movement."
        )
        zoom_if_able: StrictBool | Ref(BOOLEAN_KIND) = Field(
            default=False, description="Zoom after centering the target."
        )
        follow_tracker: StrictBool | Ref(BOOLEAN_KIND) = Field(
            default=True,
            description="Retain tracker ID, including zero, until it disappears.",
        )
        dead_zone: StrictInt | Ref(INTEGER_KIND) = Field(
            default=50, description="Root-frame pixel tolerance around center."
        )
        camera_update_rate_limit: StrictInt | Ref(INTEGER_KIND) = Field(
            default=250, description="Minimum milliseconds between non-stop commands."
        )
        flip_y_movement: StrictBool | Ref(BOOLEAN_KIND) = Field(
            default=True, description="Reverse vertical motion."
        )
        flip_x_movement: StrictBool | Ref(BOOLEAN_KIND) = Field(
            default=False, description="Reverse horizontal motion."
        )
        move_to_position_after_idle_seconds: (
            StrictFloat | StrictInt | Ref(FLOAT_KIND, INTEGER_KIND)
        ) = Field(default=0, description="Idle preset delay; zero disables.")
        pid_kp: StrictFloat | StrictInt | Ref(FLOAT_KIND) = Field(
            default=0.25, description="PID proportional gain."
        )
        pid_ki: StrictFloat | StrictInt | Ref(FLOAT_KIND) = Field(
            default=0.0, description="PID integral gain."
        )
        pid_kd: StrictFloat | StrictInt | Ref(FLOAT_KIND) = Field(
            default=1.0, description="PID derivative gain."
        )
        minimum_camera_speed: StrictFloat | StrictInt | Ref(FLOAT_KIND) = Field(
            default=0.05, description="Minimum nonzero normalized speed, 0..1."
        )
        simulate_variable_speed: StrictBool | Ref(BOOLEAN_KIND) = Field(
            default=False,
            description="Emit signed full-speed pulses to approximate speed.",
        )

    def __init__(
        self,
        *,
        onvif_controller: Optional[OnvifController] = None,
        disable_sinks: bool = False,
    ):
        self._controller = onvif_controller
        self._disabled = disable_sinks

    @classmethod
    def discover_work_operations(cls, params):
        """Declare external camera requests for workload inspection."""
        return [WorkOperation.EXTERNAL_REQUEST]

    @classmethod
    def discover_restrictions(cls, params):
        """Declare the same hosted-runtime LAN restriction as V1."""
        return [
            RuntimeRestriction(
                code="requires_lan_access_to_device",
                severity=Severity.HARD,
                note="Block requires LAN access to a PTZ camera.",
                applies_to_runtimes=[
                    Runtime.HOSTED_SERVERLESS,
                    Runtime.DEDICATED_DEPLOYMENT,
                ],
            )
        ]

    def run(
        self,
        *,
        predictions,
        camera_ip,
        camera_port=80,
        camera_username,
        camera_password,
        camera_scheme="http",
        request_timeout=10.0,
        profile_index=0,
        disable_sink=False,
        movement_type="Follow",
        default_position_preset="",
        zoom_if_able=False,
        follow_tracker=True,
        dead_zone=50,
        camera_update_rate_limit=250,
        flip_y_movement=True,
        flip_x_movement=False,
        move_to_position_after_idle_seconds=0,
        pid_kp=0.25,
        pid_ki=0.0,
        pid_kd=1.0,
        minimum_camera_speed=0.05,
        simulate_variable_speed=False,
    ):
        """Apply one frame's settings; disabled calls return the input unchanged.

        Args:
            predictions: Tensor prediction carrier.
            camera_ip: Owner's camera host.
            camera_port: Owner's service port.
            camera_username: Owner's account.
            camera_password: Owner's password or Secret.
            camera_scheme: Owner's HTTP(S) scheme.
            request_timeout: Owner's per-I/O timeout.
            profile_index: Owner's media profile index.
            disable_sink: Per-step disable policy.
            movement_type: Follow or Go To Preset.
            default_position_preset: Named camera preset.
            zoom_if_able: Enable zoom.
            follow_tracker: Retain selected tracker IDs.
            dead_zone: Root pixel tolerance.
            camera_update_rate_limit: Non-stop command interval in milliseconds.
            flip_y_movement: Reverse vertical motion.
            flip_x_movement: Reverse horizontal motion.
            move_to_position_after_idle_seconds: Idle preset delay.
            pid_kp: Proportional gain.
            pid_ki: Integral gain.
            pid_kd: Derivative gain.
            minimum_camera_speed: Minimum nonzero speed.
            simulate_variable_speed: Enable pulsed speed simulation.

        Returns:
            Selected predictions and seeking state.

        Raises:
            OnvifError: If enabled without an owner or camera commands fail.
        """
        if self._disabled or disable_sink:
            return {"predictions": predictions, "seeking": False}
        if self._controller is None:
            raise OnvifError(
                'Enabled ONVIF requires a host-owned OnvifController in resources["onvif_controller"]; the host must close it'
            )
        target = OnvifTarget(
            camera_ip,
            camera_port,
            camera_username,
            camera_password,
            scheme=camera_scheme,
            timeout=request_timeout,
            profile_index=profile_index,
        )
        options = TrackingOptions(
            movement_type=movement_type,
            default_position_preset=default_position_preset,
            zoom_if_able=zoom_if_able,
            follow_tracker=follow_tracker,
            dead_zone=dead_zone,
            camera_update_rate_limit=camera_update_rate_limit,
            flip_y_movement=flip_y_movement,
            flip_x_movement=flip_x_movement,
            move_to_position_after_idle_seconds=move_to_position_after_idle_seconds,
            pid_kp=pid_kp,
            pid_ki=pid_ki,
            pid_kd=pid_kd,
            minimum_camera_speed=minimum_camera_speed,
            simulate_variable_speed=simulate_variable_speed,
        )
        result = self._controller.process(predictions, target=target, options=options)
        return result
