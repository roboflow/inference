"""Camera connection contracts, validation and ONVIF transport."""

import logging
import math
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Literal, Protocol, Union
from urllib.parse import urlsplit
from roboflow_workflows.v2.data.secrets import Secret


class OnvifError(RuntimeError):
    """A sanitized camera operation or host-lifecycle failure."""


class _DriverUnavailable(OnvifError):
    pass


class _TransportCloseError(OnvifError):
    pass


_LOCAL_DIAGNOSTICS = {
    "reopen": "camera port cannot be reopened",
    "remote_wsdl": "remote ONVIF WSDL loading is disabled",
    "service_address": "camera advertised an invalid ONVIF service address",
    "profile": "camera has no media profile at profile_index",
    "preset": "camera does not advertise the requested preset; "
    "check default_position_preset",
    "root_geometry": "tracking requires root frame geometry in image_metadata",
    "box": "tracking requires finite ordered bounding boxes",
}


class _LocalFailure(OnvifError):
    """A local check failed; the message comes only from ``_LOCAL_DIAGNOSTICS``."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__("ONVIF " + _LOCAL_DIAGNOSTICS[reason])


@dataclass(frozen=True, repr=False)
class OnvifTarget:
    """Immutable connection identity; representation never contains credentials.

    Args:
        host: Camera hostname or IP, without URL credentials or path.
        port: ONVIF device-service port.
        username: Camera account.
        password: Plaintext or a Secret; revealed only on enabled use.
        scheme: HTTP or HTTPS. HTTPS verifies certificates.
        timeout: Per-I/O HTTP timeout in seconds; not a shutdown deadline.
        profile_index: Media profile selected from GetProfiles.
    """

    host: str
    port: int
    username: str = field(repr=False)
    password: Union[str, Secret] = field(repr=False)
    scheme: Literal["http", "https"] = "http"
    timeout: float = 10.0
    profile_index: int = 0

    def __post_init__(self):
        if not self.host or any(c in self.host for c in "/@?#"):
            raise ValueError(
                "ONVIF host must be a hostname or IP, without URL credentials"
            )
        if self.scheme not in ("http", "https") or not 1 <= self.port <= 65535:
            raise ValueError("ONVIF requires an HTTP(S) scheme and port 1..65535")
        if (
            not math.isfinite(self.timeout)
            or self.timeout <= 0
            or self.profile_index < 0
        ):
            raise ValueError(
                "ONVIF timeout must be positive and profile_index nonnegative"
            )

    def __repr__(self):
        return "OnvifTarget(<connection identity>)"

    def _identity(self):
        password = (
            self.password.reveal()
            if isinstance(self.password, Secret)
            else self.password
        )
        return (
            self.host,
            self.port,
            self.username,
            password,
            self.scheme,
            self.timeout,
            self.profile_index,
        )


@dataclass(frozen=True)
class TrackingOptions:
    """Validated motion settings, snapshotted for one admitted frame.

    Args:
        movement_type: Follow or Go To Preset.
        default_position_preset: Camera preset name.
        zoom_if_able: Enable centering followed by zoom.
        follow_tracker: Retain a selected tracker ID until it disappears.
        dead_zone: Root-frame pixel tolerance around center.
        camera_update_rate_limit: Minimum command interval, milliseconds.
        flip_y_movement: Reverse vertical movement.
        flip_x_movement: Reverse horizontal movement.
        move_to_position_after_idle_seconds: Idle delay; zero disables it.
        pid_kp: Proportional gain.
        pid_ki: Integral gain.
        pid_kd: Derivative gain.
        minimum_camera_speed: Minimum nonzero speed before relative-axis scaling.
        simulate_variable_speed: Approximate speed with signed full-speed pulses.
    """

    movement_type: Literal["Follow", "Go To Preset"] = "Follow"
    default_position_preset: str = ""
    zoom_if_able: bool = False
    follow_tracker: bool = True
    dead_zone: int = 50
    camera_update_rate_limit: int = 250
    flip_y_movement: bool = True
    flip_x_movement: bool = False
    move_to_position_after_idle_seconds: float = 0
    pid_kp: float = 0.25
    pid_ki: float = 0
    pid_kd: float = 1
    minimum_camera_speed: float = 0.05
    simulate_variable_speed: bool = False

    def __post_init__(self):
        numbers = (
            self.dead_zone,
            self.camera_update_rate_limit,
            self.move_to_position_after_idle_seconds,
            self.pid_kp,
            self.pid_ki,
            self.pid_kd,
            self.minimum_camera_speed,
        )
        if not all(math.isfinite(v) and v >= 0 for v in numbers):
            raise ValueError("ONVIF movement settings must be finite and nonnegative")
        if self.minimum_camera_speed > 1:
            raise ValueError("minimum_camera_speed must be at most 1")
        if self.movement_type not in ("Follow", "Go To Preset"):
            raise ValueError("Unknown ONVIF movement_type")
        if (
            self.movement_type == "Go To Preset"
            or self.move_to_position_after_idle_seconds
        ) and not self.default_position_preset:
            raise ValueError("ONVIF preset movement requires default_position_preset")


class CameraPort(Protocol):
    """Async camera operations, exclusively owned and serialized by the controller.

    ``open`` may fail after partial acquisition; ``close`` must release every
    acquired client even then. ``move`` receives normalized velocities in [-1,1].
    Implementations must await their operations and not leave detached work.
    """

    supports_zoom: bool

    async def open(self) -> None:
        """Acquire and configure the camera; partial acquisition remains owned."""
        ...

    async def move(self, x: float, y: float, z: float) -> None:
        """Send normalized pan, tilt and zoom velocities."""
        ...

    async def stop(self) -> None:
        """Attempt the ONVIF Stop operation on all supported axes."""
        ...

    async def preset(self, name: str) -> None:
        """Move to a named preset, failing if it is absent."""
        ...

    async def close(self) -> None:
        """Close all acquired transports, including partially configured ones."""
        ...


class _TransportDiagnostics(logging.LoggerAdapter):
    """Replace SDK wire diagnostics with value-free events for this transport.

    Never forward SDK text, URLs, XML, headers, extra fields or exception info.
    The underlying logger stays untouched, including for concurrent clients.
    """

    def log(self, level, msg, *args, **kwargs):
        if not self.isEnabledFor(level):
            return

        if msg == "HTTP Post to %s:\n%s":
            self.logger.log(level, "ONVIF transport request")
        elif (
            msg == "HTTP Response from %s (status: %d):\n%s"
            and len(args) == 3
            and type(args[1]) is int
        ):
            self.logger.log(level, "ONVIF transport response (status: %d)", args[1])
        else:
            self.logger.log(level, "ONVIF transport diagnostic")


class OnvifCameraPort:
    """Service-level adapter using installed ONVIF WSDLs, Zeep and HTTPX.

    Unlike onvif-zeep-async 2.0.0's ONVIFCamera/ONVIFService constructors, this
    adapter owns both HTTP clients before WSDL setup, leaves proxy environment
    variables unchanged, disables environment proxy discovery, and closes both
    clients on every setup/command/shutdown outcome. WSDL loads are local-only.
    Transport diagnostics contain only events and integer response statuses,
    never wire contents, addresses or exception text. Other clients keep their
    logging configuration. Optional drivers load at ``open``; construction does no I/O.

    Args:
        target: Immutable camera connection configuration.
    """

    def __init__(self, target: OnvifTarget):
        self._target = target
        self._async_client = None
        self._wsdl_client = None
        self._transport = None
        self._ptz = None
        self._profile = None
        self._limits = None
        self._presets = {}
        self._closed = False
        self.supports_zoom = False

    async def open(self) -> None:
        """Discover services, profile, velocity ranges and named presets.

        Raises:
            OnvifError: If optional drivers are unavailable, an advertised service
                address is invalid or ``profile_index`` has no media profile.
        """
        if self._closed or self._async_client is not None:
            raise _LocalFailure("reopen")
        try:
            import httpx
            from zeep import AsyncClient, Settings
            from zeep.proxy import AsyncServiceProxy
            from zeep.transports import AsyncTransport
            from zeep.wsse.username import UsernameToken

            distribution = metadata.distribution("onvif-zeep-async")
        except (ImportError, metadata.PackageNotFoundError):
            raise _DriverUnavailable(
                "ONVIF requires onvif-zeep-async==2.0.0 and its httpx/zeep dependencies"
            ) from None

        class LocalWsdlTransport(AsyncTransport):
            def load(self, url):
                if urlsplit(str(url)).scheme not in ("", "file"):
                    raise _LocalFailure("remote_wsdl")
                return super().load(url)

        target = self._target
        self._async_client = httpx.AsyncClient(timeout=target.timeout, trust_env=False)
        self._wsdl_client = httpx.Client(timeout=target.timeout, trust_env=False)
        self._transport = LocalWsdlTransport(
            client=self._async_client, wsdl_client=self._wsdl_client
        )
        self._transport.logger = _TransportDiagnostics(self._transport.logger, {})
        password = target._identity()[3]
        auth = UsernameToken(target.username, password, use_digest=True)

        def service(filename, namespace, binding, address):
            parsed = urlsplit(address)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username
                or parsed.password
            ):
                raise _LocalFailure("service_address")
            wsdl = Path(distribution.locate_file("onvif/wsdl")) / filename
            client = AsyncClient(
                str(wsdl),
                transport=self._transport,
                wsse=auth,
                settings=Settings(strict=False),
            )
            proxy = AsyncServiceProxy(
                client,
                client.wsdl.bindings[f"{{{namespace}}}{binding}"],
                address=address,
            )
            return proxy

        host = target.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        device = service(
            "devicemgmt.wsdl",
            "http://www.onvif.org/ver10/device/wsdl",
            "DeviceBinding",
            f"{target.scheme}://{host}:{target.port}/onvif/device_service",
        )
        capabilities = await device.GetCapabilities(Category="All")
        media = service(
            "media.wsdl",
            "http://www.onvif.org/ver10/media/wsdl",
            "MediaBinding",
            capabilities.Media.XAddr,
        )
        self._ptz = service(
            "ptz.wsdl",
            "http://www.onvif.org/ver20/ptz/wsdl",
            "PTZBinding",
            capabilities.PTZ.XAddr,
        )
        profiles = await media.GetProfiles()
        if target.profile_index >= len(profiles or ()):
            raise _LocalFailure("profile")
        profile = profiles[target.profile_index]
        # Set the token before options discovery: close can Stop after a partial setup.
        self._profile = profile.token
        options = await self._ptz.GetConfigurationOptions(
            ConfigurationToken=profile.PTZConfiguration.token
        )
        pan = options.Spaces.ContinuousPanTiltVelocitySpace[0]
        zoom = options.Spaces.ContinuousZoomVelocitySpace
        self._limits = (
            (pan.XRange.Min, pan.XRange.Max),
            (pan.YRange.Min, pan.YRange.Max),
            (zoom[0].XRange.Min, zoom[0].XRange.Max) if zoom else None,
        )
        self.supports_zoom = self._limits[2] is not None
        self._presets = {
            preset.Name: preset.token
            for preset in await self._ptz.GetPresets(ProfileToken=self._profile)
        }

    async def move(self, x: float, y: float, z: float) -> None:
        """Scale each normalized axis with its own sign and camera limits.

        Args:
            x: Pan velocity in [-1, 1].
            y: Tilt velocity in [-1, 1].
            z: Zoom velocity in [-1, 1]; ignored if unsupported.
        """
        velocities = []
        for value, limits in zip((x, y, z), self._limits):
            velocities.append(
                0.0 if limits is None else value * abs(limits[0 if value < 0 else 1])
            )
        velocity = {"PanTilt": {"x": velocities[0], "y": velocities[1]}}
        if self._limits[2] is not None:
            velocity["Zoom"] = {"x": velocities[2]}
        await self._ptz.ContinuousMove(ProfileToken=self._profile, Velocity=velocity)

    async def stop(self) -> None:
        """Attempt Stop when a media profile was acquired, including partial setup."""
        if self._profile is not None:
            await self._ptz.Stop(
                ProfileToken=self._profile,
                PanTilt=True,
                Zoom=self.supports_zoom if self._limits is not None else True,
            )

    async def preset(self, name: str) -> None:
        """Move to a discovered preset.

        Args:
            name: Exact preset name.

        Raises:
            OnvifError: If the camera did not advertise that preset.
        """
        if name not in self._presets:
            raise _LocalFailure("preset")
        await self._ptz.GotoPreset(
            ProfileToken=self._profile, PresetToken=self._presets[name]
        )

    async def close(self) -> None:
        """Attempt both client closes even if the first fails; never reopen."""
        if self._closed:
            return
        self._closed = True
        failures = []
        if self._async_client is not None:
            try:
                await self._async_client.aclose()
            except BaseException as error:
                failures.append("async HTTP: " + type(error).__name__)
        if self._wsdl_client is not None:
            try:
                self._wsdl_client.close()
            except BaseException as error:
                failures.append("WSDL HTTP: " + type(error).__name__)
        if failures:
            raise _TransportCloseError(
                "ONVIF client close failed (" + "; ".join(failures) + ")"
            )
