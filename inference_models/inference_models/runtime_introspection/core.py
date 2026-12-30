import ctypes
import importlib.metadata as importlib_metadata
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from functools import cache
from typing import List, Optional, Set, Tuple

import torch
from packaging.version import InvalidVersion, Version

from inference_models.configuration import L4T_VERSION, RUNNING_ON_JETSON
from inference_models.errors import JetsonTypeResolutionError, RuntimeIntrospectionError
from inference_models.logger import LOGGER
from inference_models.utils.environment import str2bool

JETSON_DEVICES_TABLE = [
    "NVIDIA Jetson Orin Nano",
    "NVIDIA Jetson Orin NX",
    "NVIDIA Jetson AGX Orin",
    "NVIDIA Jetson IGX Orin",
    "NVIDIA Jetson Xavier NX",
    "NVIDIA Jetson AGX Xavier Industrial",
    "NVIDIA Jetson AGX Xavier",
    "NVIDIA Jetson Nano",
    "NVIDIA Jetson TX2",
]


@dataclass(frozen=True)
class RuntimeXRayResult:
    gpu_available: bool
    gpu_devices: List[str]
    gpu_devices_cc: List[Version]
    driver_version: Optional[Version]
    cuda_version: Optional[Version]
    trt_version: Optional[Version]
    jetson_type: Optional[str]
    l4t_version: Optional[Version]
    os_version: Optional[str]
    torch_available: bool
    torch_version: Optional[Version]
    torchvision_version: Optional[Version]
    onnxruntime_version: Optional[Version]
    available_onnx_execution_providers: Optional[Set[str]]
    hf_transformers_available: bool
    trt_python_package_available: bool
    coremltools_version: Optional[Version] = None

    def __str__(self) -> str:
        gpu_devices_str = ", ".join(self.gpu_devices)
        onnx_execution_providers = (
            sorted(self.available_onnx_execution_providers)
            if self.available_onnx_execution_providers is not None
            else None
        )
        return (
            f"RuntimeXRayResult(gpu_available={self.gpu_available}, gpu_devices=[{gpu_devices_str}], "
            f"gpu_devices_cc={self.gpu_devices_cc}, gpu_driver={self.driver_version}, "
            f"cuda_version={self.cuda_version}, trt_version={self.trt_version}, "
            f"jetson_type={self.jetson_type}, l4t_version={self.l4t_version}, os_version={self.os_version}, "
            f"torch_available={self.torch_available}, onnxruntime_version={self.onnxruntime_version}, "
            f"available_onnx_execution_providers={onnx_execution_providers}, hf_transformers_available={self.hf_transformers_available}, "
            f"trt_python_package_available={self.trt_python_package_available}, torch_version={self.torch_version}, "
            f"torchvision_version={self.torchvision_version}, coremltools_version={self.coremltools_version})"
        )


@cache
def x_ray_runtime_environment() -> RuntimeXRayResult:
    """Inspect the runtime environment and available hardware/software.

    Performs comprehensive introspection of the system to detect available GPUs,
    CUDA/TensorRT versions, installed ML frameworks, and execution providers.
    This is useful for debugging model loading issues and understanding what
    backends are available.

    The function is cached, so subsequent calls return the same result without
    re-inspecting the environment.

    Returns:
        RuntimeXRayResult: Dataclass containing:

            - gpu_available (bool): Whether any GPU is available

            - gpu_devices (List[str]): Names of available GPU devices

            - gpu_devices_cc (List[Version]): Compute capability versions

            - driver_version (Optional[Version]): NVIDIA driver version

            - cuda_version (Optional[Version]): CUDA runtime version

            - trt_version (Optional[Version]): TensorRT version

            - jetson_type (Optional[str]): Jetson device type (if running on Jetson)

            - l4t_version (Optional[Version]): L4T version (Jetson only)

            - os_version (Optional[str]): Operating system version

            - torch_available (bool): Whether PyTorch is installed

            - torch_version (Optional[Version]): PyTorch version

            - torchvision_version (Optional[Version]): Torchvision version

            - onnxruntime_version (Optional[Version]): ONNX Runtime version

            - available_onnx_execution_providers (Optional[Set[str]]): Available ONNX EPs

            - hf_transformers_available (bool): Whether Hugging Face Transformers is installed

            - trt_python_package_available (bool): Whether TensorRT Python package is installed

    Examples:
        Inspect runtime environment:

        >>> from inference_models.developer_tools import x_ray_runtime_environment
        >>>
        >>> env = x_ray_runtime_environment()
        >>> print(f"GPU available: {env.gpu_available}")
        >>> print(f"GPU devices: {env.gpu_devices}")
        >>> print(f"CUDA version: {env.cuda_version}")
        >>> print(f"PyTorch available: {env.torch_available}")
        >>> print(f"ONNX providers: {env.available_onnx_execution_providers}")

        Check for specific capabilities:

        >>> env = x_ray_runtime_environment()
        >>> if env.gpu_available and env.cuda_version:
        ...     print("CUDA is available, can use GPU models")
        >>> if "CUDAExecutionProvider" in (env.available_onnx_execution_providers or []):
        ...     print("ONNX CUDA execution provider available")

        Debug model loading issues:

        >>> from inference_models import AutoModel
        >>> from inference_models.developer_tools import x_ray_runtime_environment
        >>>
        >>> try:
        ...     model = AutoModel.from_pretrained("yolov8n-640", device="cuda")
        ... except Exception as e:
        ...     print(f"Model loading failed: {e}")
        ...     env = x_ray_runtime_environment()
        ...     print(f"Environment info: {env}")

    See Also:
        - `AutoModel.describe_compute_environment()`: Higher-level environment inspection
    """
    trt_version = get_trt_version()
    cuda_version = get_cuda_version()
    jetson_type, l4t_version, os_version, driver_version = None, None, None, None
    if is_running_on_jetson():
        jetson_type = get_jetson_type()
        l4t_version = get_l4t_version()
    else:
        os_version = get_os_version()
    driver_version = get_driver_version()
    gpu_devices = get_available_gpu_devices()
    ensure_jetson_l4t_declared_for_jetson_hardware(
        gpu_devices=gpu_devices,
        l4t_version=l4t_version,
    )
    gpu_devices_cc = get_available_gpu_devices_cc()
    torch_available = is_torch_available()
    torch_version = get_torch_version()
    torchvision_version = get_torchvision_version()
    onnx_info = get_onnxruntime_info()
    if onnx_info:
        onnxruntime_version, available_onnx_execution_providers = onnx_info
    else:
        onnxruntime_version, available_onnx_execution_providers = None, None
    hf_transformers_available = is_hf_transformers_available()
    trt_python_package_available = is_trt_python_package_available()
    coremltools_version = get_coreml_runtime_version()
    return RuntimeXRayResult(
        gpu_available=len(gpu_devices) > 0,
        gpu_devices=gpu_devices,
        gpu_devices_cc=gpu_devices_cc,
        driver_version=driver_version,
        cuda_version=cuda_version,
        trt_version=trt_version,
        jetson_type=jetson_type,
        l4t_version=l4t_version,
        os_version=os_version,
        torch_available=torch_available,
        torch_version=torch_version,
        torchvision_version=torchvision_version,
        onnxruntime_version=onnxruntime_version,
        available_onnx_execution_providers=available_onnx_execution_providers,
        hf_transformers_available=hf_transformers_available,
        trt_python_package_available=trt_python_package_available,
        coremltools_version=coremltools_version,
    )


@cache
def is_running_on_jetson() -> bool:
    if RUNNING_ON_JETSON is not None:
        return str2bool(value=RUNNING_ON_JETSON, variable_name="RUNNING_ON_JETSON")
    return get_jetson_type() is not None


@cache
def get_available_gpu_devices() -> List[str]:
    num_devices = torch.cuda.device_count()
    result = []
    for i in range(num_devices):
        device_name = torch.cuda.get_device_name(i)
        result.append(device_name.replace(" ", "-").lower())
    return result


@cache
def get_available_gpu_devices_cc() -> List[Version]:
    num_devices = torch.cuda.device_count()
    result = []
    for i in range(num_devices):
        device_cc_raw = torch.cuda.get_device_capability(i)
        result.append(Version(f"{device_cc_raw[0]}.{device_cc_raw[1]}"))
    return result


@cache
def get_cuda_version() -> Optional[Version]:
    """Best-effort "usable" CUDA version for this environment.

    Two distinct questions are at play here:

    * runtime / toolkit version  -> which CUDA the app links / ships
      (``cuda-cudart`` package, ``cudaRuntimeGetVersion``, or ``torch.version.cuda``);
    * driver-supported version   -> the highest CUDA the installed driver can run
      (``cudaDriverGetVersion``). This is NOT the ``550.xx`` / L4T driver-module
      number reported by :func:`get_driver_version`.

    The classic CUDA compatibility rule is ``driver_supported >= runtime``; otherwise
    calls needing newer driver features fail with ``cudaErrorInsufficientDriver`` (35).
    The effective usable ceiling is therefore the lower of the two. On Jetson there is
    no CUDA forward-compatibility package (the JetPack toolkit and L4T driver are
    coupled), so this ``min()`` is exact. We log a warning on the ``runtime > driver``
    mismatch because in that regime the app does NOT silently degrade to the lower
    level -- it errors.
    """
    runtime_version = _get_runtime_cuda_version()
    driver_supported_version = _get_cuda_driver_supported_version()
    if runtime_version is not None and driver_supported_version is not None:
        # Compare at major.minor granularity only. CUDA compatibility is decided at the
        # minor-version level, and the runtime version often carries a packaging suffix
        # (e.g. dpkg "11.4.298.post1") that would otherwise read as "newer" than a
        # driver-supported "11.4" and raise a spurious mismatch.
        if _major_minor(runtime_version) > _major_minor(driver_supported_version):
            LOGGER.warning(
                "CUDA runtime/toolkit version (%s) is newer than the maximum CUDA "
                "version supported by the installed driver (%s). CUDA calls requiring "
                "newer driver features will fail with cudaErrorInsufficientDriver (35). "
                "Reporting the lower, driver-supported version as the usable CUDA version.",
                runtime_version,
                driver_supported_version,
            )
            return driver_supported_version
        return runtime_version
    return runtime_version if runtime_version is not None else driver_supported_version


def _get_runtime_cuda_version() -> Optional[Version]:
    cuda_version = _get_cuda_version_loading_shared_library()
    if cuda_version is not None:
        return cuda_version
    cuda_version = _get_cuda_version_with_dpkg()
    if cuda_version is not None:
        return cuda_version
    return _get_cuda_version_from_torch()


def _get_cuda_driver_supported_version() -> Optional[Version]:
    """Highest CUDA version the installed driver supports (``cudaDriverGetVersion``).

    Lives in ``libcudart`` alongside ``cudaRuntimeGetVersion``, so it reuses the same
    library and needs no GPU context. ``cudaDriverGetVersion`` yields ``0`` when no
    usable driver is present -- treated here as "unknown" (``None``)."""
    try:
        lib = ctypes.CDLL("libcudart.so")  # resolves via loader / LD_LIBRARY_PATH
        v = ctypes.c_int()
        return_value = lib.cudaDriverGetVersion(ctypes.byref(v))
        if return_value != 0 or v.value == 0:
            return None
        major, minor, patch = v.value // 1000, (v.value % 1000) // 10, v.value % 10
        return Version(f"{major}.{minor}.{patch}")
    except Exception:
        return None


def _major_minor(version: Version) -> Tuple[int, int]:
    """``(major, minor)`` of a version, ignoring patch/packaging suffixes — the
    granularity at which CUDA runtime/driver compatibility is decided."""
    return version.major, version.minor


def _get_cuda_version_with_dpkg() -> Optional[Version]:
    try:
        result = subprocess.run(
            "dpkg -l | grep cuda-cudart", shell=True, capture_output=True, text=True
        )
        if result.returncode != 0:
            return None
        result_chunks = result.stdout.strip().split(os.linesep)[0].split()
        return Version(result_chunks[2])
    except Exception:
        return None


def _get_cuda_version_loading_shared_library() -> Optional[Version]:
    try:
        lib = ctypes.CDLL("libcudart.so")  # resolves via loader / LD_LIBRARY_PATH
        # 1. Authoritative: ask the loaded runtime
        v = ctypes.c_int()
        return_value = lib.cudaRuntimeGetVersion(ctypes.byref(v))
        if return_value != 0:
            return None
        major, minor, patch = v.value // 1000, (v.value % 1000) // 10, v.value % 10
        return Version(f"{major}.{minor}.{patch}")
    except Exception:
        return None


def _get_cuda_version_from_torch() -> Optional[Version]:
    try:
        return Version(torch.version.cuda)
    except Exception:
        return None


@cache
def get_trt_version() -> Optional[Version]:
    trt_version = get_trt_version_from_libnvinfer()
    if trt_version is not None:
        return trt_version
    try:
        try:
            import tensorrt as trt
        except ImportError:
            import tensorrt_lean as trt

        return Version(trt.__version__)
    except Exception:
        return None


@cache
def get_trt_version_from_libnvinfer() -> Optional[Version]:
    try:
        result = subprocess.run(
            "dpkg -l | grep libnvinfer-bin", shell=True, capture_output=True, text=True
        )
        if result.returncode != 0:
            return None
        result_chunks = result.stdout.strip().split()
        libraries_versions = result_chunks[2].split("+cuda")
        return Version(libraries_versions[0])
    except Exception:
        return None


@cache
def get_jetson_type() -> Optional[str]:
    declared_json_module = os.getenv("JETSON_MODULE")
    if declared_json_module:
        return resolve_jetson_type(jetson_module_name=declared_json_module)
    jetson_type_from_hardware_inspection = get_jetson_type_from_hardware_inspection()
    if jetson_type_from_hardware_inspection:
        return jetson_type_from_hardware_inspection
    return get_jetson_type_from_device_tree()


def get_jetson_type_from_hardware_inspection() -> Optional[str]:
    try:
        result = subprocess.run(
            "lshw | grep 'product: NVIDIA Jetson'",
            shell=True,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return None
        for result_line in result.stdout.strip().split("\n"):
            start_idx = result_line.find("NVIDIA")
            end_idx = result_line.find("HDA")
            if start_idx < 0 or end_idx < 0:
                continue
            jetson_type = result_line[start_idx:end_idx].strip()
            return resolve_jetson_type(jetson_module_name=jetson_type)
        return None
    except Exception:
        return None


def get_jetson_type_from_device_tree() -> Optional[str]:
    try:
        with open("/proc/device-tree/model") as f:
            model_headline = f.read().strip().split("\n")[0]
            return resolve_jetson_type(jetson_module_name=model_headline)
    except Exception:
        return None


def resolve_jetson_type(jetson_module_name: str) -> str:
    for jetson_device in JETSON_DEVICES_TABLE:
        if jetson_module_name.startswith(jetson_device):
            return jetson_device.replace(" ", "-").lower()
    raise JetsonTypeResolutionError(
        message=f"Could not resolve jetson type. Value found in environment: {jetson_module_name}",
        help_url="https://inference-models.roboflow.com/errors/package-negotiation/#jetsontyperesolutionerror",
    )


@cache
def get_l4t_version() -> Optional[Version]:
    if L4T_VERSION:
        return Version(L4T_VERSION)
    return get_l4t_version_from_tegra_release()


def get_l4t_version_from_tegra_release() -> Optional[Version]:
    try:
        with open("/etc/nv_tegra_release") as f:
            file_header = f.readline()
            match = re.search(r"R(\d+).*REVISION:\s*([\d.]+)", file_header)
            if match:
                major = match.group(1)
                minor_patch = match.group(2)
                return Version(f"{major}.{minor_patch}")
            return None
    except Exception:
        return None


@cache
def get_os_version() -> Optional[str]:
    system = platform.system().lower()
    if system == "linux":
        return get_linux_os_version()
    elif system == "darwin":
        return platform.platform().lower()
    elif system == "windows":
        return platform.platform().lower()
    return None


def get_linux_os_version() -> Optional[str]:
    os_version_from_os_release = get_linux_os_from_os_release()
    if os_version_from_os_release:
        return os_version_from_os_release
    return platform.platform().lower()


def get_linux_os_from_os_release() -> Optional[str]:
    try:
        with open("/etc/os-release") as f:
            data = dict(line.strip().split("=", 1) for line in f if "=" in line)
        distro_name = data["NAME"].strip('"')
        version_id = data["VERSION_ID"].strip('"')
        return f"{distro_name}-{version_id}".lower()
    except Exception:
        return None


@cache
def get_driver_version() -> Optional[Version]:
    try:
        with open("/proc/driver/nvidia/version") as f:
            head_line = f.readline()
        match = re.search(r"\b(\d+(\.\d+){1,2})\b", head_line)
        if match:
            return Version(match.group(1))
    except Exception:
        pass
    # `/proc/driver/nvidia/version` is only created by the NVIDIA (open) kernel
    # module. Tegra/Jetson devices running the legacy `nvgpu` driver never expose
    # it, so fall back to the L4T BSP version, which is the effective GPU driver
    # version on those devices.
    if is_running_on_jetson():
        return get_l4t_version()
    # The file is also missing when the kernel module lives outside of the
    # Linux guest (WSL2, where the GPU is paravirtualised by the Windows
    # driver). NVML still reports the driver version there.
    return get_driver_version_from_nvml()


def get_driver_version_from_nvml() -> Optional[Version]:
    library_name = (
        "nvml.dll" if platform.system().lower() == "windows" else "libnvidia-ml.so.1"
    )
    try:
        nvml = ctypes.CDLL(library_name)
        if nvml.nvmlInit_v2() != 0:
            return None
        try:
            buffer = ctypes.create_string_buffer(96)
            status = nvml.nvmlSystemGetDriverVersion(buffer, ctypes.c_uint(len(buffer)))
            if status != 0:
                return None
            return Version(buffer.value.decode("utf-8").strip())
        finally:
            nvml.nvmlShutdown()
    except Exception:
        return None


@cache
def is_trt_python_package_available() -> bool:
    try:
        try:
            import tensorrt  # noqa: F401
        except ImportError:
            import tensorrt_lean as tensorrt  # noqa: F401

        return True
    except ImportError:
        return False


@cache
def is_torch_available() -> bool:
    try:
        import torch

        return True
    except ImportError:
        return False


@cache
def get_torch_version() -> Optional[Version]:
    try:
        import torch

        version_str = torch.__version__
        if "+" in version_str:
            version_str = version_str.split("+")[0]
        return Version(version_str)
    except ImportError:
        return None
    except InvalidVersion as e:
        LOGGER.warning(f"Could not parse torch version: {e}")
        return None


@cache
def get_torchvision_version() -> Optional[Version]:
    try:
        import torchvision

        version_str = torchvision.__version__
        if "+" in version_str:
            version_str = version_str.split("+")[0]
        return Version(version_str)
    except ImportError:
        return None
    except InvalidVersion as e:
        LOGGER.warning(f"Could not parse torch version: {e}")
        return None


@cache
def get_onnxruntime_info() -> Optional[Tuple[Version, Set[str]]]:
    try:
        import onnxruntime

        available_providers = onnxruntime.get_available_providers()
        return Version(onnxruntime.__version__), available_providers
    except ImportError:
        return None


# Core ML model packages target the iOS 16 / macOS 13 ML Program runtime.
MIN_MACOS_VERSION_FOR_COREML = Version("13.0")
# coremltools' Core ML runtime bindings. Builds without them (e.g. Linux wheels) convert models but cannot run them.
COREML_RUNTIME_LIBRARY_PREFIX = "libcoremlpython"


@cache
def get_coreml_runtime_version() -> Optional[Version]:
    """Return the installed coremltools version when Core ML models can run here, else None.

    Requires macOS 13+ on Apple Silicon (the only platform Core ML models were validated on) and a
    coremltools build that ships its Core ML runtime bindings. Reads package metadata only: importing
    coremltools takes ~1.5 s, which only a Core ML model load should pay.

    Returns:
        Optional[Version]: The coremltools version, or None when Core ML models cannot run here.
    """
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    try:
        if Version(platform.mac_ver()[0]) < MIN_MACOS_VERSION_FOR_COREML:
            return None
        package_files = importlib_metadata.files("coremltools") or []
        if not any(
            f.name.startswith(COREML_RUNTIME_LIBRARY_PREFIX) for f in package_files
        ):
            return None
        coremltools_version = Version(importlib_metadata.version("coremltools"))
    except (importlib_metadata.PackageNotFoundError, InvalidVersion):
        return None

    return coremltools_version


@cache
def is_hf_transformers_available() -> bool:
    try:
        import transformers

        return True
    except ImportError:
        return False


def ensure_jetson_l4t_declared_for_jetson_hardware(
    gpu_devices: List[str],
    l4t_version: Optional[Version],
) -> None:
    # this function is needed to increase likelihood that in cases when
    # runtime x-ray rely on env variables (like when on Jetson in container we
    # cannot inspect hardware in a reliable way) - the xray is correct
    if any(device == "orin" for device in gpu_devices) and l4t_version is None:
        raise RuntimeIntrospectionError(
            message="Inconsistency in environment setup detected - GPU device name indicate that you run the code"
            "on Jetson device, but L4T version cannot be established, which is important for `inference-models` "
            "to work correctly. Please set environment variable `RUNNING_ON_JETSON=True`, as well as "
            "`L4T_VERSION=<your-l4t-version>`. Optionally you may also set `JETSON_MODULE` variable "
            f"to one of the values: {JETSON_DEVICES_TABLE}. If that does not solve your issue - contact "
            f"Roboflow immediately.",
            help_url="https://inference-models.roboflow.com/errors/package-negotiation/#runtimeintrospectionerror",
        )
