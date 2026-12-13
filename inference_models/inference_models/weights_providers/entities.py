from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple, Union

from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from inference_models.models.auto_loaders.entities import BackendType


class PackageSourceType(str, Enum):
    PLATFORM = "platform"
    LOCAL_CACHE = "local_cache"


class Quantization(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class FileDownloadSpecs:
    download_url: str
    file_handle: str
    md5_hash: Optional[str] = field(default=None)


@dataclass(frozen=True)
class LocalFileArtefactSpecs:
    file_handle: str
    md5_hash: str


PackageArtefactSpec = Union[FileDownloadSpecs, LocalFileArtefactSpecs]


@dataclass(frozen=True)
class ServerEnvironmentRequirements:
    cuda_device_cc: Version
    cuda_device_name: str
    driver_version: Optional[Version]
    cuda_version: Optional[Version]
    trt_version: Optional[Version]
    os_version: Optional[str]

    def __str__(self) -> str:
        return (
            f"Server(device={self.cuda_device_name}, cc={self.cuda_device_cc}, "
            f"os={self.os_version}, driver={self.driver_version}, cu={self.cuda_version}, "
            f"trt={self.trt_version})"
        )


@dataclass(frozen=True)
class JetsonEnvironmentRequirements:
    cuda_device_cc: Version
    cuda_device_name: str
    l4t_version: Version
    jetson_product_name: Optional[str]
    cuda_version: Optional[Version]
    trt_version: Optional[Version]
    driver_version: Optional[Version]

    def __str__(self) -> str:
        return (
            f"Jetson(device={self.cuda_device_name}, cc={self.cuda_device_cc}, "
            f"l4t={self.l4t_version}, product={self.jetson_product_name}, cu={self.cuda_version}, "
            f"trt={self.trt_version}, driver={self.driver_version})"
        )


@dataclass(frozen=True)
class TRTPackageDetails:
    min_dynamic_batch_size: Optional[int] = field(default=None)
    opt_dynamic_batch_size: Optional[int] = field(default=None)
    max_dynamic_batch_size: Optional[int] = field(default=None)
    same_cc_compatible: bool = field(default=False)
    trt_forward_compatible: bool = field(default=False)
    trt_lean_runtime_excluded: bool = field(default=False)

    def __str__(self):
        return (
            f"TRTPackageDetails("
            f"dynamic_batch=({self.min_dynamic_batch_size}/{self.opt_dynamic_batch_size}/{self.max_dynamic_batch_size}), "
            f"same_cc_compatible={self.same_cc_compatible}, "
            f"trt_forward_compatible={self.trt_forward_compatible}, "
            f"trt_lean_runtime_excluded={self.trt_lean_runtime_excluded})"
        )


@dataclass(frozen=True)
class ONNXPackageDetails:
    opset: int
    incompatible_providers: Optional[List[str]] = field(default=None)


@dataclass(frozen=True)
class TorchScriptPackageDetails:
    supported_device_types: Set[str]
    torch_version: Version
    torch_vision_version: Optional[Version] = field(default=None)


class RecommendedParameters(BaseModel):
    """
    Model-level inference parameters derived from model_eval. Field names
    mirror the inference parameters they recommend (e.g. `confidence` → the
    `confidence` request parameter). Unknown keys are dropped for forward
    compat with future eval outputs.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="ignore",
        populate_by_name=True,
        alias_generator=to_camel,
    )

    confidence: Optional[float] = None
    # Per-class F1-optimal thresholds keyed by class name. Inference uses these
    # in preference to `confidence` when available, falling back to `confidence`
    # for any class not present in the map.
    per_class_confidence: Optional[Dict[str, float]] = None


def _ceil_div(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


class MemoryProfile(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="ignore",
        populate_by_name=True,
        alias_generator=to_camel,
    )

    peak_vram_mb: Dict[int, int] = Field(default_factory=dict)

    def vram_for_batch(self, batch_size: int) -> Optional[int]:
        if not self.peak_vram_mb:
            return None
        keys = sorted(self.peak_vram_mb)
        values = self.peak_vram_mb
        if batch_size > keys[-1]:
            last = keys[-1]
            if len(keys) == 1:
                if last <= 0:
                    return values[last]
                return _ceil_div(values[last] * batch_size, last)
            previous = keys[-2]
            extra = _ceil_div(
                (values[last] - values[previous]) * (batch_size - last),
                last - previous,
            )
            return values[last] + max(extra, 0)
        return values[next(key for key in keys if key >= batch_size)]


@dataclass(frozen=True)
class ModelPackageMetadata:
    package_id: str
    backend: BackendType
    package_artefacts: List[PackageArtefactSpec]
    package_source: PackageSourceType = field(default=PackageSourceType.PLATFORM)
    quantization: Optional[Quantization] = field(default=None)
    dynamic_batch_size_supported: Optional[bool] = field(default=None)
    static_batch_size: Optional[int] = field(default=None)
    trt_package_details: Optional[TRTPackageDetails] = field(default=None)
    onnx_package_details: Optional[ONNXPackageDetails] = field(default=None)
    torch_script_package_details: Optional[TorchScriptPackageDetails] = field(
        default=None
    )
    trusted_source: bool = field(default=False)
    environment_requirements: Optional[
        Union[ServerEnvironmentRequirements, JetsonEnvironmentRequirements]
    ] = field(default=None)
    model_features: Optional[dict] = field(default=None)
    recommended_parameters: Optional[RecommendedParameters] = field(default=None)
    # Model id whose on-disk cache directory holds this package. Set for
    # locally-discovered packages whose cache slug differs from the requested
    # (alias) model id so loading resolves the correct directory.
    cache_model_id: Optional[str] = field(default=None)
    memory_profile: MemoryProfile = field(default_factory=MemoryProfile)

    def get_summary(self) -> str:
        return (
            f"ModelPackageMetadata(package_id={self.package_id}, backend={self.backend.value}, quantization={self.quantization} "
            f"dynamic_batch_size_supported={self.dynamic_batch_size_supported}, "
            f"static_batch_size={self.static_batch_size}, trt_package_details={self.trt_package_details}, "
            f"environment_requirements={self.environment_requirements}, model_features={self.model_features})"
        )

    def get_dynamic_batch_boundaries(self) -> Tuple[int, int]:
        if not self.specifies_dynamic_batch_boundaries():
            raise RuntimeError(
                "Requested dynamic batch boundaries from model package that does not support dynamic batches."
            )
        values = []
        if self.trt_package_details.min_dynamic_batch_size is not None:
            values.append(self.trt_package_details.min_dynamic_batch_size)
        if self.trt_package_details.opt_dynamic_batch_size is not None:
            values.append(self.trt_package_details.opt_dynamic_batch_size)
        if self.trt_package_details.max_dynamic_batch_size is not None:
            values.append(self.trt_package_details.max_dynamic_batch_size)
        return min(values), max(values)

    def specifies_dynamic_batch_boundaries(self) -> bool:
        if not self.dynamic_batch_size_supported:
            return False
        if self.trt_package_details is None:
            return False
        return (
            self.trt_package_details.min_dynamic_batch_size is not None
            or self.trt_package_details.opt_dynamic_batch_size is not None
            or self.trt_package_details.max_dynamic_batch_size is not None
        )


class ModelDependency(BaseModel):
    name: str
    model_id: str
    model_package_id: Optional[str] = Field(default=None)


@dataclass(frozen=True)
class ModelMetadata:
    model_id: str
    model_architecture: str
    model_packages: List[ModelPackageMetadata]
    task_type: Optional[str] = field(default=None)
    model_variant: Optional[str] = field(default=None)
    model_dependencies: Optional[List[ModelDependency]] = field(default=None)
    recommended_parameters: Optional[RecommendedParameters] = field(default=None)
