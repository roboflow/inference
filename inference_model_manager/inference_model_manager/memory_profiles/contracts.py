"""Memory estimate wire contracts shared by serving and offline publication."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

Identifier = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9_.:-]+$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Positive = Annotated[int, Field(strict=True, gt=0)]
LIMITATIONS = frozenset(
    {
        "sampled_peak",
        "bounded_workload",
        "finite_content_samples",
        "family_template",
        "cross_gpu_transfer",
        "relaxed_environment_match",
        "runtime_version_unvalidated",
        "limited_template_validation",
    }
)


class Contract(BaseModel):
    """Reject unknown fields and implicit scalar coercion at storage boundaries."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


WorkloadValue = str | int | FiniteFloat | bool
Direction = Literal["exact", "higher", "lower"]
HigherAxis = Literal["trainingResolution", "numQueries", "classSlots"]
StructuralTransfer = dict[
    Literal["trainingWidth", "trainingHeight", "numQueries", "classSlots"], Positive
]


def _equal_axis(left, right):
    # Firestore preserves integers and doubles; both represent numeric settings.
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    return type(left) is type(right) and left == right


class Workload(Contract):
    """One joint observation of the effective request inputs."""

    values: dict[Identifier, WorkloadValue] = Field(
        min_length=1, description="All family-owned input and execution settings."
    )


class WorkloadRange(Contract):
    """Inclusive joint bounds, with no implicit priority."""

    id: Identifier = Field(description="Range identifier within its envelope.")
    lower: Workload = Field(description="Inclusive lower values for all parameters.")
    upper: Workload = Field(description="Inclusive upper values for all parameters.")

    def profiled_values(
        self, directions: dict[str, Direction]
    ) -> dict[str, WorkloadValue]:
        """Resolve the joint boundary the producer must measure.

        Args:
            directions: Family policy for every parameter in the range.

        Returns:
            Effective values at the profiled boundary.

        Raises:
            ValueError: If bounds are incomplete, reversed, or incorrectly typed.
        """
        if (
            self.lower.values.keys() != directions.keys()
            or self.upper.values.keys() != directions.keys()
        ):
            raise ValueError("Range must define both bounds for every family parameter")

        boundary = {}
        for key, direction in directions.items():
            low, high = self.lower.values[key], self.upper.values[key]
            if direction == "exact":
                if not _equal_axis(low, high):
                    raise ValueError("Exact parameters require identical bounds")
                boundary[key] = low
            elif (
                direction in ("higher", "lower")
                and type(low) in (float, int)
                and type(high) in (float, int)
                and low <= high
            ):
                boundary[key] = high if direction == "higher" else low
            else:
                raise ValueError(
                    "Directional parameters require ordered numeric bounds"
                )

        return boundary


class Envelope(Contract):
    """Reviewed workload ranges without implicit selection order."""

    id: Identifier = Field(description="Envelope identifier.")
    ranges: list[WorkloadRange] = Field(
        min_length=1, description="Joint workload ranges."
    )

    @model_validator(mode="after")
    def unique_range_ids(self) -> "Envelope":
        """Check each range has an unambiguous identifier.

        Returns:
            The checked envelope.

        Raises:
            ValueError: If a range identifier repeats.
        """
        if len({item.id for item in self.ranges}) != len(self.ranges):
            raise ValueError("Duplicate workload range ID")
        return self


class RuntimeIdentity(Contract):
    """Observed versions of components used by this execution path."""

    components: dict[str, str] = Field(
        description="Selected available runtime probes only."
    )
    inference_models_version: str | None = Field(
        description="Installed distribution version."
    )
    inference_models_build: str | None = Field(
        description="Commit or immutable build identifier."
    )


class Evidence(Contract):
    """Immutable pointer to the producer's verified admission manifest."""

    bucket: str = Field(min_length=1, pattern=r"^\S+$", description="Manifest bucket.")
    object: str = Field(
        min_length=1, pattern=r"\S", description="Manifest object path."
    )
    generation: Annotated[str, Field(pattern=r"^[1-9][0-9]*$")] = Field(
        description="Pinned GCS object generation."
    )
    sha256: Digest = Field(description="SHA256 of the exact manifest bytes.")


class PublishedRange(Contract):
    """Read-only measurement projection for offline coverage planning."""

    template_id: Digest = Field(description="Approved evidence digest.")
    structural_transfer: StructuralTransfer = Field(
        default_factory=dict,
        description="Larger measured structural values, empty for exact coverage.",
    )
    bounds: WorkloadRange = Field(description="One joint applicability range.")
    case_hashes: list[Digest] = Field(
        description="Case, dataset and package fingerprints."
    )


class RangeEstimate(Contract):
    """Measured peak and source records for one workload range."""

    range_id: Identifier = Field(description="Range in the template envelope.")
    case_hashes: list[Digest] = Field(
        default_factory=list,
        description="Exact measured inputs including source and dataset.",
    )
    estimated_gpu_peak_bytes: Positive = Field(
        description="Maximum measured process GPU peak for this range."
    )
    estimated_host_rss_peak_bytes: Positive = Field(
        description="Maximum measured isolated worker RSS high-water mark, including shared pages."
    )
    evidence: list[Evidence] = Field(
        min_length=1,
        description="Pinned manifests identifying the sources of both peaks.",
    )


class Template(Contract):
    """A validated numeric estimate plus closed applicability and evidence."""

    id: Identifier = Field(description="Template identifier.")
    version: Digest = Field(description="SHA-256 of the verified evidence manifest.")
    family_contract_id: Identifier = Field(
        description="Reviewed family adapter contract."
    )
    structural_key: dict[str, str | int | bool] = Field(
        min_length=1, description="Complete closed family/execution key."
    )
    environment: dict[str, str] = Field(
        min_length=1, description="Exact GPU claim fields."
    )
    runtime: RuntimeIdentity = Field(
        description="Common source runtime of all measurements in this template."
    )
    envelope_id: Identifier = Field(
        description="Workload envelope for the measurements."
    )
    range_estimates: list[RangeEstimate] = Field(
        min_length=1, description="Peaks and supporting evidence for each range."
    )
    validation_status: Literal["validated"] = Field(
        description="Successful evidence and applicability validation."
    )
    higher_axes: list[HigherAxis] = Field(
        default_factory=list,
        max_length=3,
        description="Measured structural upper bounds requiring deployment opt-in.",
    )
    transfer_levels: list[Literal["gpu-cc", "gpu-family"]] = Field(
        default_factory=list,
        max_length=2,
        description="Reviewed device transfers. The deployment policy must also allow them.",
    )
    limitations: list[str] = Field(description="Accepted limitation registry tags.")

    @model_validator(mode="after")
    def known_limitations(self) -> "Template":
        """Reject unknown limitation tags.

        Returns:
            The checked template.

        Raises:
            ValueError: If a tag is outside memory-limitations/v1.
        """
        if len(set(self.higher_axes)) != len(self.higher_axes):
            raise ValueError("Duplicate structural axis")

        if set(self.limitations) - LIMITATIONS:
            raise ValueError("Unknown limitation tag")
        return self


class Family(Contract):
    """Closed fields and known behavior keys maintained by a family owner."""

    id: Identifier = Field(description="Reusable execution contract ID.")
    required_fields: list[str] = Field(
        min_length=1, description="Exact structural field set."
    )
    runtime_components: list[str] = Field(
        min_length=1,
        description="Used components required for this family/backend, including CUDA and driver.",
    )
    behavior_keys: list[str] = Field(
        min_length=1, description="Reviewed pre-load execution behaviors."
    )
    workload_parameters: dict[Identifier, Direction] = Field(
        min_length=1,
        description="Exact match or direction of increasing memory demand for each workload parameter.",
    )


class WorkloadQuery(Contract):
    """Workload observations carried from the gateway to admission."""

    workload: Workload | None = Field(
        default=None,
        description="Optional normalized joint workload; absent selects the maximum.",
    )


class Request(WorkloadQuery):
    """Authorized pre-load facts supplied by a server-side family adapter."""

    request_id: str = Field(description="Correlation ID.")
    package_context: dict[str, str] = Field(
        description="Local authorization binding, excluded from resolver payloads."
    )
    family_contract_id: str = Field(description="Resolved family contract.")
    structural_key: dict[str, str | int | bool] = Field(
        description="Known effective settings and structural facts."
    )
    environment: dict[str, str] = Field(
        description="Current selected GPU observations."
    )
    runtime: RuntimeIdentity = Field(description="Serving runtime identity.")
