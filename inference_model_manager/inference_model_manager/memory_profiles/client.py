"""Small, role-specific client for private memory operations in the Models API."""

import json
import os
import re
from http.client import HTTPException, HTTPSConnection
from typing import Any

from pydantic import ValidationError

from inference_model_manager.memory_profiles.contracts import (
    Envelope,
    Evidence,
    Family,
    HigherAxis,
    PublishedRange,
    Request,
    Template,
)

_HOSTS = {
    "roboflow-staging": "api.roboflow.one",
    "roboflow-platform": "api.roboflow.com",
}
_MAX_RESPONSE = 2 * 1024 * 1024


class MemoryProfileError(ValueError):
    """Typed service failure. Only an explicit policy can permit missing coverage.

    Args:
        code: Stable machine-readable reason.
        message: Safe diagnostic for the caller.
        retryable: Whether the service may recover.
        fallback_allowed: Permission to use the deployment's fallback reservation.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        fallback_allowed: bool = False,
    ):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.fallback_allowed = fallback_allowed and code in {
            "missing_template",
            "missing_device",
        }

    def to_result(self, request_id: str) -> dict:
        """Return a failure envelope without a numeric estimate.

        Args:
            request_id: Correlation ID for the failed load.

        Returns:
            Failure details without credentials or raw response content.
        """
        categories = {
            "memory_publication_invalid": "integrity",
            "memory_evidence_invalid": "integrity",
            "memory_publication_conflict": "publication",
            "unsupported_family_descriptor": "unsupported",
            "environment_metadata_unavailable": "unsupported",
            "memory_access_denied": "authorization",
            "memory_lookup_unavailable": "dependency",
        }
        result = {
            "status": "failure",
            "requestId": request_id,
            "error": {
                "code": self.code,
                "category": categories.get(self.code, "coverage"),
                "message": str(self),
                "retryable": self.retryable,
            },
        }
        return result


def _invalid() -> MemoryProfileError:
    return MemoryProfileError(
        "memory_publication_invalid", "Invalid memory API response"
    )


class MemoryProfilesClient:
    """Access one trusted registry. The serving credential has no write access.

    Args:
        project: Project that owns the endpoint.
        token: Service credential for just one role.
        publisher: Select the internal publisher role in staging.
    """

    def __init__(self, *, project: str, token: str, publisher: bool = False):
        if project not in _HOSTS or (publisher and project != "roboflow-staging"):
            raise ValueError("Invalid memory registry for this role")
        if (
            not token
            or not token.isascii()
            or not token.isprintable()
            or token.strip() != token
        ):
            raise ValueError("Missing or invalid memory service credential")

        self.project = project
        self._token = token
        self._publisher = publisher

    @classmethod
    def from_env(
        cls, *, project: str | None = None, publisher: bool = False
    ) -> "MemoryProfilesClient":
        """Read the launcher's trusted deployment settings.

        Args:
            project: Explicit target, defaulting to INFERENCE_MEMORY_TEMPLATE_PROJECT.
            publisher: Use the staging publication credential.

        Returns:
            Client for a single project and role.
        """
        name = (
            "MODELS_SERVICE_INTERNAL_SECRET"
            if publisher
            else "INFERENCE_MEMORY_RESOLVER_TOKEN"
        )
        target = project or os.environ.get("INFERENCE_MEMORY_TEMPLATE_PROJECT", "")
        return cls(project=target, token=os.environ.get(name, ""), publisher=publisher)

    def _post(self, operation: str, payload: dict) -> dict[str, Any]:
        allowed = (
            {"register", "approve", "withdraw", "coverage"}
            if self._publisher
            else {"resolve"}
        )
        if operation not in allowed:
            raise MemoryProfileError("memory_access_denied", "Wrong service role")

        header = (
            "x-models-service-internal-secret"
            if self._publisher
            else "x-memory-resolver-token"
        )
        # Fixed origin, no redirects and no model API key in this request.
        connection = HTTPSConnection(
            _HOSTS[self.project], timeout=10 if self._publisher else 3
        )
        try:
            connection.request(
                "POST",
                f"/models/v1/internal/memory/{operation}",
                body=json.dumps(payload, allow_nan=False).encode(),
                headers={"Content-Type": "application/json", header: self._token},
            )
            response = connection.getresponse()
            status = response.status
            if status in (401, 403):
                raise MemoryProfileError(
                    "memory_access_denied", "Memory service denied access"
                )
            raw = response.read(_MAX_RESPONSE + 1)
        except (OSError, HTTPException) as exc:
            raise MemoryProfileError(
                "memory_lookup_unavailable",
                "Memory service unavailable",
                retryable=True,
            ) from exc
        finally:
            connection.close()

        if len(raw) > _MAX_RESPONSE or 300 <= status < 400:
            raise _invalid()
        try:
            result = json.loads(raw)
        except (ValueError, RecursionError):
            raise _invalid() from None
        if not isinstance(result, dict):
            raise _invalid()

        if not 200 <= status < 300 or result.get("status") == "failure":
            error = result.get("error")
            if not isinstance(error, dict) or not isinstance(error.get("code"), str):
                raise _invalid()
            code = error["code"]
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,100}", code):
                raise _invalid()

            raise MemoryProfileError(
                code,
                f"Memory API {operation} failed ({status}, {code})",
                retryable=code == "memory_lookup_unavailable" and status >= 500,
                fallback_allowed=(
                    operation == "resolve"
                    and status in (404, 422)
                    and result.get("status") == "failure"
                    and error.get("fallback_allowed") is True
                ),
            )

        if result.get("status") != "success":
            raise _invalid()

        return result

    def resolve(
        self, request: Request, *, deployment_group: str, batch_limit: int
    ) -> dict:
        """Resolve an authorized candidate before starting the model process.

        Args:
            request: Normalized package and workload facts.
            deployment_group: Trusted deployment policy scope.
            batch_limit: Effective worker batching limit including preloads.

        Returns:
            Verified estimate and the identity of its contributing measurements.
        """
        if request.package_context.get("registryProject") != self.project:
            raise MemoryProfileError("memory_access_denied", "Registry mismatch")
        if {
            "modelId",
            "packageId",
            "registeredFilesSha256",
        } & request.structural_key.keys():
            raise MemoryProfileError(
                "unsupported_family_descriptor", "Identity in structural key"
            )

        result = self._post(
            "resolve",
            {
                "request": request.model_dump(mode="json", exclude={"package_context"}),
                "registry_project": self.project,
                "deployment_group": deployment_group,
                "batch_limit": batch_limit,
            },
        )
        if (
            result.get("requestId") != request.request_id
            or result.get("structuralKey") != request.structural_key
            or not isinstance(result.get("policyId"), str)
            or not result["policyId"]
        ):
            raise _invalid()

        _verify_peaks(result)
        return result

    def coverage(
        self,
        *,
        family_contract_id: str,
        structural_key: dict,
        environment: dict,
        runtime: dict,
        higher_axes: list[HigherAxis] | None = None,
    ) -> list[dict]:
        """Get approved measurement boundaries for an exact hardware and runtime target.

        Args:
            family_contract_id: Reviewed execution family.
            structural_key: Model structure without package identity.
            environment: Requested device facts.
            runtime: Measured software versions.
            higher_axes: Reviewed axes for larger measurements. Omit for exact lookup.

        Returns:
            Published ranges and measurement fingerprints without raw evidence.
        """
        result = self._post(
            "coverage",
            {
                "family_contract_id": family_contract_id,
                "structural_key": structural_key,
                "environment": environment,
                "runtime": runtime,
                "higher_axes": higher_axes or [],
            },
        )
        try:
            return [
                PublishedRange.model_validate(item).model_dump(exclude_unset=True)
                for item in result["ranges"]
            ]
        except (KeyError, TypeError, ValidationError):
            raise _invalid() from None

    def register(
        self,
        *,
        template: Template,
        family: Family,
        envelope: Envelope,
        source_registry: str,
    ) -> dict:
        """Register one immutable measurement set for review.

        Args:
            template: Measured peaks and manifest reference.
            family: Execution contract for the measured path.
            envelope: Jointly measured workload bounds.
            source_registry: Registry from the original observations.

        Returns:
            Registration receipt identifying this template.
        """
        receipt = self._post(
            "register",
            {
                "template": template.model_dump(mode="json"),
                "family": family.model_dump(mode="json"),
                "envelope": envelope.model_dump(mode="json"),
                "source_registry": source_registry,
            },
        )
        if receipt.get("template_id") != template.version or receipt.get(
            "state"
        ) not in ("draft", "approved", "withdrawn", "superseded"):
            raise _invalid()

        return receipt

    def approve(
        self, template_id: str, *, approval: str, supersedes: str | None = None
    ) -> dict:
        """Approve an independent template with an optional explicit replacement.

        Args:
            template_id: Registered manifest digest.
            approval: External review reference.
            supersedes: Prior template being replaced, if applicable.

        Returns:
            Approval receipt.
        """
        payload = {"template_id": template_id, "approval": approval}
        if supersedes is not None:
            payload["supersedes"] = supersedes

        receipt = self._post("approve", payload)
        if (
            receipt.get("template_id") != template_id
            or receipt.get("state") != "approved"
        ):
            raise _invalid()

        return receipt

    def withdraw(self, template_id: str, *, reason: str) -> dict:
        """Withdraw a single measurement set.

        Args:
            template_id: Registered manifest digest.
            reason: Review or incident reference.

        Returns:
            Withdrawal receipt.
        """
        receipt = self._post("withdraw", {"template_id": template_id, "reason": reason})
        if (
            receipt.get("template_id") != template_id
            or receipt.get("state") != "withdrawn"
        ):
            raise _invalid()

        return receipt


def _verify_peaks(result: dict) -> None:
    """Check that the byte estimates agree with the reported witnesses."""
    ranges = result.get("contributingRanges")
    refs = result.get("evidenceRefs")
    if (
        not isinstance(ranges, list)
        or not ranges
        or not isinstance(refs, list)
        or not refs
    ):
        raise _invalid()

    try:
        manifests = [Evidence.model_validate(ref) for ref in refs]
    except ValidationError:
        raise _invalid() from None

    digests = {item.sha256 for item in manifests}
    if any(item.object != f"evidence/sha256/{item.sha256}" for item in manifests):
        raise _invalid()

    for item in ranges:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("rangeId"), str)
            or not item["rangeId"]
            or not isinstance(item.get("templateId"), str)
            or item["templateId"] not in digests
        ):
            raise _invalid()

    for metric in ("estimatedGpuPeakBytes", "estimatedHostRssPeakBytes"):
        values = [item.get(metric) for item in ranges]
        if (
            any(type(value) is not int or not 0 < value < 2**53 for value in values)
            or type(result.get(metric)) is not int
            or result[metric] != max(values)
        ):
            raise _invalid()
