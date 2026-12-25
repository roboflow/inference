import math
import time
from email.utils import parsedate_to_datetime
from typing import List, Optional

from pydantic import BaseModel


class BlockTraceback(BaseModel):
    traceback: Optional[str] = None
    error_line: Optional[int] = None
    code_snippet: Optional[str] = None
    stdout: Optional[str] = None
    stderr: Optional[str] = None


class WorkflowBlockError(BaseModel):
    block_id: Optional[str] = None
    block_type: Optional[str] = None
    block_details: Optional[str] = None
    property_name: Optional[str] = None
    property_details: Optional[str] = None
    block_traceback: Optional[BlockTraceback] = None


class WorkflowError(Exception):

    def __init__(
        self,
        public_message: str,
        context: str,
        inner_error: Optional[Exception] = None,
    ):
        super().__init__(public_message)
        self._public_message = public_message
        self._context = context
        self._inner_error = inner_error

    @property
    def public_message(self) -> str:
        return self._public_message

    @property
    def context(self) -> str:
        return self._context

    @property
    def inner_error_type(self) -> Optional[str]:
        if self._inner_error is None:
            return None
        return self._inner_error.__class__.__name__

    @property
    def inner_error(self) -> Optional[Exception]:
        return self._inner_error


class WorkflowEnvironmentConfigurationError(WorkflowError):
    pass


class WorkflowCompilerError(WorkflowError):
    pass


class AssumptionError(WorkflowError):
    pass


class PluginLoadingError(WorkflowCompilerError):
    pass


class PluginInterfaceError(WorkflowCompilerError):
    pass


class BlockInterfaceError(WorkflowCompilerError):
    pass


class DynamicBlockError(WorkflowCompilerError):
    pass


class WorkflowDefinitionError(WorkflowCompilerError):
    pass


class WorkflowSyntaxError(WorkflowDefinitionError):
    def __init__(
        self,
        blocks_errors: Optional[List[WorkflowBlockError]] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.blocks_errors = blocks_errors


class DuplicatedNameError(WorkflowDefinitionError):
    pass


class ExecutionGraphStructureError(WorkflowCompilerError):
    def __init__(
        self,
        *args,
        blocks_errors: Optional[List[WorkflowBlockError]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.blocks_errors = blocks_errors


class ReferenceTypeError(WorkflowCompilerError):
    pass


class InvalidReferenceTargetError(WorkflowCompilerError):
    def __init__(
        self,
        *args,
        blocks_errors: Optional[List[WorkflowBlockError]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.blocks_errors = blocks_errors


class UnknownManifestType(WorkflowCompilerError):
    pass


class BlockInitParameterNotProvidedError(WorkflowCompilerError):
    pass


class StepInputDimensionalityError(WorkflowCompilerError):

    def __init__(
        self,
        *args,
        blocks_errors: Optional[List[WorkflowBlockError]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.blocks_errors = blocks_errors


class StepInputLineageError(WorkflowCompilerError):
    pass


class StepOutputLineageError(WorkflowCompilerError):
    pass


class ControlFlowDefinitionError(WorkflowCompilerError):
    pass


class WorkflowExecutionEngineError(WorkflowError):
    pass


class DynamicBlockCodeError(WorkflowExecutionEngineError):
    """Exception for dynamic block code execution errors (errors provoked by user's code)."""

    def __init__(
        self,
        public_message: str,
        context: str = "dynamic_block_code_execution",
        inner_error: Optional[Exception] = None,
        block_type_name: Optional[str] = None,
        error_line: Optional[int] = None,
        code_snippet: Optional[str] = None,
        traceback_str: Optional[str] = None,
        stdout: Optional[str] = None,
        stderr: Optional[str] = None,
    ):
        super().__init__(
            public_message=public_message, context=context, inner_error=inner_error
        )
        self.block_type_name = block_type_name
        self.error_line = error_line
        self.code_snippet = code_snippet
        self.traceback_str = traceback_str
        self.stdout = stdout
        self.stderr = stderr

    @property
    def block_traceback(self) -> Optional[BlockTraceback]:
        """Construct BlockTraceback from error fields if any are present."""
        if not any([self.error_line, self.traceback_str, self.stdout, self.stderr]):
            return None
        return BlockTraceback(
            error_line=self.error_line,
            code_snippet=self.code_snippet,
            traceback=self.traceback_str,
            stdout=self.stdout,
            stderr=self.stderr,
        )


class NotSupportedExecutionEngineError(WorkflowExecutionEngineError):
    pass


class InvalidBlockBehaviourError(WorkflowExecutionEngineError):
    pass


class DecisionRateLimitError(Exception):
    """A decision request was throttled. Never include provider payloads or keys."""

    def __init__(self, retry_after: Optional[str]):
        self.retry_after = None
        if retry_after and retry_after.isascii():
            if retry_after.isdigit():
                self.retry_after = retry_after
            else:
                try:
                    at = parsedate_to_datetime(retry_after)
                    if at.tzinfo is not None:
                        self.retry_after = str(
                            max(0, math.ceil(at.timestamp() - time.time()))
                        )
                except (ValueError, TypeError, OverflowError):
                    pass
        hint = f" Retry after {self.retry_after} seconds." if self.retry_after else ""
        super().__init__("Decision request rate limit exceeded." + hint)

    @classmethod
    def from_http_error(cls, error: Exception) -> None:
        """Translate a managed proxy 429 without forwarding its response body."""
        response = getattr(error, "response", None)
        raise cls(
            response.headers.get("Retry-After") if response is not None else None
        ) from None


class StepExecutionError(WorkflowExecutionEngineError):
    def __init__(
        self,
        block_id: str,
        block_type: str,
        block_traceback: Optional[BlockTraceback] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.block_id = block_id
        self.block_type = block_type
        self.block_traceback = block_traceback


class ClientCausedStepExecutionError(WorkflowExecutionEngineError):
    def __init__(
        self,
        block_id: str,
        status_code: int,
        public_message: str,
        context: str,
        inner_error: Optional[Exception] = None,
    ):
        super().__init__(
            public_message=public_message, context=context, inner_error=inner_error
        )
        self.block_id = block_id
        self.status_code = status_code


class RuntimeLimitsCausedStepExecutionError(WorkflowExecutionEngineError):
    def __init__(
        self,
        block_id: str,
        status_code: int,
        public_message: str,
        context: str,
        inner_error: Optional[Exception] = None,
    ):
        super().__init__(
            public_message=public_message, context=context, inner_error=inner_error
        )
        self.block_id = block_id
        self.status_code = status_code


class ExecutionEngineRuntimeError(WorkflowExecutionEngineError):
    pass


class ExecutionEngineNotImplementedError(WorkflowExecutionEngineError):
    pass


class RuntimeInputError(WorkflowExecutionEngineError):
    pass


class WorkflowImageLoadError(WorkflowExecutionEngineError):
    """An image could not be loaded because the capability it needs is absent.

    The workflows-local `ImageCodec` default (see
    `roboflow_workflows.prototypes.image_codec`) refuses URL fetching,
    local-filesystem reads and pickled-numpy payloads outright: each carries a
    host policy (SSRF allow/deny lists plus redirect and address validation,
    `ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM`, `ALLOW_NUMPY_INPUT`) that
    Workflows must not reimplement. A host that wants them installs a codec that
    provides them - the Roboflow inference server does so in
    `inference.core.interfaces.workflows_image_codec`.

    Maps to HTTP 500 through the generic `WorkflowError` arm of
    `inference/core/interfaces/http/error_handlers.py:571`.
    """


class WorkflowExecutionEngineVersionError(WorkflowError):
    pass


class WorkflowsInvalidEnvironmentValueError(ValueError):
    """Raised when an environment value cannot be interpreted by workflows helpers.

    Deliberately NOT a `WorkflowError` subclass: `WorkflowError.__init__` requires
    `public_message` and `context`, while this error is raised with a single message.
    """

    pass


class ModelDiscontinuationError(ValueError):
    """Raised when a block may not run a model its provider discontinued.

    Either the block's ``on_selected_model_discontinuation`` is ``raise_error``,
    or the successor cannot run the step as configured.

    Deliberately a ``ValueError`` and NOT a `WorkflowError` subclass: pydantic
    turns a ``ValueError`` raised by a manifest validator into a
    ``ValidationError``, which is how the error surfaces at workflow
    compilation and at runtime input validation. Raised from a block's
    ``run()``, hosts map it to a client error in their step error handlers.
    """

    pass
