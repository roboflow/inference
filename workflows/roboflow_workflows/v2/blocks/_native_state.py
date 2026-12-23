"""Engine-owned state for compiled blocks and local storage for direct calls."""

import weakref

from roboflow_workflows.v2.engine.context import (
    NoExecutionContextError,
    get_execution_context,
)
from roboflow_workflows.v2.engine.processing import (
    NativeState,
    StatePartition,
    StateRequirements,
)

SOURCE_STATE = StateRequirements(
    partition=StatePartition.SOURCE, representations=(NativeState(factory=dict),)
)
GLOBAL_STATE = StateRequirements(
    partition=StatePartition.GLOBAL, representations=(NativeState(factory=dict),)
)


class AnonymousSource(str):
    """A display identifier for stills without an explicit camera identity.

    Hosts can preserve a synthetic video identifier on the wire without
    consuming a named camera slot. Ordinary input strings remain named sources.
    """


DEFAULT_SOURCE = AnonymousSource("default")


class StateSlots(dict):
    """Use a native dictionary per partition, falling back only outside the engine.

    Direct callers may inspect their local mapping. A compiled block keeps no
    strong reference to native state, even across run and session boundaries.
    """

    _owner = None
    _path = None

    def _managed(self):
        try:
            context = get_execution_context()
        except NoExecutionContextError:
            return None

        owner = getattr(context, "processing_state", None)
        if owner is None:
            return None

        self._owner = weakref.ref(owner)
        self._path = context.step_path

        return context.managed_state

    def global_state(self) -> dict:
        """Resolve the step's single global dictionary."""
        managed = self._managed()
        if managed is None:
            return self

        return managed.current()

    def partition(self, source: str, max_sources: int, error: type[Exception]) -> dict:
        """Return the source partition, preserving each block's capacity error.

        Args:
            source: Logical source used by the block.
            max_sources: Upper bound on retained sources.
            error: Block-specific exception for an exhausted capacity.

        Returns:
            The source's native dictionary or a standalone block's local map.
        """
        managed = self._managed()
        if managed is None:
            return self

        try:
            state = managed.current(
                source_id=None if isinstance(source, AnonymousSource) else source,
                max_sources=max_sources,
            )
        except OverflowError as cause:
            raise error(
                f"Cannot add source {source!r}: max_sources={max_sources} is full. "
                "Raise max_sources or reset processing to free sources."
            ) from cause

        return state

    def clear(self) -> None:
        """Forget direct-call records and discard the last bound step on manual reset."""
        super().clear()
        owner = self._owner() if self._owner is not None else None
        if owner is not None:
            owner.discard(self._path)
        self._owner = None
        self._path = None
