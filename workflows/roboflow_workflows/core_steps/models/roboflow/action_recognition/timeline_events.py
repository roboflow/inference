"""Turn changes of a cumulative action timeline into per-frame action events.

The timeline changes only through ``merge_segment`` and the range cap. A merge
adds a range, widens one, or fuses several ranges of one class into one. The
cap drops the ranges that ended earliest. ``merge_segment`` changes only the
ranges that a new segment overlaps or touches within the merge gap, so a range
can no longer change once every later window starts after its end plus that
gap.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from roboflow_workflows.execution_engine.entities.base import (
    ActionRecognitionPrediction,
)


def _identity(entry: ActionRecognitionPrediction) -> Tuple:
    # Ranges of one class never touch, so the values identify a range.
    return (
        entry.class_name,
        entry.class_id,
        entry.start_frame_idx,
        entry.end_frame_idx,
        entry.confidence,
    )


def _covers(
    outer: ActionRecognitionPrediction, inner: ActionRecognitionPrediction
) -> bool:
    return (
        outer.class_name == inner.class_name
        and outer.start_frame_idx <= inner.start_frame_idx
        and inner.end_frame_idx <= outer.end_frame_idx
    )


def _published(
    entries: List[ActionRecognitionPrediction],
) -> List[ActionRecognitionPrediction]:
    # Copies keep a consumer that edits an event away from the stream's state.
    ordered = sorted(
        entries,
        key=lambda entry: (entry.start_frame_idx, entry.class_id, entry.end_frame_idx),
    )
    published = [entry.model_copy() for entry in ordered]

    return published


@dataclass(frozen=True)
class _OpenRange:
    number: int
    entry: ActionRecognitionPrediction


class TimelineEvents:
    """Track which ranges of one stream's timeline are new and which are final.

    A range is new on the frame it first appears in the timeline. A range that
    widens or fuses other ranges is not new again. An open range completes
    when it leaves the reach of later windows or the block closes it early,
    for example at the reported end of a file.
    """

    def __init__(self, *, stream_generation: Optional[str] = None) -> None:
        self._generation = stream_generation
        self._next_number = 1
        self._open: Dict[Tuple, _OpenRange] = {}
        self._events: List[dict] = []
        self._new: List[ActionRecognitionPrediction] = []
        self._completed: List[ActionRecognitionPrediction] = []
        self._merge_gap = 1

    def _emit(
        self,
        action: _OpenRange,
        *,
        event_type: str,
        merged_into: Optional[int] = None,
    ) -> None:
        if self._generation is None:
            return

        record = action.entry.model_dump(by_alias=True)
        record["type"] = event_type
        record["event_id"] = f"{self._generation}:{action.number}"
        if merged_into is not None:
            record["merged_into"] = f"{self._generation}:{merged_into}"

        self._events.append(record)

    def _complete(self, action: _OpenRange) -> None:
        self._completed.append(action.entry)
        self._emit(action, event_type="completed")

    def record_merge(
        self,
        before: Sequence[ActionRecognitionPrediction],
        after: Sequence[ActionRecognitionPrediction],
        *,
        merge_gap: int,
    ) -> None:
        """Record how one window's merge changed the timeline.

        Args:
            before (Sequence[ActionRecognitionPrediction]): Timeline before the merge.
            after (Sequence[ActionRecognitionPrediction]): Timeline after the
                merge and the range cap.
            merge_gap (int): Largest frame gap across which two ranges of one
                class merge.
        """
        self._merge_gap = max(self._merge_gap, merge_gap)
        before_ids = {_identity(entry) for entry in before}
        after_ids = {_identity(entry) for entry in after}
        changed = [entry for entry in after if _identity(entry) not in before_ids]
        removed = [entry for entry in before if _identity(entry) not in after_ids]

        for entry in changed:
            absorbed = [old for old in removed if _covers(entry, old)]
            if not absorbed:
                action = _OpenRange(number=self._next_number, entry=entry)
                self._next_number += 1
                self._new.append(entry)
                self._emit(action, event_type="started")
            else:
                parents = [self._open.pop(_identity(old), None) for old in absorbed]
                # A file may deliver extra frames after its reported end.
                # Never reopen or revise a range that already completed.
                if None in parents:
                    continue

                numbers = sorted(parent.number for parent in parents)
                action = _OpenRange(number=numbers[0], entry=entry)
                for retired in numbers[1:]:
                    self._emit(
                        _OpenRange(number=retired, entry=entry),
                        event_type="merged",
                        merged_into=action.number,
                    )

            self._open[_identity(entry)] = action

        # Removed ranges left after absorption fell to the range cap.
        for old in removed:
            dropped = self._open.pop(_identity(old), None)
            if dropped is not None:
                self._complete(dropped)

    def complete_before(self, first_window_frame: int) -> None:
        """Complete the ranges that no window from ``first_window_frame`` can change.

        Args:
            first_window_frame (int): Lowest source frame that any later window
                can report.
        """
        for key, action in list(self._open.items()):
            if action.entry.end_frame_idx + self._merge_gap < first_window_frame:
                self._complete(action)
                del self._open[key]

    def complete_all(self) -> None:
        """Complete every open range, for a stream that runs no more windows."""
        for action in self._open.values():
            self._complete(action)
        self._open.clear()

    def take(self) -> Dict[str, list]:
        """Return and clear the event outputs accumulated since the last call.

        Returns:
            New and completed ranges in timeline order. When a stream generation
            is supplied, also include ID-bearing records in transition order.
        """
        outputs = {
            "new_actions": _published(self._new),
            "completed_actions": _published(self._completed),
        }
        if self._generation is not None:
            outputs["action_events"] = self._events
            self._events = []
        self._new = []
        self._completed = []

        return outputs
