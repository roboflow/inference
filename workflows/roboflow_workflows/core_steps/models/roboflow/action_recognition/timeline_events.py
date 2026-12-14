"""Turn changes of a cumulative action timeline into per-frame action events.

The timeline changes only through ``merge_segment`` and the range cap. A merge
adds a range, widens one, or fuses several ranges of one class into one. The
cap drops the ranges that ended earliest. ``merge_segment`` changes only the
ranges that a new segment overlaps or touches within the merge gap, so a range
can no longer change once every later window starts after its end plus that
gap.
"""

from typing import List, Sequence, Tuple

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


class TimelineEvents:
    """Track which ranges of one stream's timeline are new and which are final.

    A range is new on the frame it first appears in the timeline. A range that
    widens or fuses other ranges is not new again. A range is completed on the
    frame from which no later window can change it. Each range is completed
    exactly once, so the completed ranges of a stream add up to its timeline.
    """

    def __init__(self) -> None:
        self._open: List[ActionRecognitionPrediction] = []
        self._new: List[ActionRecognitionPrediction] = []
        self._completed: List[ActionRecognitionPrediction] = []
        self._merge_gap = 1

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

        open_ids = {_identity(entry) for entry in self._open}
        still_open = []
        for entry in changed:
            absorbed = [old for old in removed if _covers(entry, old)]
            if not absorbed:
                self._new.append(entry)
            # A range grown from a completed one was already reported. Only a
            # file that delivers frames past its reported count gets here.
            if all(_identity(old) in open_ids for old in absorbed):
                still_open.append(entry)

        for old in removed:
            # A removed range that no changed range absorbed fell to the range
            # cap. No window can change it again.
            if _identity(old) in open_ids and not any(
                _covers(entry, old) for entry in changed
            ):
                self._completed.append(old)

        self._open = [
            entry for entry in self._open if _identity(entry) in after_ids
        ] + still_open

    def complete_before(self, first_window_frame: int) -> None:
        """Complete the ranges that no window from ``first_window_frame`` can change.

        Args:
            first_window_frame (int): Lowest source frame that any later window
                can report.
        """
        still_open = []
        for entry in self._open:
            if entry.end_frame_idx + self._merge_gap < first_window_frame:
                self._completed.append(entry)
            else:
                still_open.append(entry)

        self._open = still_open

    def complete_all(self) -> None:
        """Complete every open range, for a stream that runs no more windows."""
        self._completed.extend(self._open)
        self._open = []

    def take(
        self,
    ) -> Tuple[List[ActionRecognitionPrediction], List[ActionRecognitionPrediction]]:
        """Return and clear the ranges that became new or completed since the last call.

        Returns:
            Copies of the new ranges and of the completed ranges, each sorted
            like the timeline.
        """
        new_actions = _published(self._new)
        completed_actions = _published(self._completed)
        self._new = []
        self._completed = []

        return new_actions, completed_actions
