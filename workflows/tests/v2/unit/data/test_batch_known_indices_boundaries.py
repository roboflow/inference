"""``Batch.known_indices`` survives readiness validation and event snapshots.

require_ready     block/phase result  -> validate in place
snapshot_fields   event field values  -> Batch(copied content, same domain)

known_indices   (0, 0) (0, 1) (0, 2) (0, 3)    every known child
indices         (0, 0)        (0, 2)           survivors, what len/iter see
"""

from concurrent.futures import Future
from typing import Any

import numpy as np
import pytest
from roboflow_workflows.v2.data.batch import Batch
from roboflow_workflows.v2.data.readiness import require_ready
from roboflow_workflows.v2.engine.reactions.snapshots import snapshot_fields

KNOWN = ((0, 0), (0, 1), (0, 2), (0, 3))
SURVIVORS = ((0, 0), (0, 2))


def done(value: Any) -> Future:
    future = Future()
    future.set_result(value)

    return future


def survivor_batch(content: list) -> Batch:
    batch = Batch(
        content,
        indices=SURVIVORS,
        known_indices=KNOWN,
        parent_index=(0,),
    )

    return batch


def snapshot(value: Any) -> Any:
    copied = snapshot_fields({"field": value}, where="test").fields["field"]

    return copied


@pytest.mark.parametrize("future", [Future(), done(10)])
def test_nested_futures_rejected_without_touching_work(future: Future) -> None:
    original = survivor_batch([future, 20])
    with pytest.raises(TypeError, match="must be ready"):
        require_ready({"group": Batch([original])})

    assert original[0] is future
    assert not future.cancelled()
    assert original.indices == SURVIVORS
    assert original.known_indices == KNOWN
    assert original.parent_index == (0,)


def test_validation_handles_aliases_and_cycles() -> None:
    batch = survivor_batch([10, 20])
    items = [batch, batch]
    items.append(items)
    require_ready(items)
    assert items[0] is items[1] is batch
    assert batch.known_indices == KNOWN


def test_snapshot_copies_content_and_keeps_the_wider_domain() -> None:
    arrays = [np.zeros(2), np.ones(2)]
    original = survivor_batch(arrays)

    copied = snapshot({"groups": [original]})["groups"][0]

    assert copied is not original
    assert copied[0] is not arrays[0]
    np.testing.assert_array_equal(copied[1], arrays[1])
    assert copied.indices == SURVIVORS
    assert copied.known_indices == KNOWN
    assert copied.parent_index == (0,)


def test_snapshot_keeps_an_all_filtered_group_distinct_from_a_true_empty() -> None:
    all_filtered = Batch([], indices=[], known_indices=[(0, 0)], parent_index=(0,))
    true_empty = Batch.empty(parent_index=(0,))

    copied = snapshot({"filtered": all_filtered, "empty": true_empty})

    assert len(copied["filtered"]) == 0
    assert copied["filtered"].known_indices == ((0, 0),)
    assert copied["empty"].known_indices == ()


def test_batches_without_a_wider_domain_keep_the_default() -> None:
    plain = Batch([1, 2], indices=[(4, 0), (4, 1)], parent_index=(4,))

    require_ready(plain)
    copied = snapshot(plain)

    assert plain.known_indices is plain.indices
    assert copied.known_indices == ((4, 0), (4, 1))
    assert copied.known_indices == copied.indices
