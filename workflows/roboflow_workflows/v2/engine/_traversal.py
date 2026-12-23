"""Ordered dependency walks independent of the Python recursion limit."""

from typing import Callable, Dict, Hashable, Iterable, Iterator, List, Tuple, TypeVar

Node = TypeVar("Node", bound=Hashable)


def postorder(
    roots: Iterable[Node],
    *,
    dependencies: Callable[[Node], Iterable[Node]],
    cycle_error: Callable[[List[Node]], Exception],
) -> Iterator[Node]:
    """Visit each reachable node once, after its dependencies.

    Args:
        roots: Starting nodes in declaration order.
        dependencies: Ordered outgoing edges of a node.
        cycle_error: Build a domain-specific exception from a closed cycle.

    Yields:
        Nodes in the same order as recursive depth-first traversal.

    Raises:
        Exception: The supplied cycle exception on an edge to an active node.
    """
    finished = set()
    active: Dict[Node, int] = {}
    stack: List[Tuple[Node, Iterator[Node]]] = []
    for root in roots:
        if root in finished:
            continue

        active[root] = 0
        stack.append((root, iter(dependencies(root))))
        while stack:
            node, children = stack[-1]
            for child in children:
                if child in finished:
                    continue

                if child in active:
                    cycle = [item for item, _ in stack[active[child] :]]
                    raise cycle_error([*cycle, child])

                active[child] = len(stack)
                stack.append((child, iter(dependencies(child))))
                break
            else:
                stack.pop()
                del active[node]
                finished.add(node)
                yield node
