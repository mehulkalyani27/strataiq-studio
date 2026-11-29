from collections.abc import Awaitable, Callable
from typing import Generic, TypeVar

END = "__end__"
MAX_GRAPH_STEPS = 50

StateT = TypeVar("StateT")
Node = Callable[[StateT], Awaitable[None]]
Router = Callable[[StateT], str]


class StateGraph(Generic[StateT]):  # noqa: UP046
    """Minimal deterministic async state graph: named nodes, fixed edges, optional conditional routing."""

    def __init__(self) -> None:
        self._nodes: dict[str, Node[StateT]] = {}
        self._edges: dict[str, str | Router[StateT]] = {}

    def add_node(self, name: str, node: Node[StateT]) -> None:
        self._nodes[name] = node

    def add_edge(self, source: str, target: str) -> None:
        self._edges[source] = target

    def add_conditional_edge(self, source: str, router: Router[StateT]) -> None:
        self._edges[source] = router

    async def run(self, entry: str, state: StateT) -> None:
        current = entry
        for _ in range(MAX_GRAPH_STEPS):
            if current == END:
                return
            await self._nodes[current](state)
            edge = self._edges.get(current, END)
            current = edge(state) if callable(edge) else edge
        raise RuntimeError("state graph exceeded its step limit")
