"""
sequence_state.py

Centralized, serializable state container for sequence-related UI state.

Responsibilities:
- Represent the current sequence/navigation state (n, m-list, index)
- Provide pure helpers for navigation (forward/back/first/last)
- Be JSON-serializable for Dash dcc.Store usage

NO Dash callbacks, NO Plotly, NO file I/O.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass(frozen=True)
class SequenceState:
    """
    Immutable-style container for sequence navigation state.

    Attributes
    ----------
    n : int
        Cube dimension
    m_list : List[int]
        List of valid m values (1-indexed)
    index : int
        Current navigation index into m_list
    """

    n: int
    m_list: List[int] = field(default_factory=list)
    index: int = 0

    # ----------------------------
    # Navigation helpers
    # ----------------------------

    def clamp_index(self) -> "SequenceState":
        """Ensure index stays within valid bounds."""
        if not self.m_list:
            return SequenceState(self.n, self.m_list, 0)
        new_index = max(0, min(self.index, len(self.m_list) - 1))
        return SequenceState(self.n, self.m_list, new_index)

    def goto_first(self) -> "SequenceState":
        """Return new state positioned at first m value."""
        return SequenceState(self.n, self.m_list, 0).clamp_index()

    def goto_last(self) -> "SequenceState":
        """Return new state positioned at last m value."""
        if not self.m_list:
            return SequenceState(self.n, self.m_list, 0)
        return SequenceState(self.n, self.m_list, len(self.m_list) - 1)

    def step_forward(self) -> "SequenceState":
        """Advance navigation index by one."""
        return SequenceState(self.n, self.m_list, self.index + 1).clamp_index()

    def step_backward(self) -> "SequenceState":
        """Move navigation index backward by one."""
        return SequenceState(self.n, self.m_list, self.index - 1).clamp_index()

    # ----------------------------
    # Convenience accessors
    # ----------------------------

    @property
    def current_m(self) -> int | None:
        """Return current m value, or None if unavailable."""
        if not self.m_list:
            return None
        return self.m_list[self.index]

    @property
    def is_at_start(self) -> bool:
        return self.index <= 0

    @property
    def is_at_end(self) -> bool:
        return not self.m_list or self.index >= len(self.m_list) - 1

    # ----------------------------
    # Serialization helpers
    # ----------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable representation."""
        return {
            "n": self.n,
            "m_list": list(self.m_list),
            "index": self.index,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "SequenceState":
        """Reconstruct SequenceState from serialized dict."""
        return SequenceState(
            n=int(data.get("n", 0)),
            m_list=list(data.get("m_list", [])),
            index=int(data.get("index", 0)),
        ).clamp_index()
