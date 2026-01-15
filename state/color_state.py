"""
color_state.py

Centralized, serializable color and theme state for the visualization UI.

Responsibilities:
- Represent all color-related options as structured state
- Support theme switching (dark / light)
- Provide derived helpers for visualization consumption

NO Dash callbacks, NO Plotly objects, NO clientside JS.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ColorState:
    """
    Immutable container for all color configuration.

    Attributes correspond 1-to-1 with UI color controls.
    All values are hex color strings (e.g. "#FFFFFF").
    """

    # Core UI colors
    background: str
    text: str
    input_background: str

    # Sequence Sets
    seq_past: str
    seq_indicate_ud: str
    seq_tail: str

    # Filter / Ideal
    fui_union: str
    fui_indicate_ud: str
    fui_new: str
    fui_indicate_ud_new: str

    # Shade / Shadow
    shade: str
    shade_indicate: str

    # ----------------------------
    # Theme presets
    # ----------------------------

    @staticmethod
    def dark_theme() -> "ColorState":
        """Return default dark theme colors."""
        return ColorState(
            background="#3C4B68",
            text="#f5fba2",
            input_background="#3c4b68",
            seq_past="#f6ff7a",
            seq_indicate_ud="#bf70ff",
            seq_tail="#FF8C00",
            fui_union="#000000",
            fui_indicate_ud="#61d7ff",
            fui_new="#5cff5c",
            fui_indicate_ud_new="#ff5757",
            shade="#00FF00",
            shade_indicate="#FF0000",
        )

    @staticmethod
    def light_theme() -> "ColorState":
        """Return default light theme colors."""
        return ColorState(
            background="#F2F4F7",
            text="#000000",
            input_background="#FFFFFF",
            seq_past="#ffc800",
            seq_indicate_ud="#9900ff",
            seq_tail="#FF8C00",
            fui_union="#5f82ec",
            fui_indicate_ud="#00fffb",
            fui_new="#00ff2a",
            fui_indicate_ud_new="#ff0000",
            shade="#00ff2a",
            shade_indicate="#ff0000",
        )

    # ----------------------------
    # Serialization helpers
    # ----------------------------

    def to_dict(self) -> Dict[str, str]:
        """Return a JSON-serializable dict representation."""
        return {
            "background": self.background,
            "text": self.text,
            "input_background": self.input_background,
            "seq_past": self.seq_past,
            "seq_indicate_ud": self.seq_indicate_ud,
            "seq_tail": self.seq_tail,
            "fui_union": self.fui_union,
            "fui_indicate_ud": self.fui_indicate_ud,
            "fui_new": self.fui_new,
            "fui_indicate_ud_new": self.fui_indicate_ud_new,
            "shade": self.shade,
            "shade_indicate": self.shade_indicate,
        }

    @staticmethod
    def from_dict(data: Dict[str, str]) -> "ColorState":
        """Reconstruct ColorState from serialized dict."""
        return ColorState(
            background=data["background"],
            text=data["text"],
            input_background=data["input_background"],
            seq_past=data["seq_past"],
            seq_indicate_ud=data["seq_indicate_ud"],
            seq_tail=data["seq_tail"],
            fui_union=data["fui_union"],
            fui_indicate_ud=data["fui_indicate_ud"],
            fui_new=data["fui_new"],
            fui_indicate_ud_new=data["fui_indicate_ud_new"],
            shade=data["shade"],
            shade_indicate=data["shade_indicate"],
        )
