"""
utilities.py

Pure utility functions for cube sequence visualization.

Responsibilities:
- Up/Down grouping calculations
- Color manipulation utilities
- Other helper functions that don't fit elsewhere

NO Dash, Plotly, or UI dependencies.
"""

import math
from typing import Dict, Any


def ud_group_info(m: int, n: int) -> Dict[str, Any]:
    """
    Calculate Up/Down grouping information for a given m value.

    Parameters
    ----------
    m : int
        The sequence position (1-indexed)
    n : int
        The cube dimension

    Returns
    -------
    dict
        Dictionary with keys:
        - G: int - Group number
        - block: int - Block size
        - t: int - Position within the doubled group
        - direction: str - "Up" or "Down"
        - pos: int - Position within direction
    """
    if n % 2 == 0:
        # Even n
        G = math.ceil((math.sqrt(1 + 4*m) - 1) / 2)
        t = m - G*(G-1)
        block = G
    else:
        # Odd n: doubled sequence => group lengths are doubled (4G total)
        # Find smallest G such that m <= 2*G*(G+1)
        G = math.ceil((-1 + math.sqrt(1 + 2*m)) / 2)
        t = m - 2*(G-1)*G
        block = 2*G

    if t <= block:
        direction = "Down"
        pos = t
    else:
        direction = "Up"
        pos = t - block

    return {"G": G, "block": block, "t": t, "direction": direction, "pos": pos}


def lighten_hex(hex_color: str, factor: float = 0.10) -> str:
    """
    Lighten a hex color toward white.

    Parameters
    ----------
    hex_color : str
        Hex color string (e.g., "#3C4B68")
    factor : float
        Lightening factor between 0 and 1

    Returns
    -------
    str
        Lightened hex color
    """
    factor = max(0.0, min(factor, 1.0))
    hex_color = hex_color.lstrip("#")

    try:
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)

        r = int(r + factor * (255 - r))
        g = int(g + factor * (255 - g))
        b = int(b + factor * (255 - b))

        return f"#{r:02x}{g:02x}{b:02x}"
    except (ValueError, IndexError):
        return hex_color


def hex_luminance(hex_color: str) -> float:
    """
    Calculate relative luminance of a hex color.

    Parameters
    ----------
    hex_color : str
        Hex color string (e.g., "#3C4B68")

    Returns
    -------
    float
        Luminance value between 0 and 1
    """
    hex_color = hex_color.lstrip("#")

    try:
        r = int(hex_color[0:2], 16) / 255.0
        g = int(hex_color[2:4], 16) / 255.0
        b = int(hex_color[4:6], 16) / 255.0

        # Standard luminance calculation
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    except (ValueError, IndexError):
        return 0.5


def auto_text_color(bg_hex: str) -> str:
    """
    Determine appropriate text color (black or white) for a background.

    Parameters
    ----------
    bg_hex : str
        Background hex color

    Returns
    -------
    str
        "#FFFFFF" for dark backgrounds, "#000000" for light backgrounds
    """
    return "#FFFFFF" if hex_luminance(bg_hex) < 0.5 else "#000000"
