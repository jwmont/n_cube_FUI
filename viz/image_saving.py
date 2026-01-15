"""
image_saving.py

Image export utilities for cube sequence visualizations.

Responsibilities:
- Save Plotly figures to static image formats (png, svg, pdf, jpg)
- Handle filename conventions and output directories
- Remain independent of Dash callbacks and UI state

NO Dash imports. File I/O is permitted here.
"""

from pathlib import Path
from typing import Optional


SUPPORTED_FORMATS = {"png", "svg", "pdf", "jpg"}


def save_figure(
    figure,
    output_dir: Path,
    filename: str,
    fmt: str = "png",
    scale: float = 2.0,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Path:
    """
    Save a Plotly figure to disk.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        Figure to save
    output_dir : Path
        Directory where image will be written
    filename : str
        Base filename (without extension)
    fmt : str
        Image format (png, svg, pdf, jpg)
    scale : float
        Resolution scale factor
    width : Optional[int]
        Explicit width in pixels (optional)
    height : Optional[int]
        Explicit height in pixels (optional)

    Returns
    -------
    Path
        Path to the saved image
    """
    raise NotImplementedError("save_figure not yet implemented")
