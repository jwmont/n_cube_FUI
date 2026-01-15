"""
export.py

Image export functionality for cube visualizations.

Responsibilities:
- Export Plotly figures to static images (PNG, SVG, PDF)
- Generate filenames for single and batch exports
- Create ZIP archives for batch downloads
- Calculate estimated file sizes

Dependencies:
- kaleido: Plotly's static image export engine
- Pillow: Future GIF support (not implemented yet)
"""

from typing import List, Tuple
import io
import zipfile
from datetime import datetime


def export_figure_to_bytes(fig, format='png', width=1200, height=800) -> bytes:
    """
    Export a Plotly figure to bytes.

    Args:
        fig: Plotly figure object
        format: Output format ('png', 'svg', 'pdf', 'webp')
        width: Image width in pixels
        height: Image height in pixels

    Returns:
        bytes: Image data as bytes

    Raises:
        ImportError: If kaleido is not installed
        ValueError: If format is not supported
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("plotly is required for image export")

    # Validate format
    valid_formats = ['png', 'svg', 'pdf', 'webp', 'jpeg', 'jpg']
    if format.lower() not in valid_formats:
        raise ValueError(f"Format must be one of {valid_formats}, got '{format}'")

    # Convert to bytes using kaleido
    try:
        img_bytes = fig.to_image(format=format, width=width, height=height, engine='kaleido')
        return img_bytes
    except ImportError:
        raise ImportError(
            "kaleido is required for static image export. "
            "Install it with: pip install kaleido"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to export figure: {str(e)}")


def generate_filename(n, m, order_type='cube copies', format='png', timestamp=None) -> str:
    """
    Generate a filename for exported images.

    Args:
        n: n-value
        m: m-value
        order_type: Diagram type (e.g., 'cube copies', 'lexicographic')
        format: File format extension
        timestamp: Optional timestamp (defaults to current time)

    Returns:
        str: Filename like 'n6_m11_2026-01-06_153045.png'
    """
    if timestamp is None:
        timestamp = datetime.now()

    # Format timestamp
    time_str = timestamp.strftime("%Y-%m-%d_%H%M%S")

    # Clean order_type for filename (remove spaces, special chars)
    order_clean = order_type.replace(' ', '_').replace('-', '_')

    # Build filename
    filename = f"n{n}_m{m}_{order_clean}_{time_str}.{format}"

    return filename


def create_zip_archive(file_dict: dict) -> bytes:
    """
    Create a ZIP archive from a dictionary of filename: bytes pairs.

    Args:
        file_dict: Dictionary mapping filenames to file bytes
                  Example: {'image1.png': b'...', 'image2.png': b'...'}

    Returns:
        bytes: ZIP archive as bytes
    """
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for filename, file_bytes in file_dict.items():
            zip_file.writestr(filename, file_bytes)

    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def estimate_export_size(num_images: int, width: int = 1200, height: int = 800,
                        format: str = 'png') -> Tuple[float, str]:
    """
    Estimate the size of exported images.

    Args:
        num_images: Number of images to export
        width: Image width in pixels
        height: Image height in pixels
        format: Image format

    Returns:
        Tuple of (size_in_mb, formatted_string)
        Example: (4.5, "~4.5 MB")
    """
    # Size estimates per format (KB per 1200x800 image)
    size_estimates = {
        'png': 100,    # ~100 KB per image
        'svg': 150,    # ~150 KB (varies widely)
        'pdf': 130,    # ~130 KB
        'webp': 60,    # ~60 KB
        'jpeg': 40,    # ~40 KB (lossy)
        'jpg': 40,
    }

    # Scale by resolution (linear approximation)
    base_pixels = 1200 * 800
    actual_pixels = width * height
    scale_factor = actual_pixels / base_pixels

    # Get base size estimate
    base_size_kb = size_estimates.get(format.lower(), 100)

    # Calculate total size
    total_size_kb = num_images * base_size_kb * scale_factor
    total_size_mb = total_size_kb / 1024

    # Account for ZIP compression (typically 20-30% reduction for PNGs)
    if num_images > 1:
        total_size_mb *= 0.75  # 25% reduction from ZIP

    # Format string
    if total_size_mb < 0.1:
        size_str = f"~{int(total_size_mb * 1024)} KB"
    elif total_size_mb < 1.0:
        size_str = f"~{total_size_mb:.1f} MB"
    else:
        size_str = f"~{total_size_mb:.1f} MB"

    return total_size_mb, size_str
