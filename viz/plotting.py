"""
Visualization helper functions for cube sequence diagrams.

This module provides utilities for creating Plotly figures displaying
n-cube filter/ideal diagrams with various visual options.
"""
from typing import Dict, Any, Tuple, List
import numpy as np
import plotly.graph_objects as go
import math


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert hex color to RGB tuple."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def _rgb_to_plotly(rgb: Tuple[int, int, int]) -> str:
    """Convert RGB tuple to Plotly color string."""
    return f'rgb({rgb[0]},{rgb[1]},{rgb[2]})'


def _ud_group_info(m: int, n: int) -> Dict[str, Any]:
    """
    Calculate Up/Down grouping information for a given m value.
    This must match the logic in core/utilities.py ud_group_info.

    Args:
        m: The m-value (1-indexed)
        n: Dimension of the cube

    Returns:
        Dictionary with G, block, t, direction, and pos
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


def _compute_cube_copy_separators(x: np.ndarray, y: np.ndarray, n: int) -> List[Dict[str, List[float]]]:
    """
    Compute separator lines for cube copies in square copies diagram (n even only).

    For n even, we have 2^(n/2) copies of an (n/2)-cube arranged in a pattern.
    The separators are diagonal lines with slopes +1 and -1 that divide the copies.

    Args:
        x: x-coordinates of all points
        y: y-coordinates of all points
        n: dimension of the cube

    Returns:
        List of line segments, each with 'x' and 'y' coordinate lists
    """
    if n % 2 != 0:
        return []

    # Placeholder - will implement separator logic later
    lines = []
    return lines


def _create_2cube_inset_diagrams(x: np.ndarray, y: np.ndarray, text_color: str) -> Dict[str, Any]:
    """
    Create Lex and Colex 2-cube inset diagrams for cube copies order.

    Args:
        x: x-coordinates of main diagram (to determine bounding box)
        y: y-coordinates of main diagram (to determine bounding box)
        text_color: Color for markers, lines, and text

    Returns:
        Dictionary with 'lex' and 'colex' diagram data
    """
    # Compute bounding box of main diagram
    x_min, x_max = np.min(x), np.max(x)
    y_min, y_max = np.min(y), np.max(y)

    # Size of inset diagrams (scale factor relative to main diagram)
    scale = 0.15 * min(x_max - x_min, y_max - y_min)

    # Diamond structure: bottom, left, right, top
    # Relative coordinates for a unit diamond
    diamond_x = np.array([0, -1, 1, 0])  # ∅, {1}, {2}, {1,2}
    diamond_y = np.array([0, 1, 1, 2])

    # Scale the diamond
    diamond_x = diamond_x * scale * 0.5
    diamond_y = diamond_y * scale * 0.5

    # Position Lex diagram in top-right
    # Align maximum coordinates: max(lex) = max(main)
    lex_max_x = np.max(diamond_x)
    lex_max_y = np.max(diamond_y)
    lex_offset_x = x_max - lex_max_x
    lex_offset_y = y_max - lex_max_y
    lex_x = diamond_x + lex_offset_x
    lex_y = diamond_y + lex_offset_y

    # Position Colex diagram in bottom-left
    # Align minimum coordinates: min(colex) = min(main)
    colex_min_x = np.min(diamond_x)
    colex_min_y = np.min(diamond_y)
    colex_offset_x = x_min - colex_min_x
    colex_offset_y = y_min - colex_min_y
    colex_x = diamond_x + colex_offset_x
    colex_y = diamond_y + colex_offset_y

    # Labels for hover text
    labels = ['∅', '{1}', '{2}', '{1,2}']

    # Lex order arrows: {1,2} → {1} → {2} → ∅ (indices: 3→1, 1→2, 2→0)
    lex_arrows = [
        (3, 1),  # {1,2} → {1}
        (1, 2),  # {1} → {2}
        (2, 0),  # {2} → ∅
    ]

    # Colex order arrows: ∅ → {1} → {2} → {1,2} (indices: 0→1, 1→2, 2→3)
    colex_arrows = [
        (0, 1),  # ∅ → {1}
        (1, 2),  # {1} → {2}
        (2, 3),  # {2} → {1,2}
    ]

    return {
        'lex': {
            'x': lex_x,
            'y': lex_y,
            'labels': labels,
            'arrows': lex_arrows,
            'color': text_color
        },
        'colex': {
            'x': colex_x,
            'y': colex_y,
            'labels': labels,
            'arrows': colex_arrows,
            'color': text_color
        }
    }


def _create_2cube_rectangle_inset_diagrams(x: np.ndarray, y: np.ndarray, text_color: str) -> Dict[str, Any]:
    """
    Create Lex and Colex 2-cube inset diagrams for square rectangles order.

    These are 45-degree rotated versions of the diamond diagrams used for square copies.
    Both diagrams are placed on the right side: Lex on top, Colex on bottom.

    Args:
        x: x-coordinates of main diagram (to determine bounding box)
        y: y-coordinates of main diagram (to determine bounding box)
        text_color: Color for markers, lines, and text

    Returns:
        Dictionary with 'lex' and 'colex' diagram data
    """
    # Compute bounding box of main diagram
    x_min, x_max = np.min(x), np.max(x)
    y_min, y_max = np.min(y), np.max(y)
    main_width = x_max - x_min
    main_height = y_max - y_min

    # Size of inset diagrams (scale independently for x and y)
    # This naturally handles both even n (square) and odd n (tall rectangle)
    scale_x = 0.15 * main_width
    scale_y = 0.15 * main_height

    # Rectangle structure (45-degree rotation of diamond):
    # Original diamond: ∅ at (0,0), {1} at (-1,1), {2} at (1,1), {1,2} at (0,2)
    # After 45-degree clockwise rotation: multiply by [[cos(-45), -sin(-45)], [sin(-45), cos(-45)]]
    # Which gives: ∅ at (0,0), {1} at (0,√2), {2} at (√2,0), {1,2} at (√2,√2)
    # Simplified to unit square: ∅ at (0,0), {1} at (0,1), {2} at (1,0), {1,2} at (1,1)
    rect_x = np.array([0, 0, 1, 1])  # ∅, {1}, {2}, {1,2}
    rect_y = np.array([0, 1, 0, 1])

    # Scale the rectangle (different scale for x and y)
    rect_x = rect_x * scale_x
    rect_y = rect_y * scale_y

    # Position both diagrams to the RIGHT of the main diagram
    # Add spacing to place diagrams beyond x_max
    spacing = 0.1 * main_width  # 10% of main diagram width as gap

    # Vertical shift toward center (0.2 times main diagram height)
    vertical_shift = 0.2 * main_height

    # Lex diagram at top-right (shifted down toward center)
    lex_offset_x = x_max + spacing - np.min(rect_x)
    lex_offset_y = y_max - np.max(rect_y) - vertical_shift
    lex_x = rect_x + lex_offset_x
    lex_y = rect_y + lex_offset_y

    # Colex diagram at bottom-right (shifted up toward center)
    colex_offset_x = x_max + spacing - np.min(rect_x)
    colex_offset_y = y_min - np.min(rect_y) + vertical_shift
    colex_x = rect_x + colex_offset_x
    colex_y = rect_y + colex_offset_y

    # Labels for hover text
    labels = ['∅', '{1}', '{2}', '{1,2}']

    # Lex order arrows: {1,2} → {1} → {2} → ∅ (indices: 3→1, 1→2, 2→0)
    # In rectangle: top-right → top-left → bottom-right → bottom-left
    lex_arrows = [
        (3, 1),  # {1,2} → {1}
        (1, 2),  # {1} → {2}
        (2, 0),  # {2} → ∅
    ]

    # Colex order arrows: ∅ → {1} → {2} → {1,2} (indices: 0→1, 1→2, 2→3)
    # In rectangle: bottom-left → top-left → bottom-right → top-right
    colex_arrows = [
        (0, 1),  # ∅ → {1}
        (1, 2),  # {1} → {2}
        (2, 3),  # {2} → {1,2}
    ]

    return {
        'lex': {
            'x': lex_x,
            'y': lex_y,
            'labels': labels,
            'arrows': lex_arrows,
            'color': text_color
        },
        'colex': {
            'x': colex_x,
            'y': colex_y,
            'labels': labels,
            'arrows': colex_arrows,
            'color': text_color
        }
    }


def _compute_rectangle_dividers(x: np.ndarray, y: np.ndarray, n: int) -> List[Dict[str, List[float]]]:
    """
    Compute dividing lines for square rectangles diagram.

    These lines separate the 2^(n/2) rectangles into hierarchical groups.
    Dividers are placed at midpoints between groups of unique coordinate values.

    For odd n: the number of vertical and horizontal lines swap compared to n-1.

    Args:
        x: x-coordinates of all points
        y: y-coordinates of all points
        n: dimension of the cube

    Returns:
        List of line segments, each with 'x' and 'y' coordinate lists
    """
    lines = []

    # Get unique coordinate values (rounded to avoid floating point issues)
    unique_x = sorted(set(np.round(x, 10)))
    unique_y = sorted(set(np.round(y, 10)))

    # Compute number of dividing lines
    if n % 2 == 0:
        # Even n: standard formula
        num_vert = 2**math.ceil(n/4) - 1
        num_horz = 2**math.ceil((n-2)/4) - 1
    else:
        # Odd n: swap the counts from n-1
        num_vert = 2**math.ceil((n-3)/4) - 1  # This is num_horz for n-1
        num_horz = 2**math.ceil((n-1)/4) - 1  # This is num_vert for n-1

    # Compute bounds for lines
    x_line_min, x_line_max = np.min(x), np.max(x)
    y_line_min, y_line_max = np.min(y), np.max(y)

    # Vertical dividers
    if num_vert > 0 and len(unique_x) > 0:
        num_vert_groups = num_vert + 1
        values_per_group = len(unique_x) // num_vert_groups

        for k in range(num_vert):
            # Midpoint between last value of group k and first value of group k+1
            last_of_group = unique_x[(k+1) * values_per_group - 1]
            first_of_next_group = unique_x[(k+1) * values_per_group]
            x_pos = (last_of_group + first_of_next_group) / 2

            lines.append({
                'x': [x_pos, x_pos],
                'y': [y_line_min, y_line_max]
            })

    # Horizontal dividers
    if num_horz > 0 and len(unique_y) > 0:
        num_horz_groups = num_horz + 1
        values_per_group = len(unique_y) // num_horz_groups

        for k in range(num_horz):
            # Midpoint between last value of group k and first value of group k+1
            last_of_group = unique_y[(k+1) * values_per_group - 1]
            first_of_next_group = unique_y[(k+1) * values_per_group]
            y_pos = (last_of_group + first_of_next_group) / 2

            lines.append({
                'x': [x_line_min, x_line_max],
                'y': [y_pos, y_pos]
            })

    return lines


# -----------------------------------------------------------------------------
# Color computation
# -----------------------------------------------------------------------------


def _compute_node_colors(
    m_value: int,
    cube_data: Dict[str, Any],
    options: Dict[str, Any]
) -> Tuple[List[str], List[str]]:
    """
    Compute node colors for bottom and top layers.

    Args:
        m_value: Current m-value (1-indexed)
        cube_data: Cube data dictionary from cube_sequence_info
        options: Visualization options

    Returns:
        Tuple of (bottom_colors, top_colors) - lists of color strings
    """
    N = len(cube_data['rank'])

    # Bottom layer: FUI features (Filter/Ideal Union)
    initial_color_hex = options.get('initial_color', '#BEBEBE')
    initial_color = _hex_to_rgb(initial_color_hex)
    bottom_colors = [_rgb_to_plotly(initial_color)] * N

    # Top layer: Sequence Sets features (starts transparent)
    transparent = 'rgba(0,0,0,0)'
    top_colors = [transparent] * N

    # Extract colors from options
    past_rgb = _hex_to_rgb(options.get('past_color', '#f6ff7a'))
    new_rgb = _hex_to_rgb(options.get('new_color', '#5cff5c'))
    indicate_ud_new_rgb = _hex_to_rgb(options.get('indicate_ud_new_color', '#ff5757'))
    fui_union_rgb = _hex_to_rgb(options.get('fui_union_color', '#000000'))
    fui_ud_rgb = _hex_to_rgb(options.get('fui_ud_color', '#00fffb'))
    indicate_ud_rgb = _hex_to_rgb(options.get('indicate_ud_color', '#9900ff'))

    m_idx = m_value - 1
    if m_idx < 0 or m_idx >= N:
        return bottom_colors, top_colors

    current_rank = cube_data['rank'][m_idx]

    # ===== BOTTOM LAYER: Filter and Ideal features =====

    # Show FUI Union
    if options.get('show_fui_union', False):
        if options.get('indicate_fui_ud', False):
            # Track which elements first came from filter vs ideal
            first_source = {}  # rank -> 'filter' or 'ideal'

            for m in range(1, m_value + 1):
                m_i = m - 1

                # Check filter elements first
                filter_ranks = cube_data['filter_ranks'][m_i]
                for rank in filter_ranks:
                    if rank not in first_source:
                        first_source[rank] = 'filter'

                # Then check ideal elements
                ideal_ranks = cube_data['ideal_ranks'][m_i]
                for rank in ideal_ranks:
                    if rank not in first_source:
                        first_source[rank] = 'ideal'

            # Color based on first source
            for rank, source in first_source.items():
                if source == 'filter':
                    bottom_colors[rank - 1] = _rgb_to_plotly(fui_union_rgb)
                else:  # source == 'ideal'
                    bottom_colors[rank - 1] = _rgb_to_plotly(fui_ud_rgb)
        else:
            # All FUI union elements use same color
            fui_union_set = set()
            for m in range(1, m_value + 1):
                m_i = m - 1
                # Add all filter elements
                for rank in cube_data['filter_ranks'][m_i]:
                    fui_union_set.add(rank)
                # Add all ideal elements
                for rank in cube_data['ideal_ranks'][m_i]:
                    fui_union_set.add(rank)

            # Color all elements in the FUI union
            for rank in fui_union_set:
                bottom_colors[rank - 1] = _rgb_to_plotly(fui_union_rgb)

    # Show new sets (higher priority than FUI union on bottom layer)
    if options.get('show_new', False):
        filter_new = cube_data['filter_new_ranks'][m_idx]
        ideal_new = cube_data['ideal_new_ranks'][m_idx]

        if options.get('indicate_ud_new', False):
            # Filter (up) → use new_color (green)
            # Ideal (down) → use indicate_ud_new_color (red)
            for rank in filter_new:
                bottom_colors[rank - 1] = _rgb_to_plotly(new_rgb)
            for rank in ideal_new:
                bottom_colors[rank - 1] = _rgb_to_plotly(indicate_ud_new_rgb)
        else:
            # Both filter and ideal use new_color (green)
            for rank in filter_new:
                bottom_colors[rank - 1] = _rgb_to_plotly(new_rgb)
            for rank in ideal_new:
                bottom_colors[rank - 1] = _rgb_to_plotly(new_rgb)

    # ===== TOP LAYER: Sequence Sets features =====

    # Show past sets
    if options.get('show_past', False) and m_value > 1:
        n_dim = int(np.log2(len(cube_data['rank'])))

        for prev_m in range(1, m_value):
            prev_idx = prev_m - 1
            prev_rank = cube_data['rank'][prev_idx]

            # Determine color based on indicate_ud setting
            if options.get('indicate_ud', False):
                info_prev = _ud_group_info(prev_m, n_dim)

                if info_prev['direction'] == "Down":
                    # Down - use Show Past Sets color (yellow)
                    top_colors[prev_rank - 1] = _rgb_to_plotly(past_rgb)
                else:
                    # Up - use Indicate Up/Down color (purple)
                    top_colors[prev_rank - 1] = _rgb_to_plotly(indicate_ud_rgb)
            else:
                # All past sets use Past Sets color
                top_colors[prev_rank - 1] = _rgb_to_plotly(past_rgb)

    # Current set (highest priority - always on top layer)
    if options.get('indicate_ud', False):
        n_dim = int(np.log2(len(cube_data['rank'])))
        info_cur = _ud_group_info(m_value, n_dim)

        if info_cur['direction'] == "Down":
            # Down - use Show Past Sets color (yellow)
            top_colors[current_rank - 1] = _rgb_to_plotly(past_rgb)
        else:
            # Up - use Indicate Up/Down color (purple)
            top_colors[current_rank - 1] = _rgb_to_plotly(indicate_ud_rgb)
    else:
        # Use past sets color
        top_colors[current_rank - 1] = _rgb_to_plotly(past_rgb)

    return bottom_colors, top_colors


# -----------------------------------------------------------------------------
# Main figure creation
# -----------------------------------------------------------------------------


def create_cube_figure(
    cube_data: Dict[str, Any],
    m_value: int,
    options: Dict[str, Any],
    reserved_path_slots: int = 0,
    reserved_tail_slots: int = 0
) -> go.Figure:
    """
    Create a Plotly figure for the cube sequence visualization.

    IMPORTANT: This function maintains a FIXED trace order for animation compatibility.
    When traces are conditionally shown/hidden, empty placeholder traces are used
    to maintain consistent trace indices across animation frames.

    Trace order:
    1. Inset diagram traces (if square copies order) - static
    2. Dividing lines (if show_cube_copies) - static, dashed
    3. Bottom layer markers - dynamic colors
    4. Top layer markers - dynamic colors
    5. Path lines (reserved slots based on max possible) - dynamic
    6. Tail lines (reserved slots based on tail_length setting) - dynamic

    Args:
        cube_data: Cube data dictionary from cube_sequence_info
        m_value: Current m-value (1-indexed, 1 to 2^n)
        options: Visualization options dictionary
        reserved_path_slots: Number of trace slots to reserve for path lines (for animation)
        reserved_tail_slots: Number of trace slots to reserve for tail lines (for animation)

    Returns:
        Plotly Figure object
    """
    # Extract coordinates
    x = cube_data['x_vals']
    y = cube_data['y_vals']
    N = len(x)
    n = int(np.log2(N))

    # Create figure
    fig = go.Figure()

    # Set background color
    bg_color = options.get('background', '#3C4B68')
    text_color = options.get('text_color', '#f5fba2')

    # Compute node colors for both layers
    bottom_colors, top_colors = _compute_node_colors(m_value, cube_data, options)

    # Get marker size
    marker_size = options.get('marker_size', 30)

    # Create text labels indexed by rank
    text = [''] * N
    R = cube_data['rank']
    S = cube_data['Sets']
    for i in range(N):
        rank = R[i]
        # Format set as {1, 2, 3} or ∅
        current_set = S[i]
        if len(current_set) > 0:
            set_str = '{' + ', '.join(map(str, current_set)) + '}'
        else:
            set_str = '∅'
        text[rank - 1] = f"<span style='display:block;text-align:center'>m = {i+1}<br>{set_str}</span>"

    # ===== SECTION 1: INSET DIAGRAMS (static, for "square copies" order) =====
    # Add these FIRST so they appear behind everything else
    if cube_data.get('OrderType') == 'square copies':
        insets = _create_2cube_inset_diagrams(x, y, text_color)

        for diagram_name, diagram_data in [('Lex', insets['lex']), ('Colex', insets['colex'])]:
            dx = diagram_data['x']
            dy = diagram_data['y']
            dlabels = diagram_data['labels']
            darrows = diagram_data['arrows']
            dcolor = diagram_data['color']

            # Draw arrow lines with arrowheads at midpoint
            for start_idx, end_idx in darrows:
                x_start, x_end = dx[start_idx], dx[end_idx]
                y_start, y_end = dy[start_idx], dy[end_idx]

                # Calculate midpoint for arrow placement
                mid_x = (x_start + x_end) / 2
                mid_y = (y_start + y_end) / 2

                # Draw line
                fig.add_trace(go.Scatter(
                    x=[x_start, x_end],
                    y=[y_start, y_end],
                    mode='lines',
                    line=dict(color=dcolor, width=1.5),
                    showlegend=False,
                    hoverinfo='skip'
                ))

                # Add arrowhead annotation at midpoint pointing in direction of arrow
                dx_arrow = (x_end - x_start) * 0.10
                dy_arrow = (y_end - y_start) * 0.10

                fig.add_annotation(
                    x=mid_x + dx_arrow,
                    y=mid_y + dy_arrow,
                    ax=mid_x - dx_arrow,
                    ay=mid_y - dy_arrow,
                    xref='x',
                    yref='y',
                    axref='x',
                    ayref='y',
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.3,
                    arrowwidth=2.0,
                    arrowcolor=dcolor,
                    opacity=1.0
                )

            # Draw markers (larger than line width)
            fig.add_trace(go.Scatter(
                x=dx,
                y=dy,
                mode='markers',
                marker=dict(
                    size=8,
                    color=dcolor,
                    line=dict(color=dcolor, width=1)
                ),
                text=dlabels,
                hoverinfo='text',
                showlegend=False,
                name=f'{diagram_name} 2-cube'
            ))

            # Add label text
            if diagram_name == 'Lex':
                label_x = np.mean(dx)
                label_y = np.min(dy) - (np.max(dy) - np.min(dy)) * 0.3
            else:  # Colex
                label_x = np.mean(dx)
                label_y = np.max(dy) + (np.max(dy) - np.min(dy)) * 0.3

            fig.add_annotation(
                x=label_x,
                y=label_y,
                text=diagram_name,
                showarrow=False,
                font=dict(size=14, color=text_color),
                xref='x',
                yref='y'
            )

    # ===== SECTION 1B: INSET DIAGRAMS (static, for "square rectangles" order) =====
    # Rectangle insets: both on right side, Lex on top, Colex on bottom
    if cube_data.get('OrderType') == 'square rectangles':
        insets = _create_2cube_rectangle_inset_diagrams(x, y, text_color)

        for diagram_name, diagram_data in [('Lex', insets['lex']), ('Colex', insets['colex'])]:
            dx = diagram_data['x']
            dy = diagram_data['y']
            dlabels = diagram_data['labels']
            darrows = diagram_data['arrows']
            dcolor = diagram_data['color']

            # Draw arrow lines with arrowheads at midpoint
            for start_idx, end_idx in darrows:
                x_start, x_end = dx[start_idx], dx[end_idx]
                y_start, y_end = dy[start_idx], dy[end_idx]

                # Calculate midpoint for arrow placement
                mid_x = (x_start + x_end) / 2
                mid_y = (y_start + y_end) / 2

                # Draw line
                fig.add_trace(go.Scatter(
                    x=[x_start, x_end],
                    y=[y_start, y_end],
                    mode='lines',
                    line=dict(color=dcolor, width=1.5),
                    showlegend=False,
                    hoverinfo='skip'
                ))

                # Add arrowhead annotation at midpoint pointing in direction of arrow
                dx_arrow = (x_end - x_start) * 0.10
                dy_arrow = (y_end - y_start) * 0.10

                fig.add_annotation(
                    x=mid_x + dx_arrow,
                    y=mid_y + dy_arrow,
                    ax=mid_x - dx_arrow,
                    ay=mid_y - dy_arrow,
                    xref='x',
                    yref='y',
                    axref='x',
                    ayref='y',
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.3,
                    arrowwidth=2.0,
                    arrowcolor=dcolor,
                    opacity=1.0
                )

            # Draw markers (larger than line width)
            fig.add_trace(go.Scatter(
                x=dx,
                y=dy,
                mode='markers',
                marker=dict(
                    size=8,
                    color=dcolor,
                    line=dict(color=dcolor, width=1)
                ),
                text=dlabels,
                hoverinfo='text',
                showlegend=False,
                name=f'{diagram_name} 2-cube'
            ))

            # Add label text - Lex label above, Colex label below
            label_x = np.mean(dx)
            if diagram_name == 'Lex':
                label_y = np.max(dy) + (np.max(dy) - np.min(dy)) * 0.3
            else:  # Colex
                label_y = np.min(dy) - (np.max(dy) - np.min(dy)) * 0.3

            fig.add_annotation(
                x=label_x,
                y=label_y,
                text=diagram_name,
                showarrow=False,
                font=dict(size=14, color=text_color),
                xref='x',
                yref='y'
            )

    # ===== SECTION 2: DIVIDING LINES (static, dashed) =====
    # Add these BEFORE dynamic traces so they stay in fixed positions
    show_cube_copies = options.get('show_cube_copies', False)

    if show_cube_copies and cube_data.get('OrderType') == 'square rectangles':
        divider_lines = _compute_rectangle_dividers(x, y, n)
        initial_color_hex = options.get('initial_color', '#BEBEBE')
        for line in divider_lines:
            fig.add_trace(go.Scatter(
                x=line['x'],
                y=line['y'],
                mode='lines',
                line=dict(color=initial_color_hex, width=1, dash='dash'),
                showlegend=False,
                hoverinfo='skip'
            ))

    elif show_cube_copies and cube_data.get('OrderType') == 'square copies':
        # Transform square copies coordinates to rectangle coordinates
        # Forward transformation: x' = x + y, y' = -x + y
        x_rect = x + y
        y_rect = -x + y

        # Compute dividers in rectangle space
        divider_lines = _compute_rectangle_dividers(x_rect, y_rect, n)
        initial_color_hex = options.get('initial_color', '#BEBEBE')

        # Transform divider endpoints back to square copies space
        for line in divider_lines:
            # Apply inverse transformation
            # Inverse matrix: [[0.5, -0.5], [0.5, 0.5]]
            # So: x = 0.5*x' - 0.5*y', y = 0.5*x' + 0.5*y'
            x_rect_line = np.array(line['x'])
            y_rect_line = np.array(line['y'])

            x_copies = 0.5 * x_rect_line - 0.5 * y_rect_line
            y_copies = 0.5 * x_rect_line + 0.5 * y_rect_line

            fig.add_trace(go.Scatter(
                x=x_copies.tolist(),
                y=y_copies.tolist(),
                mode='lines',
                line=dict(color=initial_color_hex, width=1, dash='dash'),
                showlegend=False,
                hoverinfo='skip'
            ))

    # ===== SECTION 3: BOTTOM LAYER (dynamic colors) =====
    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode='markers',
        marker=dict(
            size=marker_size,
            color=bottom_colors,
            line=dict(color=bottom_colors, width=1)
        ),
        text=text,
        hoverinfo='text',
        showlegend=False,
        name='Filter/Ideal'
    ))

    # ===== SECTION 4: TOP LAYER (dynamic colors) =====
    top_marker_size = (marker_size / 2) if options.get('use_half_marker', True) else marker_size
    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode='markers',
        marker=dict(
            size=top_marker_size,
            color=top_colors,
            line=dict(color=top_colors, width=0.5)
        ),
        text=text,
        hoverinfo='text',
        showlegend=False,
        name='Sequence Sets'
    ))

    # ===== SECTION 5: PATH LINES (dynamic, solid) =====
    # These connect new sets - number varies by m value
    # When reserved_path_slots > 0, always add that many traces for animation consistency
    path_lines_added = 0
    line_rgb = _hex_to_rgb(text_color)
    line_color = _rgb_to_plotly(line_rgb)

    if options.get('connect_new', False) and options.get('show_new', False):
        m_idx = m_value - 1
        if m_idx >= 0 and m_idx < len(cube_data['new_path_lines']):
            path_data = cube_data['new_path_lines'][m_idx]
            if path_data.size > 0 and path_data.shape[0] == 4:
                for i in range(path_data.shape[1]):
                    fig.add_trace(go.Scatter(
                        x=[path_data[0, i], path_data[1, i]],
                        y=[path_data[2, i], path_data[3, i]],
                        mode='lines',
                        line=dict(color=line_color, width=2),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
                    path_lines_added += 1

    # Pad with empty path line traces if using reserved slots
    while path_lines_added < reserved_path_slots:
        fig.add_trace(go.Scatter(
            x=[],
            y=[],
            mode='lines',
            line=dict(color=line_color, width=2),
            showlegend=False,
            hoverinfo='skip'
        ))
        path_lines_added += 1

    # ===== SECTION 6: TAIL LINES (dynamic, solid) =====
    # Connect current set backward L steps
    # When reserved_tail_slots > 0, always add that many traces for animation consistency
    tail_lines_added = 0
    tail_length = options.get('tail_length', 0)
    tail_hex = options.get('tail_color', '#FF8C00')
    tail_rgb = _hex_to_rgb(tail_hex)
    tail_color = _rgb_to_plotly(tail_rgb)

    if tail_length > 0 and m_value > 1:
        # Draw lines from m to m-1, m-1 to m-2, ..., m-(L-1) to m-L
        for step in range(min(tail_length, m_value - 1)):
            m_from = m_value - step
            m_to = m_value - step - 1

            # Get indices (m values are 1-indexed, arrays are 0-indexed)
            idx_from = m_from - 1
            idx_to = m_to - 1

            # Get ranks
            rank_from = cube_data['rank'][idx_from]
            rank_to = cube_data['rank'][idx_to]

            # Get coordinates (ranks are 1-indexed, arrays are 0-indexed)
            x_from = x[rank_from - 1]
            y_from = y[rank_from - 1]
            x_to = x[rank_to - 1]
            y_to = y[rank_to - 1]

            # Draw tail line
            fig.add_trace(go.Scatter(
                x=[x_from, x_to],
                y=[y_from, y_to],
                mode='lines',
                line=dict(color=tail_color, width=2),
                showlegend=False,
                hoverinfo='skip'
            ))
            tail_lines_added += 1

    # Pad with empty tail line traces if using reserved slots
    while tail_lines_added < reserved_tail_slots:
        fig.add_trace(go.Scatter(
            x=[],
            y=[],
            mode='lines',
            line=dict(color=tail_color, width=2),
            showlegend=False,
            hoverinfo='skip'
        ))
        tail_lines_added += 1

    # Update layout
    fig.update_layout(
        uirevision='constant',
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font=dict(color=text_color),
        hoverlabel=dict(
            font_size=16,
            align='auto'
        ),
        xaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            autorange=True
        ),
        yaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            autorange=True
        ),
        margin=dict(l=20, r=20, t=20, b=20),
        autosize=True,
        hovermode='closest'
    )

    return fig
