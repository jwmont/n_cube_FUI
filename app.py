import json
import os
from dash import Dash, dcc, html, Input, Output, State, callback, ctx, MATCH, Patch
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import numpy as np
import math
from cube_sequence_info import load_sequences, cube_sequence_info

# =========================================================
# Constants and Defaults
# =========================================================

DEFAULT_STATE = {
    "seq_n_value": 6,
    "seq_m_values": "1:64",
    "seq_order_type": "square copies",
    "seq_marker_size": 30,  # default overridden dynamically by n
    "seq_allow_arrow_keys": True,
    "seq_show_past": True,
    "seq_indicate_ud": True,  # Changed to True
    "seq_use_half_marker": True,
    "seq_tail_length": 0,
    "seq_tail_color": "#FF8C00",  # Tail Lines color (Orange)
    "fui_show_union": True,
    "fui_indicate_ud": True,  # Changed to True
    "fui_show_new": True,
    "fui_indicate_ud_new": True,  # Changed to True
    "fui_connect_new": True,
    "shad_identify_k": False,
    "shad_k_value": 0,
    "shad_indicator": "Square",
    "shad_shade_shadow": False,
    "shad_indicate": False,
    "col_background": "#3C4B68",
    "col_text": "#f5fba2",  # Changed from #FFFFE0 to #f5fba2
    "col_input_background": "#3c4b68",  # Changed from #000000 to #3c4b68
    "seq_show_past_color": "#f6ff7a",  # Yellow-green for Past Sets
    "seq_indicate_ud_color": "#bf70ff",  # Purple for Up/Down Indicator
    "fui_show_union_color": "#000000",  # Black for FUI Union
    "fui_indicate_ud_color": "#61d7ff",  # Light blue for FUI Up/Down
    "fui_show_new_color": "#5cff5c",  # Light green for New Sets
    "fui_indicate_ud_new_color": "#ff5757",  # Light red for New Sets Up/Down
    "shad_shade_color": "#00FF00",
    "shad_indicate_color": "#FF0000",
}

# =========================================================
# Helper Functions
# =========================================================

def ud_block_size(G: int, n: int) -> int:
    """Backward-compatible: size of each Down/Up block.

    Even n:  G Down, G Up
    Odd n:   2G Down, 2G Up

    NOTE: For odd n, the *group indexing* differs from the even-n case.
    Use ud_group_info(m, n) for correct (G, block, t, direction, position).
    """
    return 2 * G if (n % 2 == 1) else G


def ud_group_info(m: int, n: int):
    """Parity-correct Up/Down grouping parameters for a given m and n.

    Returns a dict with:
      G: group index (1,2,3,...)
      block: size of each block (Down and Up)
      t: 1-based position within the combined (Down+Up) group
      direction: 'Down' or 'Up'
      pos: 1-based position within the current block

    Even n:
      group size = 2G (G Down, G Up)
      cumulative length through group G = G(G+1)

    Odd n:
      group size = 4G (2G Down, 2G Up)
      cumulative length through group G = 2G(G+1)
    """
    if n % 2 == 0:
        # Even n (original behavior)
        G = math.ceil((math.sqrt(1 + 4*m) - 1) / 2)
        t = m - G*(G-1)              # 1..2G
        block = G                    # Down block length
    else:
        # Odd n: doubled sequence => group lengths are doubled (4G total)
        # Find smallest G such that m <= 2*G*(G+1)
        G = math.ceil((-1 + math.sqrt(1 + 2*m)) / 2)
        t = m - 2*(G-1)*G            # 1..4G
        block = 2*G                  # Down block length

    if t <= block:
        direction = "Down"
        pos = t
    else:
        direction = "Up"
        pos = t - block

    return {"G": G, "block": block, "t": t, "direction": direction, "pos": pos}


def lighten_hex(hex_color, factor=0.10):
    factor = max(0.0, min(factor, 1.0))
    hex_color = hex_color.lstrip("#")
    r, g, b = (
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16),
    )
    r = int(r + factor * (255 - r))
    g = int(g + factor * (255 - g))
    b = int(b + factor * (255 - b))
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_luminance(hex_color):
    hex_color = hex_color.lstrip("#")
    r, g, b = (
        int(hex_color[0:2], 16) / 255.0,
        int(hex_color[2:4], 16) / 255.0,
        int(hex_color[4:6], 16) / 255.0,
    )
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def auto_text_color(bg_hex):
    return "#FFFFFF" if hex_luminance(bg_hex) < 0.5 else "#000000"


def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def rgb_to_plotly(r, g, b):
    return f"rgb({r},{g},{b})"


def parse_m_values(m_str, n):
    """Parse m values string into list of integers - HANDLES MATLAB SYNTAX"""
    m_str = m_str.strip().lower()
    max_val = 2**n
    
    if m_str == "all":
        return list(range(1, max_val + 1))
    
    # Check for MATLAB-style range: "start:stop" or "start:step:stop"
    if ':' in m_str and not m_str.startswith('['):
        parts = m_str.split(':')
        try:
            if len(parts) == 2:
                start, stop = int(parts[0]), int(parts[1])
                return list(range(start, stop + 1))
            elif len(parts) == 3:
                start, step, stop = int(parts[0]), int(parts[1]), int(parts[2])
                return list(range(start, stop + 1, step))
        except:
            pass
    
    try:
        result = eval(m_str)
        if isinstance(result, int):
            result = [result]
        elif isinstance(result, range):
            result = list(result)
        result = [int(m) for m in result]
        result = [m for m in result if 1 <= m <= max_val]
        return result if result else [1]
    except:
        try:
            result = [int(x.strip()) for x in m_str.split(',') if x.strip()]
            result = [m for m in result if 1 <= m <= max_val]
            return result if result else [1]
        except:
            return [1]


def compute_cube_data(n, order_type='cube copies'):
    """Load sequences and compute cube info - CACHED"""
    sequences_dir = os.path.join(os.path.dirname(__file__), 'sequences')
    S = load_sequences(n, sequences_dir)
    result = cube_sequence_info(S, order_type)
    return result


def get_node_colors(result, m_value, options):
    """Compute node colors for a given m value based on display options
    
    Returns two color arrays:
    - bottom_colors: Filter/Ideal features (FUI Union, Show New) - full marker size
    - top_colors: Sequence Sets features (Show Past, Current) - half marker size
    """
    N = len(result['rank'])
    
    # Use light gray for initial markers to match the white edge appearance
    initial_color = (190, 190, 190)  # Darker light-gray for light theme contrast  # Light gray, similar to white edge
    bottom_colors = [rgb_to_plotly(*initial_color)] * N
    
    # Top layer starts transparent - only show Sequence Sets features
    transparent = 'rgba(0,0,0,0)'
    top_colors = [transparent] * N
    
    past_rgb = hex_to_rgb(options['past_color'])
    new_rgb = hex_to_rgb(options['new_color'])  # Green - for filter (up)
    current_rgb = past_rgb  # Current set uses same color as Past Sets
    
    # Color for ideal (down) when indicate_ud_new is True
    indicate_ud_new_rgb = hex_to_rgb(options['indicate_ud_new_color'])  # Red
    
    # Colors for FUI Union
    fui_union_rgb = hex_to_rgb(options['fui_union_color'])  # Blue - for filter source
    fui_ud_rgb = hex_to_rgb(options['fui_ud_color'])  # Pink - for ideal source
    
    m_idx = m_value - 1
    
    if m_idx < 0 or m_idx >= N:
        return bottom_colors, top_colors
    
    current_rank = result['rank'][m_idx]
    
    # ===== BOTTOM LAYER: Filter and Ideal features =====
    
    # Show FUI Union: union of all filter and ideal elements for m <= current_m
    if options['show_fui_union']:
        if options['indicate_fui_ud']:
            # Track which elements first came from filter vs ideal
            first_source = {}  # rank -> 'filter' or 'ideal'
            
            for m in range(1, m_value + 1):
                m_i = m - 1
                
                # Check filter elements first
                filter_ranks = result['filter_ranks'][m_i]
                for rank in filter_ranks:
                    if rank not in first_source:
                        first_source[rank] = 'filter'
                
                # Then check ideal elements
                ideal_ranks = result['ideal_ranks'][m_i]
                for rank in ideal_ranks:
                    if rank not in first_source:
                        first_source[rank] = 'ideal'
            
            # Color based on first source
            for rank, source in first_source.items():
                if source == 'filter':
                    bottom_colors[rank - 1] = rgb_to_plotly(*fui_union_rgb)  # Blue
                else:  # source == 'ideal'
                    bottom_colors[rank - 1] = rgb_to_plotly(*fui_ud_rgb)  # Pink
        else:
            # All FUI union elements use same color
            fui_union_set = set()
            for m in range(1, m_value + 1):
                m_i = m - 1
                # Add all filter elements
                filter_ranks = result['filter_ranks'][m_i]
                for rank in filter_ranks:
                    fui_union_set.add(rank)
                # Add all ideal elements
                ideal_ranks = result['ideal_ranks'][m_i]
                for rank in ideal_ranks:
                    fui_union_set.add(rank)
            
            # Color all elements in the FUI union
            for rank in fui_union_set:
                bottom_colors[rank - 1] = rgb_to_plotly(*fui_union_rgb)
    
    # Show new sets (has higher priority than FUI union on bottom layer)
    if options['show_new']:
        filter_new = result['filter_new_ranks'][m_idx]
        ideal_new = result['ideal_new_ranks'][m_idx]
        
        if options['indicate_ud_new']:
            # When Indicate Up/Down is checked:
            # Filter (up) → use new_color (green - fui_show_new_color)
            # Ideal (down) → use indicate_ud_new_color (red - fui_indicate_ud_new_color)
            for rank in filter_new:
                bottom_colors[rank - 1] = rgb_to_plotly(*new_rgb)
            for rank in ideal_new:
                bottom_colors[rank - 1] = rgb_to_plotly(*indicate_ud_new_rgb)
        else:
            # When Indicate Up/Down is unchecked:
            # Both filter and ideal use new_color (green - fui_show_new_color)
            for rank in filter_new:
                bottom_colors[rank - 1] = rgb_to_plotly(*new_rgb)
            for rank in ideal_new:
                bottom_colors[rank - 1] = rgb_to_plotly(*new_rgb)
    
    # ===== TOP LAYER: Sequence Sets features =====
    
    # Show past sets (from Sequence Sets section)
    if options['show_past'] and m_value > 1:
        # Dimension inferred from result size
        n_dim = int(np.log2(len(result['rank'])))

        # Get the Up/Down Indicator color
        indicate_ud_rgb = hex_to_rgb(options['indicate_ud_color'])

        for prev_m in range(1, m_value):
            prev_idx = prev_m - 1
            prev_rank = result['rank'][prev_idx]

            # Determine color based on indicate_ud setting
            if options['indicate_ud']:
                info_prev = ud_group_info(prev_m, n_dim)

                if info_prev['direction'] == "Down":
                    # Down - use Past Sets color
                    top_colors[prev_rank - 1] = rgb_to_plotly(*past_rgb)
                else:
                    # Up - use Up/Down Indicator color
                    top_colors[prev_rank - 1] = rgb_to_plotly(*indicate_ud_rgb)
            else:
                # All past sets use Past Sets color
                top_colors[prev_rank - 1] = rgb_to_plotly(*past_rgb)
    
    # Current set (highest priority - always on top layer)
    # Apply Up/Down indicator logic if enabled
    if options['show_past'] and options['indicate_ud']:
        n_dim = int(np.log2(len(result['rank'])))
        info_cur = ud_group_info(m_value, n_dim)

        if info_cur['direction'] == "Down":
            # Down - use Past Sets color
            top_colors[current_rank - 1] = rgb_to_plotly(*past_rgb)
        else:
            # Up - use Up/Down Indicator color
            indicate_ud_rgb = hex_to_rgb(options['indicate_ud_color'])
            top_colors[current_rank - 1] = rgb_to_plotly(*indicate_ud_rgb)
    else:
        # Use current color (past sets color)
        top_colors[current_rank - 1] = rgb_to_plotly(*current_rgb)
    
    return bottom_colors, top_colors


def create_visualization(result, m_value, options):
    """Create the Plotly figure for the cube visualization"""
    
    fig = go.Figure()
    
    x = result['x_vals']
    y = result['y_vals']
    order_type = result['OrderType']
    N = len(result['rank'])  # Define N first
    
    bottom_colors, top_colors = get_node_colors(result, m_value, options)
    
    marker_size = options['marker_size']
    
    # Create text labels indexed by rank (not sequence position)
    # For rank r (1-indexed), we need the set that has that rank
    text = [''] * N
    R = result['rank']
    S = result['Sets']
    for i in range(N):
        rank = R[i]  # 1-indexed rank of set S[i]
        text[rank - 1] = f"Set {i+1}: {S[i]}"  # Store at 0-indexed position rank-1
    
    # ===== BOTTOM LAYER: Filter and Ideal colors (full marker size) =====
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
    
    # ===== PATH LINES: Between bottom and top layers =====
    if options['connect_new'] and options['show_new']:
        m_idx = m_value - 1
        if m_idx >= 0 and m_idx < len(result['new_path_lines']):
            path_data = result['new_path_lines'][m_idx]
            if path_data.size > 0 and path_data.shape[0] == 4:
                # Use global text color for Connect New Lines
                line_rgb = hex_to_rgb(options['text_color'])
                line_color = rgb_to_plotly(*line_rgb)
                for i in range(path_data.shape[1]):
                    fig.add_trace(go.Scatter(
                        x=[path_data[0, i], path_data[1, i]],
                        y=[path_data[2, i], path_data[3, i]],
                        mode='lines',
                        line=dict(color=line_color, width=2),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
# ===== TOP LAYER: Sequence Sets colors (marker size depends on use_half_marker) =====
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
        text=text,  # Use same rank-indexed text from bottom layer
        hoverinfo='text',
        showlegend=False,
        name='Sequence Sets'
    ))
    
    # ===== TAIL LINES: Connect current set backward L steps =====
    tail_length = options.get('tail_length', 0)
    if tail_length > 0 and m_value > 1:
        # Tail line color from Colors tab (Tail Lines)
        tail_hex = options.get('tail_color') or '#FF8C00'
        tail_rgb = hex_to_rgb(tail_hex)
        tail_color = rgb_to_plotly(*tail_rgb)

        # Draw lines from m to m-1, m-1 to m-2, ..., m-(L-1) to m-L
        for step in range(min(tail_length, m_value - 1)):
            m_from = m_value - step
            m_to = m_value - step - 1
            
            # Get indices (m values are 1-indexed, arrays are 0-indexed)
            idx_from = m_from - 1
            idx_to = m_to - 1
            
            # Get ranks
            rank_from = result['rank'][idx_from]
            rank_to = result['rank'][idx_to]
            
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

    n = int(np.log2(len(result['rank'])))
    # Axis bounds handled by Plotly autorange
    # (manual range logic removed; no else-branch needed)
    fig.update_layout(
        uirevision='constant',  # Maintain zoom/pan state and help with sizing
        paper_bgcolor=options['background'],
        plot_bgcolor=options['background'],
        font=dict(color=options['text_color']),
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
        autosize=True  # Allow auto-resizing to fill container
    )
    
    return fig


# =========================================================
# Initialize Dash App
# =========================================================

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

# Inject custom CSS to override Bootstrap tab styling
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            :root {
                --text-color: ''' + DEFAULT_STATE['col_text'] + ''';
                --bg-color: ''' + DEFAULT_STATE['col_background'] + ''';
                --input-bg-color: ''' + DEFAULT_STATE['col_input_background'] + ''';
            }
            /* Tab title styling - use global text color and background color */
            .nav-tabs .nav-link {
                color: var(--text-color) !important;
                background-color: var(--input-bg-color) !important;
                border: none !important;
            }
            .nav-tabs .nav-link.active {
                color: var(--text-color) !important;
                background-color: var(--input-bg-color) !important;
                border: none !important;
            }
            .nav-tabs {
                background-color: var(--input-bg-color) !important;
                border: none !important;
            }
            /* Dropdown text styling - force global text color for ALL states */
            .Select-control {
                background-color: var(--input-bg-color) !important;
                color: var(--text-color) !important;
            }
            .Select-placeholder,
            .Select-value,
            .Select-value-label,
            .Select-input input {
                color: var(--text-color) !important;
            }
            .Select-menu-outer,
            .Select-menu {
                background-color: var(--input-bg-color) !important;
                color: var(--text-color) !important;
            }
            .Select-option {
                background-color: var(--input-bg-color) !important;
                color: var(--text-color) !important;
            }
            .Select-option.is-focused {
                background-color: rgba(0,0,0,0.08) !important;
                color: var(--text-color) !important;
            }
            .Select-option.is-selected {
                background-color: rgba(0,0,0,0.16) !important;
                color: var(--text-color) !important;
            }
            /* Disabled checkbox styling - dim the checkbox and label */
            input[type="checkbox"]:disabled {
                opacity: 0.4;
                cursor: not-allowed;
            }
            input[type="checkbox"]:disabled + label,
            .form-check-input:disabled ~ .form-check-label {
                opacity: 0.4;
                cursor: not-allowed;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''
server = app.server  # For deployment

# =========================================================
# Layout
# =========================================================

app.layout = dbc.Container([
    # Storage for computed data and state
    dcc.Store(id='cube-data-store', data=None),
    dcc.Store(id='nav-index-store', data=0),
    dcc.Store(id='m-list-store', data=parse_m_values(DEFAULT_STATE['seq_m_values'], DEFAULT_STATE['seq_n_value'])),
    dcc.Store(id='ui-trigger-store', data=0),  # Triggers visualization update when UI changes
    dcc.Store(id='color-update-trigger', data=0),  # Triggers color updates
    
    dbc.Row([
        # Sidebar
        dbc.Col([
            html.H3("Controls", className="mb-3", style={'color': DEFAULT_STATE['col_text']}),
            
            dbc.Tabs([
                # Sequences Tab
                dbc.Tab([
                    html.Div(id='sequences-tab-content', children=[
                        html.Label("Sequence Choice", className="fw-bold mt-3", style={'color': DEFAULT_STATE['col_text']}),
                        html.Br(),
                        html.Label("n Value", className="mt-2", style={'color': DEFAULT_STATE['col_text']}),
                        dcc.Dropdown(
                            id='n-value-dropdown',
                            options=[{'label': str(i), 'value': i} for i in range(3, 13)],
                            value=DEFAULT_STATE['seq_n_value'],
                            clearable=False,
                            style={'backgroundColor': DEFAULT_STATE['col_input_background'], 'color': DEFAULT_STATE['col_text']}
                        ),
                        
                        html.Label("m Values", className="mt-2", style={'color': DEFAULT_STATE['col_text']}),
                        dcc.Input(
                            id='m-values-input',
                            type='text',
                            value=DEFAULT_STATE['seq_m_values'],
                            style={'width': '100%', 'backgroundColor': DEFAULT_STATE['col_input_background'], 'color': DEFAULT_STATE['col_text']}
                        ),
                        
                        dbc.Checkbox(
                            id='allow-arrows-checkbox',
                            label="Allow arrow keys navigation",
                            value=DEFAULT_STATE['seq_allow_arrow_keys'],
                            className="mt-2",
                            label_style={'color': DEFAULT_STATE['col_text']}
                        ),
                        
                        html.Label("Diagram Type", className="mt-3", style={'color': DEFAULT_STATE['col_text']}),
                        dcc.Dropdown(
                            id='order-type-dropdown',
                            options=[
                                {'label': 'Hasse k-based lex', 'value': 'lexicographic'},
                                {'label': 'Hasse k-based colex', 'value': 'colex'},
                                {'label': '2-cube copies', 'value': 'square copies'},
                                {'label': '3-cube copies', 'value': 'cube copies'},
                                {'label': '4-cube copies', 'value': '4-cube copies'},
                            ],
                            value=DEFAULT_STATE['seq_order_type'],
                            clearable=False,
                            style={'backgroundColor': DEFAULT_STATE['col_input_background'], 'color': DEFAULT_STATE['col_text']}
                        ),
                        
                        html.Label("Marker Size", className="mt-2", style={'color': DEFAULT_STATE['col_text']}),
                        dcc.Input(
                            id='marker-size-input',
                            type='number',
                            value=DEFAULT_STATE['seq_marker_size'],
                            min=1,
                            max=100,
                            step=1,
                            style={'width': '100%', 'backgroundColor': DEFAULT_STATE['col_input_background'], 'color': DEFAULT_STATE['col_text']}
                        ),
                        
                        html.Hr(),
                        html.Label("Sequence Sets", className="fw-bold", style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='seq-show-past', label="Show Past Sets", value=DEFAULT_STATE['seq_show_past'], label_style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='seq-indicate-ud', label="Indicate Up/Down", value=DEFAULT_STATE['seq_indicate_ud'], label_style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='seq-use-half-marker', label="Use 1/2 Marker Size", value=DEFAULT_STATE['seq_use_half_marker'], label_style={'color': DEFAULT_STATE['col_text']}),
                        html.Label("Tail Length", className="mt-2", style={'color': DEFAULT_STATE['col_text']}),
                        dcc.Input(id='seq-tail-length', type='number', value=DEFAULT_STATE['seq_tail_length'], min=0, step=1, style={'width': '100%', 'backgroundColor': DEFAULT_STATE['col_input_background'], 'color': DEFAULT_STATE['col_text']}),
                        
                        html.Hr(),
                        html.Label("Filter and Ideal", className="fw-bold", style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='fui-show-union', label="Show FUI Union", value=DEFAULT_STATE['fui_show_union'], label_style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='fui-indicate-ud', label="Indicate Up/Down", value=DEFAULT_STATE['fui_indicate_ud'], label_style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='fui-show-new', label="Show New Sets", value=DEFAULT_STATE['fui_show_new'], label_style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='fui-indicate-ud-new', label="Indicate Up/Down", value=DEFAULT_STATE['fui_indicate_ud_new'], label_style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='fui-connect-new', label="Connect New Sets", value=DEFAULT_STATE['fui_connect_new'], label_style={'color': DEFAULT_STATE['col_text']}),
                        
                        html.Hr(),
                        html.Label("Shade and Shadow (NO CODE YET)", className="fw-bold", style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='shad-identify-k', label="Identify k-sets", value=DEFAULT_STATE['shad_identify_k'], label_style={'color': DEFAULT_STATE['col_text']}),
                        html.Label("k Value", className="mt-2", style={'color': DEFAULT_STATE['col_text']}),
                        dcc.Input(id='shad-k-value', type='number', value=DEFAULT_STATE['shad_k_value'], min=0, step=1, style={'width': '100%', 'backgroundColor': DEFAULT_STATE['col_input_background'], 'color': DEFAULT_STATE['col_text']}),
                        html.Label("Indicator", className="mt-2", style={'color': DEFAULT_STATE['col_text']}),
                        dcc.Dropdown(
                            id='shad-indicator',
                            options=[
                                {'label': 'Square', 'value': 'Square'},
                                {'label': 'Diamond', 'value': 'Diamond'},
                                {'label': 'Circle', 'value': 'Circle'},
                            ],
                            value=DEFAULT_STATE['shad_indicator'],
                            clearable=False,
                            style={'backgroundColor': DEFAULT_STATE['col_input_background'], 'color': DEFAULT_STATE['col_text']}
                        ),
                        dbc.Checkbox(id='shad-shade-shadow', label="Shade/Shadow", value=DEFAULT_STATE['shad_shade_shadow'], className="mt-2", label_style={'color': DEFAULT_STATE['col_text']}),
                        dbc.Checkbox(id='shad-indicate', label="Indicate Shade/Shadow", value=DEFAULT_STATE['shad_indicate'], label_style={'color': DEFAULT_STATE['col_text']}),
                    ], style={'padding': '10px', 'backgroundColor': 'transparent'})
                ], label="Sequences"),
                
                # Colors Tab
                dbc.Tab([
                    html.Div(id='colors-tab-content', children=[
                        # Theme Selector
                        html.Label("Theme", className="fw-bold", style={'color': DEFAULT_STATE['col_text']}),
                        dcc.Dropdown(
                            id='theme-dropdown',
                            options=[
                                {'label': 'Dark', 'value': 'dark'},
                                {'label': 'Light', 'value': 'light'},
                            ],
                            value='dark',
                            clearable=False,
                            style={'backgroundColor': DEFAULT_STATE['col_input_background'], 'color': DEFAULT_STATE['col_text'], 'marginBottom': '15px'}
                        ),
                        
                        html.Hr(),
                        
                        # Background
                        dbc.Row([
                            dbc.Col(dbc.Input(id='col-background', type='color', value=DEFAULT_STATE['col_background'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("Background", className="mt-2", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-3 align-items-center"),
                        
                        # Text
                        dbc.Row([
                            dbc.Col(dbc.Input(id='col-text', type='color', value=DEFAULT_STATE['col_text'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("Text", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                        
                        # Input Backgrounds
                        dbc.Row([
                            dbc.Col(dbc.Input(id='col-input-background', type='color', value=DEFAULT_STATE['col_input_background'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("Input Backgrounds", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                        
                        html.Hr(),
                        html.Label("Sequence Sets", className="fw-bold", style={'color': DEFAULT_STATE['col_text']}),
                        
                        # Past Sets
                        dbc.Row([
                            dbc.Col(dbc.Input(id='seq-show-past-color', type='color', value=DEFAULT_STATE['seq_show_past_color'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("Past Sets", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                        
                        # Up/Down Indicator
                        dbc.Row([
                            dbc.Col(dbc.Input(id='seq-indicate-ud-color', type='color', value=DEFAULT_STATE['seq_indicate_ud_color'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("Up/Down Indicator", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),

                        # Tail Lines
                        dbc.Row([
                            dbc.Col(dbc.Input(id='seq-tail-color', type='color', value=DEFAULT_STATE['seq_tail_color'],
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("Tail Lines", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                        
                        html.Hr(),
                        html.Label("Filter and Ideal", className="fw-bold", style={'color': DEFAULT_STATE['col_text']}),
                        
                        # FUI Union
                        dbc.Row([
                            dbc.Col(dbc.Input(id='fui-show-union-color', type='color', value=DEFAULT_STATE['fui_show_union_color'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("FUI Union", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                        
                        # Up/Down Indicator
                        dbc.Row([
                            dbc.Col(dbc.Input(id='fui-indicate-ud-color', type='color', value=DEFAULT_STATE['fui_indicate_ud_color'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("Up/Down Indicator", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                        
                        # New Sets
                        dbc.Row([
                            dbc.Col(dbc.Input(id='fui-show-new-color', type='color', value=DEFAULT_STATE['fui_show_new_color'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("New Sets", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                        
                        # New Sets Up/Down Indicator
                        dbc.Row([
                            dbc.Col(dbc.Input(id='fui-indicate-ud-new-color', type='color', value=DEFAULT_STATE['fui_indicate_ud_new_color'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("New Sets Up/Down Indicator", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                        
                        html.Hr(),
                        html.Label("Shade and Shadow", className="fw-bold", style={'color': DEFAULT_STATE['col_text']}),
                        
                        # Shade/Shadow
                        dbc.Row([
                            dbc.Col(dbc.Input(id='shad-shade-color', type='color', value=DEFAULT_STATE['shad_shade_color'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("Shade/Shadow", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                        
                        # Shade/Shadow Indicator
                        dbc.Row([
                            dbc.Col(dbc.Input(id='shad-indicate-color', type='color', value=DEFAULT_STATE['shad_indicate_color'], 
                                            style={'width': '50px', 'height': '40px', 'padding': '0'}), width='auto'),
                            dbc.Col(html.Label("Shade/Shadow Indicator", style={'color': DEFAULT_STATE['col_text']}), width='auto'),
                        ], className="mt-2 align-items-center"),
                    ], style={'padding': '10px', 'backgroundColor': 'transparent'})
                ], label="Colors"),
                
                # Images Tab
                dbc.Tab([
                    html.Div(id='images-tab-content', children=[
                        html.H5("Images", className="mt-3", style={'color': DEFAULT_STATE['col_text']}),
                        html.P("Image-related options will go here.", style={'color': DEFAULT_STATE['col_text']}),
                    ], style={'padding': '10px', 'backgroundColor': 'transparent'})
                ], label="Images"),
            ]),
        ], width=3, id='sidebar-column', style={'backgroundColor': lighten_hex(DEFAULT_STATE['col_background'], 0.10), 'height': '100vh', 'overflowY': 'auto'}),
        
        # Main content
        dbc.Col([
            # Plot and Right Panel side by side
            dbc.Row([
                # Plot on left - full height
                dbc.Col([
                    html.Div([
                        dcc.Graph(
                            id='cube-graph', 
                            config={'displayModeBar': False, 'responsive': True},
                            style={'height': 'calc(100vh - 40px)', 'width': '100%'},
                            responsive=True  # Enable responsive behavior for proper initial sizing
                        ),
                    ], style={'height': 'calc(100vh - 40px)', 'overflow': 'hidden'}),
                ], width=10),
                
                # Right panel - Navigation buttons + Info stacked vertically
                dbc.Col([
                    # Navigation buttons stacked vertically
                    html.Div([
                        dbc.Button(
                            html.Div([
                                html.Span("⏮️", style={'fontSize': '24px', 'marginRight': '8px'}),
                                html.Span("Beginning")
                            ], style={'display': 'flex', 'alignItems': 'center', 'justifyContent': 'flex-start'}),
                            id='goto-first-button', 
                            color="secondary", 
                            className="mb-2 w-100", 
                            disabled=False,
                            style={'textAlign': 'left'}
                        ),
                        dbc.Button(
                            html.Div([
                                html.Span("⬅️", style={'fontSize': '24px', 'marginRight': '8px'}),
                                html.Span("Back")
                            ], style={'display': 'flex', 'alignItems': 'center', 'justifyContent': 'flex-start'}),
                            id='back-button', 
                            color="secondary", 
                            className="mb-2 w-100", 
                            disabled=True,
                            style={'textAlign': 'left'}
                        ),
                        dbc.Button(
                            html.Div([
                                html.Span("➡️", style={'fontSize': '24px', 'marginRight': '8px'}),
                                html.Span("Forward")
                            ], style={'display': 'flex', 'alignItems': 'center', 'justifyContent': 'flex-start'}),
                            id='forward-button', 
                            color="secondary", 
                            className="mb-2 w-100", 
                            disabled=False,
                            style={'textAlign': 'left'}
                        ),
                        dbc.Button(
                            html.Div([
                                html.Span("⏭️", style={'fontSize': '24px', 'marginRight': '8px'}),
                                html.Span("End")
                            ], style={'display': 'flex', 'alignItems': 'center', 'justifyContent': 'flex-start'}),
                            id='goto-last-button', 
                            color="secondary", 
                            className="mb-3 w-100", 
                            disabled=False,
                            style={'textAlign': 'left'}
                        ),
                    ], style={'marginTop': '60px', 'marginBottom': '40px'}),
                    
                    # Info panel with HTML formatting
                    html.Div([
                        html.Div(id='info-n', children="", 
                                   style={'display': 'none'}),  # Hidden - now in table
                        html.Div(id='info-m', children="",
                                   style={'display': 'none'}),  # Hidden - N value removed
                        html.Div(id='info-details', children=""),
                    ], style={'padding': '10px'}),
                ], width=2),
            ]),
            
        ], width=9, id='main-column', style={'backgroundColor': DEFAULT_STATE['col_background']}),
    ]),
], fluid=True, style={'backgroundColor': DEFAULT_STATE['col_background']})



# =========================================================
# Callbacks
# =========================================================

# Callback to update m_values when n changes
@callback(
    Output('m-values-input', 'value'),
    Output('marker-size-input', 'value'),
    Input('n-value-dropdown', 'value'),
    prevent_initial_call=True
)
def update_m_values_on_n_change(n):
    marker_size_map = {3: 80, 4: 60, 5: 40, 6: 30, 7: 20, 8: 10, 9: 6, 10: 5, 11: 5, 12: 3}
    return f"1:{2**n}", marker_size_map.get(n, 20)
    return f"1:{2**n}"


# Callback to compute cube data
@callback(
    Output('cube-data-store', 'data'),
    Input('n-value-dropdown', 'value'),
    Input('order-type-dropdown', 'value'),
)
def compute_and_store_cube_data(n, order_type):
    if n is None or order_type is None:
        return None
    result = compute_cube_data(n, order_type)
    # Convert numpy arrays to lists for JSON serialization
    serializable_result = {}
    for key, val in result.items():
        if isinstance(val, np.ndarray):
            serializable_result[key] = val.tolist()
        elif isinstance(val, list):
            serializable_result[key] = [v.tolist() if isinstance(v, np.ndarray) else v for v in val]
        else:
            serializable_result[key] = val
    return serializable_result


# Callback to parse m values
@callback(
    Output('m-list-store', 'data'),
    Input('m-values-input', 'value'),
    State('n-value-dropdown', 'value'),
)
def parse_and_store_m_list(m_str, n):
    if n is None or m_str is None:
        return []
    m_list = parse_m_values(m_str, n)
    return m_list


# Navigation callback
@callback(
    Output('nav-index-store', 'data'),
    Input('back-button', 'n_clicks'),
    Input('forward-button', 'n_clicks'),
    Input('goto-first-button', 'n_clicks'),
    Input('goto-last-button', 'n_clicks'),
    State('nav-index-store', 'data'),
    State('m-list-store', 'data'),
    prevent_initial_call=True
)
def navigate(back_clicks, forward_clicks, first_clicks, last_clicks, current_idx, m_list):
    if not ctx.triggered or not m_list:
        return current_idx or 0
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if button_id == 'back-button':
        return max(0, (current_idx or 0) - 1)
    elif button_id == 'forward-button':
        return min(len(m_list) - 1, (current_idx or 0) + 1)
    elif button_id == 'goto-first-button':
        return 0
    elif button_id == 'goto-last-button':
        return len(m_list) - 1
    
    return current_idx or 0


# Main visualization callback
@callback(
    Output('cube-graph', 'figure'),
    Output('info-n', 'children'),
    Output('info-m', 'children'),
    Output('info-details', 'children'),
    Output('back-button', 'disabled'),
    Output('forward-button', 'disabled'),
    Output('goto-first-button', 'disabled'),
    Output('goto-last-button', 'disabled'),
    Input('cube-data-store', 'data'),
    Input('nav-index-store', 'data'),
    Input('m-list-store', 'data'),
    Input('col-background', 'value'),
    Input('col-text', 'value'),
    Input('seq-show-past-color', 'value'),
    Input('seq-indicate-ud', 'value'),
    Input('seq-indicate-ud-color', 'value'),
    Input('seq-tail-color', 'value'),
    Input('fui-show-new-color', 'value'),
    Input('fui-indicate-ud-new', 'value'),
    Input('fui-indicate-ud-new-color', 'value'),
    Input('fui-show-union', 'value'),
    Input('fui-show-union-color', 'value'),
    Input('fui-indicate-ud', 'value'),
    Input('fui-indicate-ud-color', 'value'),
    Input('marker-size-input', 'value'),
    Input('seq-use-half-marker', 'value'),
    Input('seq-show-past', 'value'),
    Input('seq-tail-length', 'value'),
    Input('fui-show-new', 'value'),
    Input('fui-connect-new', 'value'),
    State('n-value-dropdown', 'value'),
)
def update_visualization(result_data, nav_idx, m_list, bg_color, text_color, past_color, seq_indicate_ud, seq_indicate_ud_color, tail_color, new_color, indicate_ud_new, indicate_ud_new_color, show_fui_union, fui_union_color, indicate_fui_ud, fui_ud_color, marker_size, use_half_marker, show_past, tail_length, show_new, connect_new, n):
    if result_data is None or not m_list or n is None:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            uirevision='constant',
            paper_bgcolor=bg_color or DEFAULT_STATE['col_background'],
            plot_bgcolor=bg_color or DEFAULT_STATE['col_background'],
            autosize=True,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )
        info_n_empty = html.Span()  # Hidden in UI
        info_m_empty = html.Span()  # Hidden in UI
        return empty_fig, info_n_empty, info_m_empty, "Loading...", True, True, True, True
    
    # Convert back from serialized data
    result = {}
    for key, val in result_data.items():
        if isinstance(val, list) and len(val) > 0:
            if isinstance(val[0], list):
                result[key] = [np.array(v) if isinstance(v, list) else v for v in val]
            else:
                try:
                    result[key] = np.array(val)
                except:
                    result[key] = val
        else:
            result[key] = val
    
    nav_idx = max(0, min(nav_idx or 0, len(m_list) - 1))
    m_value = m_list[nav_idx]
    
    # Use text_color from input, with default fallback
    text_color = text_color or DEFAULT_STATE['col_text']
    
    vis_options = {
        'background': bg_color or DEFAULT_STATE['col_background'],
        'text_color': text_color,
        'show_past': show_past or False,
        'tail_length': tail_length or 0,
        'indicate_ud': seq_indicate_ud or False,
        'indicate_ud_color': seq_indicate_ud_color or DEFAULT_STATE['seq_indicate_ud_color'],
        'tail_color': tail_color or DEFAULT_STATE['seq_tail_color'],
        'show_new': show_new or False,
        'connect_new': connect_new or False,
        'past_color': past_color or DEFAULT_STATE['seq_show_past_color'],
        'new_color': new_color or DEFAULT_STATE['fui_show_new_color'],
        'marker_size': marker_size or 20,
        'use_half_marker': use_half_marker if use_half_marker is not None else True,
        'indicate_ud_new': indicate_ud_new or False,
        'indicate_ud_new_color': indicate_ud_new_color or DEFAULT_STATE['fui_indicate_ud_new_color'],
        'show_fui_union': show_fui_union or False,
        'fui_union_color': fui_union_color or DEFAULT_STATE['fui_show_union_color'],
        'indicate_fui_ud': indicate_fui_ud or False,
        'fui_ud_color': fui_ud_color or DEFAULT_STATE['fui_indicate_ud_color'],
    }
    
    fig = create_visualization(result, m_value, vis_options)
    
    current_set = result['Sets'][m_value-1]
    k = len(current_set)
    
    # Format set as {1, 2, 3} or ∅
    if k > 0:
        set_str = '{' + ', '.join(map(str, current_set)) + '}'
    else:
        set_str = '∅'
    
    # Calculate Group information (parity-correct)
    info = ud_group_info(m_value, n)
    G = info['G']
    block = info['block']
    group_direction = info['direction']
    I = info['pos']
    
    # Create n/m/k values table
    nmk_table = html.Table([
        html.Thead(html.Tr([
            html.Th(html.I("n"), style={'textAlign': 'center', 'padding': '4px', 'borderBottom': '1px solid ' + text_color, 'color': text_color}),
            html.Th(html.I("m"), style={'textAlign': 'center', 'padding': '4px', 'borderBottom': '1px solid ' + text_color, 'color': text_color}),
            html.Th(html.I("k"), style={'textAlign': 'center', 'padding': '4px', 'borderBottom': '1px solid ' + text_color, 'color': text_color})
        ])),
        html.Tbody([
            html.Tr([
                html.Td(str(n), style={'textAlign': 'center', 'padding': '4px', 'color': text_color}),
                html.Td(str(m_value), style={'textAlign': 'center', 'padding': '4px', 'color': text_color}),
                html.Td(str(k), style={'textAlign': 'center', 'padding': '4px', 'color': text_color})
            ])
        ])
    ], style={'width': '100%', 'fontSize': '18px', 'marginBottom': '10px', 'color': text_color})
    
    # No longer need separate info_n and info_m - keep them as empty for callback signature
    info_n = html.Span()  # Empty
    info_m = html.Span()  # Empty
    
    # Create Up/Down Grouping table
    grouping_table = html.Table([
        html.Thead(
            html.Tr([
                html.Th(
                    "U/D Grouping",
                    colSpan=2,
                    style={
                        'textAlign': 'center',
                        'padding': '4px',
                        'borderBottom': '1px solid ' + text_color,
                        'color': text_color,
                        'fontWeight': 'normal'
                    }
                )
            ])
        ),
        html.Tbody([
            html.Tr([
                html.Td(
                    f"{block} {group_direction}",
                    style={
                        'textAlign': 'left',
                        'padding': '4px',
                        'color': text_color
                    }
                ),
                html.Td(
                    str(I),
                    style={
                        'textAlign': 'right',
                        'padding': '4px',
                        'color': text_color
                    }
                )
            ])
        ])
    ], style={
        'width': '100%',
        'fontSize': '18px',
        'marginTop': '15px',
        'color': text_color,
        'borderCollapse': 'collapse'
    })
    
    info_details = html.Div([
        nmk_table,
        html.Div(set_str, style={'fontSize': '18px', 'marginTop': '10px', 'marginBottom': '10px', 'color': text_color}),
        grouping_table
    ], style={'color': text_color})
    
    # Button disabled states
    back_disabled = (nav_idx == 0)
    forward_disabled = (nav_idx >= len(m_list) - 1)
    first_disabled = (nav_idx == 0)  # Same as back
    last_disabled = (nav_idx >= len(m_list) - 1)  # Same as forward
    
    return fig, info_n, info_m, info_details, back_disabled, forward_disabled, first_disabled, last_disabled



# Clientside callback to update CSS variables when colors change
app.clientside_callback(
    """
    function(textColor, bgColor, inputBgColor) {
        if (!textColor || !bgColor || !inputBgColor) {
            return window.dash_clientside.no_update;
        }
        
        // Update CSS variables in :root
        document.documentElement.style.setProperty('--text-color', textColor);
        document.documentElement.style.setProperty('--bg-color', bgColor);
        document.documentElement.style.setProperty('--input-bg-color', inputBgColor);
        
        return window.dash_clientside.no_update;
    }
    """,
    Output('ui-trigger-store', 'data', allow_duplicate=True),
    Input('col-text', 'value'),
    Input('col-background', 'value'),
    Input('col-input-background', 'value'),
    prevent_initial_call=True
)



# Clientside callback to update inline-styled elements when color pickers change
app.clientside_callback(
    """
    function(textColor, inputBgColor, bgColor) {
        if (!textColor || !inputBgColor || !bgColor) {
            return window.dash_clientside.no_update;
        }
        
        // Helper function to lighten hex color
        function lightenHex(hex, factor) {
            try {
                factor = Math.max(0, Math.min(factor, 1));
                hex = hex.replace('#', '');
                const r = parseInt(hex.substring(0, 2), 16);
                const g = parseInt(hex.substring(2, 4), 16);
                const b = parseInt(hex.substring(4, 6), 16);
                const nr = Math.floor(r + factor * (255 - r));
                const ng = Math.floor(g + factor * (255 - g));
                const nb = Math.floor(b + factor * (255 - b));
                return '#' + ('0' + nr.toString(16)).slice(-2) + 
                             ('0' + ng.toString(16)).slice(-2) + 
                             ('0' + nb.toString(16)).slice(-2);
            } catch (e) {
                return hex;
            }
        }
        
        // Update sidebar background (lightened version of main background)
        const sidebar = document.getElementById('sidebar-column');
        if (sidebar) {
            sidebar.style.backgroundColor = lightenHex(bgColor, 0.10);
        }
        
        // Update main column background
        const mainCol = document.getElementById('main-column');
        if (mainCol) {
            mainCol.style.backgroundColor = bgColor;
        }
        
        // Update container background
        const container = document.querySelector('.container-fluid');
        if (container) {
            container.style.backgroundColor = bgColor;
        }
        
        // Update tab content backgrounds to be transparent
        ['sequences-tab-content', 'colors-tab-content', 'images-tab-content'].forEach(function(id) {
            const el = document.getElementById(id);
            if (el) el.style.backgroundColor = 'transparent';
        });
        
        // Update all text labels
        document.querySelectorAll('label, h3, h2, h5, p').forEach(function(el) {
            el.style.color = textColor;
        });
        
        // Update info divs
        document.querySelectorAll('[id^="info-"]').forEach(function(el) {
            el.style.color = textColor;
        });
        
        // Update checkbox labels
        document.querySelectorAll('.form-check-label').forEach(function(el) {
            el.style.color = textColor;
        });
        
        // Update all text inputs and number inputs
        document.querySelectorAll('input[type="text"], input[type="number"]').forEach(function(el) {
            el.style.backgroundColor = inputBgColor;
            el.style.color = textColor;
        });
        
        return window.dash_clientside.no_update;
    }
    """,
    Output('color-update-trigger', 'data'),
    Input('col-text', 'value'),
    Input('col-input-background', 'value'),
    Input('col-background', 'value'),
    prevent_initial_call=True
)


# =========================================================
# Theme callback - Update all colors when theme changes
# =========================================================

@app.callback(
    [
        Output('col-background', 'value'),
        Output('col-text', 'value'),
        Output('col-input-background', 'value'),
        Output('seq-show-past-color', 'value'),
        Output('seq-indicate-ud-color', 'value'),
        Output('seq-tail-color', 'value'),
        Output('fui-show-union-color', 'value'),
        Output('fui-indicate-ud-color', 'value'),
        Output('fui-show-new-color', 'value'),
        Output('fui-indicate-ud-new-color', 'value'),
        Output('shad-shade-color', 'value'),
        Output('shad-indicate-color', 'value'),
    ],
    Input('theme-dropdown', 'value'),
    prevent_initial_call=True
)
def update_theme_colors(theme):
    """Update all color pickers when theme changes"""
    
    if theme == 'dark':
        # Dark theme: dark background, light text, pastel colors
        return (
            '#3C4B68',      # Background - dark blue-gray
            '#f5fba2',      # Text - light yellow
            '#3c4b68',      # Input background - dark blue-gray
            '#f6ff7a',      # Past Sets - yellow-green
            '#bf70ff',      # Seq Up/Down
            '#FF8C00',      # Tail Lines
            '#000000',      # FUI Union - black
            '#61d7ff',      # FUI Up/Down - light blue
            '#5cff5c',      # New Sets - light green
            '#ff5757',      # New Sets Up/Down - light red
            '#88FF88',      # Shade - pastel green
            '#FF8888',      # Shade Indicate - pastel red
        )
    else:  # light
        # Light theme (user-specified palette)
        return (
            '#F2F4F7',      # Background
            '#000000',      # Text
            '#FFFFFF',      # Input background
            '#ffc800',      # Past Sets
            '#9900ff',      # Seq Up/Down
            '#FF8C00',      # Tail Lines
            '#5f82ec',      # FUI Union
            '#00fffb',      # FUI Up/Down Indicator
            '#00ff2a',      # New Sets
            '#ff0000',      # New Sets Up/Down Indicator
            '#00ff2a',      # Shade/Shadow
            '#ff0000',      # Shade/Shadow Indicator
        )

# =========================================================
# =========================================================
# Enable/Disable Indicate Up/Down checkboxes
# =========================================================

@app.callback(
    Output('fui-indicate-ud', 'disabled'),
    Input('fui-show-union', 'value')
)
def toggle_fui_indicate_ud(show_union):
    """Disable FUI Indicate Up/Down when Show FUI Union is unchecked"""
    return not show_union

@app.callback(
    Output('fui-indicate-ud-new', 'disabled'),
    Input('fui-show-new', 'value')
)
def toggle_fui_indicate_ud_new(show_new):
    """Disable New Sets Indicate Up/Down when Show New Sets is unchecked"""
    return not show_new

@app.callback(
    Output('seq-indicate-ud', 'disabled'),
    Input('seq-show-past', 'value')
)
def toggle_seq_indicate_ud(show_past):
    """Disable Seq Indicate Up/Down when Show Past Sets is unchecked"""
    return not show_past


@app.callback(
    Output('seq-use-half-marker', 'disabled'),
    Input('seq-show-past', 'value')
)
def toggle_seq_use_half_marker(show_past):
    """Disable Use 1/2 Marker Size when Show Past Sets is unchecked"""
    return not show_past


# =========================================================
# Keyboard navigation callback
app.clientside_callback(
    """
    function(allow_arrows) {
        if (!allow_arrows) {
            // Disable keyboard navigation
            document.onkeydown = null;
            return window.dash_clientside.no_update;
        }
        
        // Enable keyboard navigation
        document.onkeydown = function(e) {
            // Only handle arrow keys, and only if not typing in an input field
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') {
                return; // Don't intercept if user is typing
            }
            
            if (e.key === 'ArrowLeft') {
                // Left arrow = Back
                e.preventDefault();
                const btn = document.getElementById('back-button');
                if (btn && !btn.disabled) btn.click();
            } else if (e.key === 'ArrowRight') {
                // Right arrow = Forward
                e.preventDefault();
                const btn = document.getElementById('forward-button');
                if (btn && !btn.disabled) btn.click();
            } else if (e.key === 'ArrowDown') {
                // Down arrow = Beginning (first)
                e.preventDefault();
                const btn = document.getElementById('goto-first-button');
                if (btn && !btn.disabled) btn.click();
            } else if (e.key === 'ArrowUp') {
                // Up arrow = End (last)
                e.preventDefault();
                const btn = document.getElementById('goto-last-button');
                if (btn && !btn.disabled) btn.click();
            }
        };
        return window.dash_clientside.no_update;
    }
    """,
    Output('nav-index-store', 'data', allow_duplicate=True),
    Input('allow-arrows-checkbox', 'value'),
    prevent_initial_call='initial_duplicate'
)


# =========================================================
# Run App
# =========================================================

if __name__ == '__main__':
    app.run(debug=True, port=8050)
