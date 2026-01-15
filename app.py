# app.py
# Author: J. W. Montgomery

from dash import Dash, dcc, html, Input, Output, State, callback, ctx, no_update
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import numpy as np

from core.input_sequence import parse_m_values
from core.utilities import ud_group_info
from core.cube_sequence_info import load_sequences, cube_sequence_info
from state.sequence_state import SequenceState
from state.defaults import DEFAULT_STATE
from viz.plotting import create_cube_figure
from image_export.export import export_figure_to_bytes, generate_filename, create_zip_archive, estimate_export_size


# -----------------------------------------------------------------------------
# Helper functions for Base/Copy lex/colex rank calculations
# -----------------------------------------------------------------------------

def compute_lex_rank(subset, universe_size):
    """
    Compute the lex rank (1-indexed) of a subset within a power set.

    Lex order: A < B if min(symmetric_difference(A, B)) is in A.

    This means: the set containing the smallest "disputed" element wins.
    - {1,2,3} is rank 1 (full set contains all small elements)
    - ∅ is rank 2^n (empty set loses every comparison)

    For {1,2,3}: {1,2,3}, {1,2}, {1,3}, {1}, {2,3}, {2}, {3}, ∅

    Args:
        subset: A set or list of elements (1-indexed, elements in range 1..universe_size)
        universe_size: The size of the universe (n for power set of {1,...,n})

    Returns:
        1-indexed lex rank of the subset
    """
    if not subset:
        return 2 ** universe_size  # Empty set is last

    subset_set = set(subset)
    n = universe_size

    rank = 1  # Start at rank 1

    for i in range(1, n + 1):
        if i not in subset_set:
            # Element i is NOT in our subset
            # All sets that HAVE i (and agree on 1..i-1) come before us
            # How many such sets? 2^(n-i) for each way to fill remaining positions
            rank += 2 ** (n - i)

    return rank


def compute_colex_rank(subset, universe_size):
    if not subset:
        return 1  # Empty set is first

    subset_set = set(subset)
    n = universe_size

    rank = 1  # Start at rank 1

    for i in range(1, n + 1):
        if i in subset_set:
            rank += 2 ** (i - 1)

    return rank


def compute_base_copy_ranks(current_set, n):
    """
    Compute Base and Copy lex/colex ranks.

    For even n:
        Base = elements of current_set in {1,...,n/2}
        Copy = elements of current_set in {n/2+1,...,n}, shifted to {1,...,n/2}

    For odd n:
        Middle element (n+1)/2 is ignored for rank calculation.
        Base = elements in {1,...,(n-1)/2}
        Copy = elements in {(n+3)/2,...,n}, shifted to {1,...,(n-1)/2}
        'has_middle' indicates if the middle element is present (for "repeat" display)

    Args:
        current_set: The current set (1-indexed elements)
        n: The dimension

    Returns:
        Dictionary with base_lex, base_colex, copy_lex, copy_colex, and has_middle (for odd n)
    """
    current_set_set = set(current_set)

    if n % 2 == 0:
        # Even n
        half_n = n // 2

        # Base: elements in {1,...,n/2}
        base = [x for x in current_set if x <= half_n]

        # Copy: elements in {n/2+1,...,n}, shifted down to {1,...,n/2}
        copy = [x - half_n for x in current_set if x > half_n]

        # Compute ranks in the power set of {1,...,n/2}
        base_lex = compute_lex_rank(base, half_n)
        base_colex = compute_colex_rank(base, half_n)
        copy_lex = compute_lex_rank(copy, half_n)
        copy_colex = compute_colex_rank(copy, half_n)

        return {
            'base_lex': base_lex,
            'base_colex': base_colex,
            'copy_lex': copy_lex,
            'copy_colex': copy_colex,
            'has_middle': False  # No middle element for even n
        }
    else:
        # Odd n
        middle = (n + 1) // 2  # Middle element to ignore
        half_n = (n - 1) // 2  # Size of base/copy universe

        # Base: elements in {1,...,(n-1)/2}
        base = [x for x in current_set if x < middle]

        # Copy: elements in {middle+1,...,n}, shifted down to {1,...,(n-1)/2}
        copy = [x - middle for x in current_set if x > middle]

        # Check if middle element is present
        has_middle = middle in current_set_set

        # Compute ranks in the power set of {1,...,(n-1)/2}
        base_lex = compute_lex_rank(base, half_n)
        base_colex = compute_colex_rank(base, half_n)
        copy_lex = compute_lex_rank(copy, half_n)
        copy_colex = compute_colex_rank(copy, half_n)

        return {
            'base_lex': base_lex,
            'base_colex': base_colex,
            'copy_lex': copy_lex,
            'copy_colex': copy_colex,
            'has_middle': has_middle
        }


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
            /* Global body and container backgrounds */
            body {
                background-color: var(--bg-color) !important;
                color: var(--text-color) !important;
            }
            .container-fluid {
                background-color: var(--bg-color) !important;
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
            /* Text and number inputs */
            input[type="text"],
            input[type="number"] {
                background-color: var(--input-bg-color) !important;
                color: var(--text-color) !important;
                border-color: var(--text-color) !important;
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
            /* Modebar styling - use global colors, centered at top */
            .modebar {
                left: 50% !important;
                transform: translateX(-50%) !important;
                right: auto !important;
            }
            .modebar-container {
                z-index: 1000 !important;
            }
            .modebar-group {
                background-color: var(--bg-color) !important;
            }
            .modebar-btn path {
                fill: var(--text-color) !important;
            }
            .modebar-btn:hover path {
                opacity: 0.7;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
            <script>
                // Unified navigation function - works for both animated and non-animated modes
                window.unifiedNavigate = function(action) {
                    // action: 'prev', 'next', 'first', 'last'

                    // Get the graph element
                    const graphWrapper = document.querySelector('#cube-graph');
                    if (!graphWrapper) return false;

                    // Find the actual Plotly div (has class 'js-plotly-plot')
                    const graphDiv = graphWrapper.querySelector('.js-plotly-plot') || graphWrapper;

                    // Check if we're in animation mode (slider exists)
                    const isAnimationMode = graphDiv._fullLayout &&
                                           graphDiv._fullLayout.sliders &&
                                           graphDiv._fullLayout.sliders[0];

                    if (isAnimationMode) {
                        // Animation mode: use Plotly directly (fast, client-side)
                        const slider = graphDiv._fullLayout.sliders[0];
                        const currentActive = slider.active || 0;
                        const maxSteps = slider.steps.length - 1;

                        let newActive = currentActive;
                        switch(action) {
                            case 'prev':
                                newActive = Math.max(0, currentActive - 1);
                                break;
                            case 'next':
                                newActive = Math.min(maxSteps, currentActive + 1);
                                break;
                            case 'first':
                                newActive = 0;
                                break;
                            case 'last':
                                newActive = maxSteps;
                                break;
                        }

                        if (newActive !== currentActive) {
                            const frameName = slider.steps[newActive].args[0];
                            Plotly.animate(graphDiv, frameName, {
                                mode: 'immediate',
                                transition: {duration: 0},
                                frame: {duration: 0, redraw: true}
                            });
                            Plotly.relayout(graphDiv, {'sliders[0].active': newActive});
                        }
                        return true;  // Handled in animation mode
                    }

                    // Non-animation mode: click the nav buttons (server-side)
                    return false;  // Signal to use button click fallback
                };

                // Setup nav button handlers for animation mode using event delegation
                // This works even for dynamically rendered buttons
                const buttonActions = {
                    'goto-first-button-right': 'first',
                    'back-button-right': 'prev',
                    'forward-button-right': 'next',
                    'goto-last-button-right': 'last'
                };

                document.addEventListener('click', function(e) {
                    // Check if click target or its parent is one of our nav buttons
                    let target = e.target;
                    while (target && target !== document) {
                        if (target.id && buttonActions[target.id]) {
                            console.log('Nav button clicked:', target.id);
                            // Call unified navigation (handles animation mode)
                            const handled = window.unifiedNavigate && window.unifiedNavigate(buttonActions[target.id]);
                            console.log('unifiedNavigate returned:', handled);
                            // Let the click continue to Dash - the callback will check mode
                            return;
                        }
                        target = target.parentElement;
                    }
                });
            </script>
        </footer>
    </body>
</html>
'''

server = app.server

# -------------------- Options --------------------
ORDER_TYPE_OPTIONS = [
    {"label": "2-cube rectangles", "value": "square rectangles"},
    {"label": "2-cube copies", "value": "square copies"},
    {"label": "3-cube copies", "value": "cube copies"},
    {"label": "4-cube copies", "value": "4-cube copies"},
    {"label": "Hasse k-based lex", "value": "lexicographic"},
    {"label": "Hasse k-based colex", "value": "colex"},
]

THEME_OPTIONS = [
    {"label": "Dark", "value": "dark"},
    {"label": "Light", "value": "light"},
]

SHAD_INDICATOR_OPTIONS = [
    {"label": "Square", "value": "Square"},
    {"label": "Diamond", "value": "Diamond"},
    {"label": "Circle", "value": "Circle"},
]


def _lighten_hex(hex_color: str, factor: float = 0.10) -> str:
    """Lighten a #RRGGBB hex color toward white by factor in [0,1]."""
    if not isinstance(hex_color, str) or not hex_color.startswith("#") or len(hex_color) != 7:
        return hex_color
    try:
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        r = int(r + factor * (255 - r))
        g = int(g + factor * (255 - g))
        b = int(b + factor * (255 - b))
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return hex_color


# =========================================================
# Layout
# =========================================================

app.layout = dbc.Container(
    [
        # Storage for computed data and state
        dcc.Store(id="cube-data-store", data=None),
        dcc.Store(id="precomputed-frames-store", data=None),  # For pre-computed all m frames
        dcc.Store(id="sequence-state", data=None),
        dcc.Store(id="plot-options-store", data=None),
        dcc.Store(id="nav-index-store", data=0),
        dcc.Store(
            id="m-list-store",
            data=parse_m_values(DEFAULT_STATE["seq_m_values"], DEFAULT_STATE["seq_n_value"]),
        ),
        dcc.Store(id="ui-trigger-store", data=0),
        dcc.Store(id="color-update-trigger", data=0),

        # localStorage stores for per-user settings persistence
        dcc.Store(id="sequence-settings-local", storage_type='local', data=None),
        dcc.Store(id="color-settings-local", storage_type='local', data=None),
        dcc.Store(id="settings-loaded-flag", data=False),  # Tracks if initial load from localStorage is done

        # Dynamic CSS (GLOBAL colors)
        dcc.Markdown(id="dynamic-css", dangerously_allow_html=True),

        # Hidden hook for keyboard binding (used by clientside callback)
        html.Div(id="keyboard-hook", style={"display": "none"}),

        dbc.Row(
            [
                # ================= LEFT: CONTROLS =================
                dbc.Col(
                    [
                        html.Div(
                            [
                                html.H3(
                                    "Controls",
                                    style={"color": DEFAULT_STATE["col_text"], "margin": 0},
                                ),
                                dbc.Button(
                                    "Reset All",
                                    id="reset-all-btn",
                                    color="secondary",
                                    size="sm",
                                    style={"marginLeft": "auto"},
                                ),
                            ],
                            style={
                                "display": "flex",
                                "alignItems": "center",
                                "justifyContent": "space-between",
                                "gap": "10px",
                                "padding": "8px 10px 6px 10px",
                            },
                        ),
                        dbc.Tabs(
                            [
                                # -------- Sequences tab --------
                                dbc.Tab(
                                    label="Sequences",
                                    children=[
                                        html.Div(
                                            [
                                                html.Label(
                                                    "Navigation",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                dbc.Button(
                                                    "Calculate All m Frames",
                                                    id="precompute-frames-button",
                                                    color="primary",
                                                    className="w-100",
                                                    size="sm",
                                                ),
                                                html.Div(
                                                    id="precompute-status",
                                                    children="Pre-compute for faster navigation",
                                                    style={"color": DEFAULT_STATE["col_text"], "marginTop": "8px", "fontSize": "12px", "textAlign": "center"}
                                                ),
                                                dbc.Checkbox(
                                                    id="allow-arrows-checkbox",
                                                    label="Enable WASD/arrow keys navigation",
                                                    value=bool(
                                                        DEFAULT_STATE.get("seq_allow_arrow_keys", True)
                                                    ),
                                                    className="mt-2",
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Hr(),
                                                html.Label(
                                                    "Sequence Choice",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                html.Label(
                                                    "n Value",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dcc.Dropdown(
                                                    id="n-value-dropdown",
                                                    options=[
                                                        {"label": str(i), "value": i}
                                                        for i in range(3, 13)
                                                    ],
                                                    value=DEFAULT_STATE["seq_n_value"],
                                                    clearable=False,
                                                ),
                                                html.Label(
                                                    "m Values",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dcc.Input(
                                                    id="m-values-input",
                                                    type="text",
                                                    value=DEFAULT_STATE["seq_m_values"],
                                                    style={"width": "100%"},
                                                ),
                                                html.Hr(),
                                                html.Label(
                                                    "Diagram",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                html.Label(
                                                    "Diagram Type",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dcc.Dropdown(
                                                    id="order-type-dropdown",
                                                    options=ORDER_TYPE_OPTIONS,
                                                    value=DEFAULT_STATE["seq_order_type"],
                                                    clearable=False,
                                                ),
                                                dbc.Checkbox(
                                                    id="show-cube-copies",
                                                    label="Show Cube Copies",
                                                    value=bool(DEFAULT_STATE.get("show_cube_copies", False)),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                    style={"marginTop": "8px"},
                                                ),
                                                html.Label(
                                                    "Marker Size",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dcc.Input(
                                                    id="marker-size-input",
                                                    type="number",
                                                    value=DEFAULT_STATE.get("seq_marker_size", 14),
                                                    min=1,
                                                    step=1,
                                                    style={"width": "100%"},
                                                ),
                                                html.Hr(),
                                                html.Label(
                                                    "Sequence Sets",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                dbc.Checkbox(
                                                    id="seq-show-past",
                                                    label="Show Past Sets",
                                                    value=bool(DEFAULT_STATE.get("seq_show_past", True)),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Checkbox(
                                                    id="seq-indicate-ud",
                                                    label="Indicate Up/Down",
                                                    value=bool(DEFAULT_STATE.get("seq_indicate_ud", True)),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Checkbox(
                                                    id="seq-use-half-marker",
                                                    label="Use 1/2 Marker Size",
                                                    value=bool(
                                                        DEFAULT_STATE.get("seq_use_half_marker", False)
                                                    ),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Label(
                                                    "Tail Length",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dcc.Input(
                                                    id="seq-tail-length",
                                                    type="number",
                                                    value=int(
                                                        DEFAULT_STATE.get("seq_tail_length", 0)
                                                    ),
                                                    min=0,
                                                    step=1,
                                                    style={"width": "100%"},
                                                ),
                                                html.Hr(),
                                                html.Label(
                                                    "Filter and Ideal",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                dbc.Checkbox(
                                                    id="fui-show-union",
                                                    label="Show FUI Union",
                                                    value=bool(DEFAULT_STATE.get("fui_show_union", True)),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Checkbox(
                                                    id="fui-indicate-ud",
                                                    label="Indicate Up/Down",
                                                    value=bool(DEFAULT_STATE.get("fui_indicate_ud", True)),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Checkbox(
                                                    id="fui-show-new",
                                                    label="Show New Sets",
                                                    value=bool(DEFAULT_STATE.get("fui_show_new", True)),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Checkbox(
                                                    id="fui-indicate-ud-new",
                                                    label="Indicate Up/Down",
                                                    value=bool(
                                                        DEFAULT_STATE.get("fui_indicate_ud_new", True)
                                                    ),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Checkbox(
                                                    id="fui-connect-new",
                                                    label="Connect New Sets",
                                                    value=bool(DEFAULT_STATE.get("fui_connect_new", True)),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Hr(),
                                                html.Label(
                                                    "Shade and Shadow (NO CODE YET)",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                dbc.Checkbox(
                                                    id="shad-identify-k",
                                                    label="Identify k-sets",
                                                    value=bool(DEFAULT_STATE.get("shad_identify_k", False)),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Label(
                                                    "k Value",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dcc.Input(
                                                    id="shad-k-value",
                                                    type="number",
                                                    value=int(DEFAULT_STATE.get("shad_k_value", 0)),
                                                    min=0,
                                                    step=1,
                                                    style={"width": "100%"},
                                                ),
                                                html.Label(
                                                    "Indicator",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dcc.Dropdown(
                                                    id="shad-indicator",
                                                    options=SHAD_INDICATOR_OPTIONS,
                                                    value=DEFAULT_STATE.get("shad_indicator", "Square"),
                                                    clearable=False,
                                                ),
                                                dbc.Checkbox(
                                                    id="shad-shade-shadow",
                                                    label="Shade/Shadow",
                                                    value=bool(
                                                        DEFAULT_STATE.get("shad_shade_shadow", False)
                                                    ),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Checkbox(
                                                    id="shad-indicate",
                                                    label="Indicate Shade/Shadow",
                                                    value=bool(DEFAULT_STATE.get("shad_indicate", False)),
                                                    label_style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                            ],
                                            style={"padding": "10px"},
                                        )
                                    ],
                                ),
                                # -------- Colors tab --------
                                dbc.Tab(
                                    label="Colors",
                                    children=[
                                        html.Div(
                                            [
                                                html.Label(
                                                    "Global",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                html.Label(
                                                    "Theme",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dcc.Dropdown(
                                                    id="theme-dropdown",
                                                    options=THEME_OPTIONS,
                                                    value="dark",
                                                    clearable=False,
                                                ),
                                                html.Label(
                                                    "Background",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="col-background",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "col_background", "#3C4B68"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Label(
                                                    "Text",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="col-text",
                                                    type="color",
                                                    value=DEFAULT_STATE.get("col_text", "#f5fba2"),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Label(
                                                    "Input Backgrounds",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="col-input-background",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "col_input_background", "#3C4B68"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Hr(),
                                                html.Label(
                                                    "Sequence Sets",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                html.Label(
                                                    "Initial",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Input(
                                                    id="seq-initial-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get("seq_initial_color", "#BEBEBE"),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Label(
                                                    "Past Sets",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="seq-show-past-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "seq_show_past_color", "#f6ff7a"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Label(
                                                    "Up/Down Indicator",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="seq-indicate-ud-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "seq_indicate_ud_color", "#bf70ff"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Label(
                                                    "Tail Lines",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="seq-tail-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get("seq_tail_color", "#FF8C00"),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Hr(),
                                                html.Label(
                                                    "Filter and Ideal",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                html.Label(
                                                    "FUI Union",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Input(
                                                    id="fui-show-union-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "fui_show_union_color", "#000000"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Label(
                                                    "Up/Down Indicator",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="fui-indicate-ud-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "fui_indicate_ud_color", "#61d7ff"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Label(
                                                    "New Sets",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="fui-show-new-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "fui_show_new_color", "#5cff5c"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Label(
                                                    "New Sets Up/Down Indicator",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="fui-indicate-ud-new-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "fui_indicate_ud_new_color", "#ff5757"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Hr(),
                                                html.Label(
                                                    "Shade and Shadow",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                html.Label(
                                                    "Shade/Shadow",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                dbc.Input(
                                                    id="shad-shade-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "shad_shade_color", "#88FF88"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                                html.Label(
                                                    "Shade/Shadow Indicator",
                                                    style={
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                    },
                                                ),
                                                dbc.Input(
                                                    id="shad-indicate-color",
                                                    type="color",
                                                    value=DEFAULT_STATE.get(
                                                        "shad_indicate_color", "#FF8888"
                                                    ),
                                                    style={
                                                        "width": "100%",
                                                        "height": "40px",
                                                        "padding": "0",
                                                    },
                                                ),
                                            ],
                                            style={"padding": "10px"},
                                        )
                                    ],
                                ),
                                # -------- Images tab --------
                                dbc.Tab(
                                    label="Saves",
                                    children=[
                                        html.Div(
                                            [
                                                # Sequence Settings section
                                                html.Label(
                                                    "Sequence Settings",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                html.Div(
                                                    [
                                                        dbc.Button("Default", id="settings-default-btn", color="secondary", size="sm", style={"marginRight": "5px"}),
                                                        dbc.Button("Save", id="settings-save-btn", color="primary", size="sm", style={"marginRight": "5px"}),
                                                        dbc.Button("Load", id="settings-load-btn", color="success", size="sm"),
                                                    ],
                                                    style={"marginBottom": "10px"}
                                                ),
                                                html.Hr(),
                                                # Hidden divs to trigger updates and store temp values
                                                html.Div(id="settings-trigger", style={"display": "none"}),
                                                dcc.Store(id="settings-restore-store", data=None),

                                                # Color Settings section
                                                html.Label(
                                                    "Color Settings",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                html.Div(
                                                    [
                                                        dbc.Button("Default", id="color-settings-default-btn", color="secondary", size="sm", style={"marginRight": "5px"}),
                                                        dbc.Button("Save", id="color-settings-save-btn", color="primary", size="sm", style={"marginRight": "5px"}),
                                                        dbc.Button("Load", id="color-settings-load-btn", color="success", size="sm"),
                                                    ],
                                                    style={"marginBottom": "10px"}
                                                ),
                                                html.Hr(),
                                                # Hidden trigger
                                                html.Div(id="color-settings-trigger", style={"display": "none"}),

                                                # Image Export section
                                                html.Label(
                                                    "Image Export",
                                                    className="fw-bold",
                                                    style={"color": DEFAULT_STATE["col_text"]},
                                                ),
                                                html.Br(),
                                                html.Br(),
                                                html.Div(
                                                    [
                                                        dbc.Button("Save Current Image", id="export-single-btn", color="info", size="sm", style={"marginBottom": "5px", "width": "100%"}),
                                                        dbc.Button("Save All m Values", id="export-batch-btn", color="info", size="sm", style={"marginTop": "16px", "width": "100%"}),
                                                    ],
                                                ),
                                                # Size estimate display
                                                html.Div(
                                                    id="export-size-estimate",
                                                    style={
                                                        "fontSize": "12px",
                                                        "color": DEFAULT_STATE["col_text"],
                                                        "marginTop": "8px",
                                                        "textAlign": "center",
                                                        "fontStyle": "italic"
                                                    }
                                                ),
                                                # Download components
                                                dcc.Download(id="download-single-image"),
                                                dcc.Download(id="download-batch-images"),
                                            ],
                                            style={"padding": "10px"},
                                        )
                                    ],
                                ),
                            ]
                        ),
                    ],
                    id="sidebar-column",
                    width=3,
                    style={
                        "height": "100vh",
                        "overflowY": "auto",
                        "backgroundColor": DEFAULT_STATE["col_background"],
                    },
                ),

                # ================= CENTER: PLOT =================
                dbc.Col(
                    [
                        dcc.Graph(
                            id="cube-graph",
                            config={
                                "displayModeBar": True,  # Always show modebar
                                "displaylogo": False,
                                "responsive": True,
                                "modeBarButtonsToRemove": [
                                    "toImage",        # Download plot as PNG
                                    "select2d",       # Box Select
                                    "lasso2d",        # Lasso Select
                                    "zoomIn2d",       # Zoom In
                                    "zoomOut2d",      # Zoom Out
                                ],
                                "scrollZoom": True,   # Enable scroll to zoom
                            },
                            style={"height": "100vh", "width": "100%"},
                            responsive=True,
                        )
                    ],
                    id="main-column",
                    width=7,
                    style={
                        "height": "100vh",
                        "backgroundColor": DEFAULT_STATE["col_background"],
                    },
                ),

                # ================= RIGHT: INFO + NAV =================
                dbc.Col(
                    [
                        html.Div(
                            dbc.ButtonGroup(
                                [
                                    dbc.Button(
                                        "⏮️",
                                        id="goto-first-button-right",
                                        color="secondary",
                                        size="lg",
                                    ),
                                    dbc.Button(
                                        "⬅️",
                                        id="back-button-right",
                                        color="secondary",
                                        size="lg",
                                    ),
                                    dbc.Button(
                                        "➡️",
                                        id="forward-button-right",
                                        color="secondary",
                                        size="lg",
                                    ),
                                    dbc.Button(
                                        "⏭️",
                                        id="goto-last-button-right",
                                        color="secondary",
                                        size="lg",
                                    ),
                                ],
                                size="lg",
                            ),
                            style={
                                "position": "sticky",
                                "top": 0,
                                "zIndex": 10,
                                "padding": "10px",
                                "display": "flex",
                                "justifyContent": "flex-end",
                                "backgroundColor": "transparent",
                            },
                        ),
                        html.Div(id="info-details", style={"padding": "10px"}),
                    ],
                    id="right-column",
                    width=2,
                    style={
                        "height": "100vh",
                        "overflowY": "auto",
                        "backgroundColor": DEFAULT_STATE["col_background"],
                    },
                ),
            ],
            style={"height": "100vh", "margin": "0"},
        ),
    ],
    fluid=True,
)


# =========================================================
# Global background + input background syncing
# =========================================================

@callback(
    Output("sidebar-column", "style"),
    Output("main-column", "style"),
    Output("right-column", "style"),
    Input("col-background", "value"),
)
def sync_panel_background(bg):
    bg = bg or DEFAULT_STATE["col_background"]
    sidebar_bg = _lighten_hex(bg, 0.10)  # Lighten sidebar by 10%
    return (
        {"height": "100vh", "overflowY": "auto", "backgroundColor": sidebar_bg},
        {"height": "100vh", "backgroundColor": bg},
        {"height": "100vh", "overflowY": "auto", "backgroundColor": bg},
    )


# =========================================================
# Color application callbacks
# =========================================================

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
# Keyboard navigation (restore arrow keys)
# =========================================================

app.clientside_callback(
    """
    function(allow_arrows) {
        if (!allow_arrows) {
            document.onkeydown = null;
            return null;
        }

        document.onkeydown = function(e) {
            if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) {
                return;
            }

            // Map keys to navigation actions
            let action = null;
            let buttonId = null;

            // Arrow keys
            if (e.key === 'ArrowLeft') {
                action = 'prev';
                buttonId = 'back-button-right';
            } else if (e.key === 'ArrowRight') {
                action = 'next';
                buttonId = 'forward-button-right';
            } else if (e.key === 'ArrowDown') {
                action = 'first';
                buttonId = 'goto-first-button-right';
            } else if (e.key === 'ArrowUp') {
                action = 'last';
                buttonId = 'goto-last-button-right';
            }
            // WASD keys
            else if (e.key.toLowerCase() === 'a') {
                action = 'prev';
                buttonId = 'back-button-right';
            } else if (e.key.toLowerCase() === 'd') {
                action = 'next';
                buttonId = 'forward-button-right';
            } else if (e.key.toLowerCase() === 's') {
                action = 'first';
                buttonId = 'goto-first-button-right';
            } else if (e.key.toLowerCase() === 'w') {
                action = 'last';
                buttonId = 'goto-last-button-right';
            }

            if (action) {
                e.preventDefault();
                // Try unified navigation (animation mode) first
                if (window.unifiedNavigate && window.unifiedNavigate(action)) {
                    // Handled in animation mode - done
                    return;
                }
                // Fall back to clicking nav button (non-animation mode)
                document.getElementById(buttonId)?.click();
            }
        };
        return null;
    }
    """,
    Output("keyboard-hook", "children"),
    Input("allow-arrows-checkbox", "value"),
)


# =========================================================
# Enable/Disable checkboxes
# =========================================================

@callback(Output("fui-indicate-ud", "disabled"), Input("fui-show-union", "value"))
def toggle_fui_indicate_ud(show_union):
    return not bool(show_union)


@callback(Output("fui-indicate-ud-new", "disabled"), Input("fui-show-new", "value"))
def toggle_fui_indicate_ud_new(show_new):
    return not bool(show_new)


@callback(Output("fui-connect-new", "disabled"), Input("fui-show-new", "value"))
def toggle_fui_connect_new(show_new):
    return not bool(show_new)


# =========================================================
# Compute cube data (recompute when n or order type changes)
# =========================================================

@callback(
    Output("cube-data-store", "data"),
    Input("n-value-dropdown", "value"),
    Input("order-type-dropdown", "value"),
)
def compute_cube_data_cb(n, order_type):
    sequences = load_sequences(n)
    result = cube_sequence_info(sequences, order_type)

    serializable = {}
    for k, v in result.items():
        if isinstance(v, np.ndarray):
            serializable[k] = v.tolist()
        elif isinstance(v, list):
            serializable[k] = [x.tolist() if isinstance(x, np.ndarray) else x for x in v]
        else:
            serializable[k] = v

    return serializable


# =========================================================
# Enable/disable Show Cube Copies checkbox based on Diagram Type
# =========================================================

@callback(
    Output("show-cube-copies", "disabled"),
    Input("order-type-dropdown", "value"),
)
def toggle_cube_copies_checkbox(order_type):
    """Disable the checkbox when Diagram Type is not 'square copies' or 'square rectangles'."""
    return order_type not in ["square copies", "square rectangles"]


# =========================================================
# Sequence state (single writer) — driven by RIGHT nav buttons
# =========================================================

@callback(
    Output("sequence-state", "data"),
    Input("n-value-dropdown", "value"),
    Input("m-values-input", "value"),
    Input("back-button-right", "n_clicks"),
    Input("forward-button-right", "n_clicks"),
    Input("goto-first-button-right", "n_clicks"),
    Input("goto-last-button-right", "n_clicks"),
    State("sequence-state", "data"),
    State("precomputed-frames-store", "data"),
)
def sequence_state_cb(n, m_str, back, forward, first, last, state_data, precomputed_frames):
    trigger = ctx.triggered_id

    if trigger in ("n-value-dropdown", "m-values-input") or state_data is None:
        m_list = parse_m_values(m_str, n)
        return SequenceState(n=n, m_list=m_list, index=0).to_dict()

    # In animation mode, nav button clicks are handled client-side
    # Skip server-side update to avoid double-updating
    if trigger in ("back-button-right", "forward-button-right", "goto-first-button-right", "goto-last-button-right"):
        if precomputed_frames and isinstance(precomputed_frames, dict) and 'frames' in precomputed_frames:
            raise PreventUpdate

    state = SequenceState.from_dict(state_data)

    if trigger == "back-button-right":
        state = state.step_backward()
    elif trigger == "forward-button-right":
        state = state.step_forward()
    elif trigger == "goto-first-button-right":
        state = state.goto_first()
    elif trigger == "goto-last-button-right":
        state = state.goto_last()

    return state.to_dict()


# =========================================================
# Plot options (wire to controls)
# =========================================================

@callback(
    Output("plot-options-store", "data"),
    Input("marker-size-input", "value"),
    Input("seq-use-half-marker", "value"),
    Input("seq-show-past", "value"),
    Input("seq-indicate-ud", "value"),
    Input("seq-tail-length", "value"),
    Input("seq-initial-color", "value"),
    Input("seq-tail-color", "value"),
    Input("fui-show-new", "value"),
    Input("fui-connect-new", "value"),
    Input("fui-indicate-ud-new", "value"),
    Input("fui-show-union", "value"),
    Input("fui-indicate-ud", "value"),
    Input("show-cube-copies", "value"),
    Input("col-background", "value"),
    Input("col-text", "value"),
    Input("col-input-background", "value"),
    Input("seq-show-past-color", "value"),
    Input("seq-indicate-ud-color", "value"),
    Input("fui-show-new-color", "value"),
    Input("fui-indicate-ud-new-color", "value"),
    Input("fui-show-union-color", "value"),
    Input("fui-indicate-ud-color", "value"),
)
def plot_options_cb(
    marker_size,
    use_half_marker,
    show_past,
    indicate_ud,
    tail_length,
    initial_color,
    tail_color,
    show_new,
    connect_new,
    indicate_ud_new,
    show_fui_union,
    indicate_fui_ud,
    show_cube_copies,
    background,
    text_color,
    input_bg,
    past_color,
    indicate_ud_color,
    new_color,
    indicate_ud_new_color,
    fui_union_color,
    fui_ud_color,
):
    background = background or DEFAULT_STATE["col_background"]
    text_color = text_color or DEFAULT_STATE["col_text"]
    input_bg = input_bg or DEFAULT_STATE["col_input_background"]
    initial_color = initial_color or DEFAULT_STATE.get("seq_initial_color", "#BEBEBE")
    past_color = past_color or DEFAULT_STATE["seq_show_past_color"]
    indicate_ud_color = indicate_ud_color or DEFAULT_STATE["seq_indicate_ud_color"]
    tail_color = tail_color or DEFAULT_STATE.get("seq_tail_color", "#FF8C00")
    new_color = new_color or DEFAULT_STATE["fui_show_new_color"]
    indicate_ud_new_color = indicate_ud_new_color or DEFAULT_STATE["fui_indicate_ud_new_color"]
    fui_union_color = fui_union_color or DEFAULT_STATE["fui_show_union_color"]
    fui_ud_color = fui_ud_color or DEFAULT_STATE["fui_indicate_ud_color"]

    try:
        marker_size = int(marker_size) if marker_size is not None else int(DEFAULT_STATE["seq_marker_size"])
    except Exception:
        marker_size = int(DEFAULT_STATE["seq_marker_size"])

    try:
        tail_length = int(tail_length) if tail_length is not None else int(DEFAULT_STATE.get("seq_tail_length", 0))
    except Exception:
        tail_length = int(DEFAULT_STATE.get("seq_tail_length", 0))

    return {
        "background": background,
        "text_color": text_color,
        "input_background": input_bg,
        "marker_size": marker_size,
        "use_half_marker": bool(use_half_marker),
        "show_past": bool(show_past),
        "indicate_ud": bool(indicate_ud),
        "tail_length": tail_length,
        "initial_color": initial_color,
        "tail_color": tail_color,
        "past_color": past_color,
        "indicate_ud_color": indicate_ud_color,
        "show_new": bool(show_new),
        "connect_new": bool(connect_new),
        "new_color": new_color,
        "indicate_ud_new": bool(indicate_ud_new),
        "indicate_ud_new_color": indicate_ud_new_color,
        "show_fui_union": bool(show_fui_union),
        "fui_union_color": fui_union_color,
        "indicate_fui_ud": bool(indicate_fui_ud),
        "fui_ud_color": fui_ud_color,
        "show_cube_copies": bool(show_cube_copies),
    }


# =========================================================
# Disable pre-compute button for n > 10
# =========================================================

@callback(
    Output("precompute-frames-button", "disabled", allow_duplicate=True),
    Input("sequence-state", "data"),
    prevent_initial_call=True,
)
def disable_precompute_for_large_n(state_data):
    """Disable pre-compute button when n > 10."""
    if not state_data:
        return False
    state = SequenceState.from_dict(state_data)
    return state.n > 10


# =========================================================
# Update status to show when cached frames are active
# =========================================================

@callback(
    Output("precompute-status", "children", allow_duplicate=True),
    Input("precomputed-frames-store", "data"),
    Input("sequence-state", "data"),
    prevent_initial_call=True,
)
def update_cache_status(precomputed_frames, state_data):
    """Update status message to show when cached frames are active."""
    if precomputed_frames and state_data:
        # Get actual number of animation frames, not dict keys
        if isinstance(precomputed_frames, dict) and 'frames' in precomputed_frames:
            total_frames = len(precomputed_frames['frames'])
        else:
            total_frames = len(precomputed_frames)
        return f"✓ Using cached frames ({total_frames} total)"
    return "Pre-compute for faster navigation"


# =========================================================
# Clear pre-computed frames when parameters change
# =========================================================

@callback(
    Output("precomputed-frames-store", "data", allow_duplicate=True),
    Input("n-value-dropdown", "value"),
    Input("m-values-input", "value"),
    Input("order-type-dropdown", "value"),
    Input("plot-options-store", "data"),
    prevent_initial_call=True,
)
def clear_precomputed_frames(n, m_values, order_type, plot_options):
    """Clear pre-computed frames when n, m_values, order_type, or options change."""
    return None


# =========================================================
# Pre-compute all frames callback
# =========================================================

@callback(
    Output("precomputed-frames-store", "data", allow_duplicate=True),
    Output("precompute-status", "children", allow_duplicate=True),
    Output("precompute-frames-button", "disabled", allow_duplicate=True),
    Input("precompute-frames-button", "n_clicks"),
    State("sequence-state", "data"),
    State("plot-options-store", "data"),
    State("order-type-dropdown", "value"),
    prevent_initial_call=True,
)
def precompute_all_frames(n_clicks, state_data, plot_options, order_type):
    """Pre-compute all frames for faster navigation using the m values from state."""
    if not n_clicks or not state_data or not plot_options:
        return None, "", False

    state = SequenceState.from_dict(state_data)
    n = state.n
    m_list = state.m_list  # Use the m values array from state, not 1 to 2^n

    # Safety check: only allow n <= 10
    if n > 10:
        return None, "❌ n > 10: Too large for pre-computation", False

    if not m_list:
        return None, "❌ No m values to compute", False

    # Compute all frames
    all_frames = {}
    num_frames = len(m_list)

    try:
        # Load sequences and compute cube data once
        sequences = load_sequences(n)
        cube_data_dict = cube_sequence_info(sequences, order_type)

        # Convert to numpy arrays
        cube_data = {}
        for k, v in cube_data_dict.items():
            if isinstance(v, list) and v and isinstance(v[0], list):
                cube_data[k] = [np.array(x) for x in v]
            elif isinstance(v, list):
                try:
                    cube_data[k] = np.array(v)
                except Exception:
                    cube_data[k] = v
            else:
                cube_data[k] = v

        # Calculate max path lines and tail lines across the specified m values
        # This ensures every frame has the same trace count for smooth animation
        max_path_lines = 0
        if plot_options.get('connect_new', False) and plot_options.get('show_new', False):
            for m in m_list:
                m_idx = m - 1  # Convert 1-indexed m to 0-indexed
                if m_idx >= 0 and m_idx < len(cube_data['new_path_lines']):
                    path_data = cube_data['new_path_lines'][m_idx]
                    if hasattr(path_data, 'shape') and path_data.size > 0 and path_data.shape[0] == 4:
                        max_path_lines = max(max_path_lines, path_data.shape[1])

        # Max tail lines is simply tail_length (or num_frames-1 if smaller)
        tail_length = plot_options.get('tail_length', 0)
        max_tail_lines = min(tail_length, num_frames - 1) if tail_length > 0 else 0

        # Generate figures for specified m values with reserved slots for consistent trace count
        all_figs = []
        for m in m_list:
            fig = create_cube_figure(
                cube_data, m, plot_options,
                reserved_path_slots=max_path_lines,
                reserved_tail_slots=max_tail_lines
            )
            all_figs.append(fig)

        # Now create frames - all figures should have the same trace count
        # due to reserved slots, so no padding needed
        # Frame names use the actual m values from m_list
        frames = []
        for m, fig in zip(m_list, all_figs):
            # Convert traces to explicit dictionaries to preserve all properties
            frame_data = [trace.to_plotly_json() for trace in fig.data]

            # Create animation frame with actual m value as name
            frame = go.Frame(
                data=frame_data,
                layout={
                    'shapes': fig.layout.shapes if hasattr(fig.layout, 'shapes') else [],
                    'annotations': fig.layout.annotations if hasattr(fig.layout, 'annotations') else [],
                },
                name=str(m)
            )
            frames.append(frame)

        # Use first figure as base
        base_fig = all_figs[0]
        base_fig.frames = frames

        # Add slider and play/pause buttons for animation
        # Slider steps use the actual m values from m_list
        base_fig.update_layout(
            updatemenus=[{
                "type": "buttons",
                "showactive": False,
                "xanchor": "left",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "\u00A0\u00A0Play\u00A0\u00A0",
                        "method": "animate",
                        "args": [None, {
                            "frame": {"duration": 500, "redraw": True},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                            "fromcurrent": True
                        }]
                    },
                    {
                        "label": "\u00A0Pause\u00A0",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]
                    }
                ]
            }],
            sliders=[{
                "currentvalue": {"prefix": "m = ", "visible": True, "xanchor": "center"},
                "transition": {"duration": 0},
                "steps": [
                    {
                        "args": [[str(m)], {
                            "frame": {"duration": 0, "redraw": True},
                            "mode": "immediate",
                            "transition": {"duration": 0, "easing": "linear"}
                        }],
                        "label": str(m),
                        "method": "animate"
                    }
                    for m in m_list
                ]
            }]
        )

        # Pre-compute info panel data for the specified m values
        info_data = []
        for m in m_list:
            m_idx = m - 1
            current_set = cube_data['Sets'][m_idx]
            k = len(current_set)

            # Format set as {1, 2, 3} or ∅
            if k > 0:
                set_str = '{' + ', '.join(map(str, current_set)) + '}'
            else:
                set_str = '∅'

            # Calculate Group information
            info = ud_group_info(m, n)

            # Get union size and new sets count
            union_size = cube_data['cumulative_union_sizes'][m_idx]
            new_sets_count = len(cube_data['union_new_ranks'][m_idx])

            # Compute Base/Copy lex/colex ranks
            bc_ranks = compute_base_copy_ranks(current_set, n)

            # For odd n, compute middle value annotation
            if n % 2 == 1:
                mid_value = (n + 1) // 2
                if mid_value in current_set:
                    base_annotation = f"(w/ {mid_value})"
                else:
                    base_annotation = f"(w/o {mid_value})"
            else:
                base_annotation = None

            info_data.append({
                'n': n,
                'm': m,
                'k': k,
                'set': set_str,
                'set_array': list(current_set),  # Store the actual set for dot display
                'direction': info['direction'],
                'size': info['block'],
                'entry': info['pos'],
                'union_size': union_size,
                'new_sets': new_sets_count,
                'base_lex': bc_ranks['base_lex'],
                'base_colex': bc_ranks['base_colex'],
                'copy_lex': bc_ranks['copy_lex'],
                'copy_colex': bc_ranks['copy_colex'],
                'base_annotation': base_annotation
            })

        # Store the animated figure and info data
        all_frames = base_fig.to_dict()
        all_frames['info_data'] = info_data  # Add info data to the stored structure

        status = f"✓ Pre-computed {num_frames} frames for n={n} (animated)"
        return all_frames, status, False

    except Exception as e:
        return None, f"❌ Error: {str(e)}", False


# =========================================================
# Visualization callback
# =========================================================

@callback(
    Output("cube-graph", "figure"),
    Input("cube-data-store", "data"),
    Input("sequence-state", "data"),
    Input("plot-options-store", "data"),
    Input("precomputed-frames-store", "data"),
    prevent_initial_call=True,
)
def update_figure(cube_data, state_data, plot_options, precomputed_frames):
    if not cube_data or not state_data or not plot_options:
        return go.Figure()

    state = SequenceState.from_dict(state_data)
    m = state.current_m
    if m is None:
        return go.Figure()

    # Check if we have pre-computed animated figure
    if precomputed_frames and isinstance(precomputed_frames, dict) and 'frames' in precomputed_frames:
        # If frames are precomputed and only sequence-state changed, don't re-render
        # The client-side animation handles frame switching
        triggered = ctx.triggered_id
        if triggered == "sequence-state":
            # Sequence state changed - this happens from slider/WASD navigation
            # Don't regenerate the figure, let Plotly handle it client-side
            raise PreventUpdate

        # We have an animated figure with frames
        # Only return the full animated figure when frames or options change
        animated_fig = go.Figure(precomputed_frames)

        # Find and apply the specific frame for current m
        target_frame_idx = m - 1  # frames are 0-indexed
        if target_frame_idx < len(precomputed_frames['frames']):
            target_frame = precomputed_frames['frames'][target_frame_idx]

            # Replace the figure's data with the target frame's data
            animated_fig.data = []
            for trace_data in target_frame['data']:
                animated_fig.add_trace(go.Scatter(trace_data))

            # Update layout elements (shapes, annotations) from the frame
            if 'layout' in target_frame:
                if 'shapes' in target_frame['layout']:
                    animated_fig.update_layout(shapes=target_frame['layout']['shapes'])
                if 'annotations' in target_frame['layout']:
                    animated_fig.update_layout(annotations=target_frame['layout']['annotations'])

            # Update slider position
            animated_fig.update_layout(
                sliders=[{
                    **precomputed_frames['layout']['sliders'][0],
                    'active': target_frame_idx
                }]
            )

        return animated_fig

    # Otherwise, compute on demand (normal behavior)
    result = {}
    for k, v in cube_data.items():
        if isinstance(v, list) and v and isinstance(v[0], list):
            result[k] = [np.array(x) for x in v]
        elif isinstance(v, list):
            try:
                result[k] = np.array(v)
            except Exception:
                result[k] = v
        else:
            result[k] = v

    return create_cube_figure(result, m, plot_options)


# =========================================================
# Sync sequence state with animation slider
# =========================================================

@callback(
    Output("sequence-state", "data", allow_duplicate=True),
    Input("cube-graph", "relayoutData"),
    State("sequence-state", "data"),
    State("precomputed-frames-store", "data"),
    prevent_initial_call=True,
)
def sync_state_with_slider(relayout_data, state_data, precomputed_frames):
    """
    Update sequence state when the animation slider is moved.
    This keeps the info panel in sync with the animation.
    """
    if not relayout_data or not state_data:
        raise PreventUpdate

    # Check if frames are precomputed (animation mode)
    if not precomputed_frames or not isinstance(precomputed_frames, dict):
        raise PreventUpdate

    # Look for slider change in relayoutData
    # The slider change comes in as 'sliders[0].active'
    if 'sliders[0].active' in relayout_data:
        slider_position = relayout_data['sliders[0].active']

        # Convert slider position (0-indexed) to m value (1-indexed)
        new_m = slider_position + 1

        # Update sequence state index to match
        state = SequenceState.from_dict(state_data)

        # Find the index in m_list that corresponds to this m value
        if new_m in state.m_list:
            new_index = state.m_list.index(new_m)
            new_state = SequenceState(state.n, state.m_list, new_index)
            return new_state.to_dict()

    raise PreventUpdate


# =========================================================
# Client-side info panel update during animation
# =========================================================

app.clientside_callback(
    """
    function(relayoutData, precomputedFrames, textColor) {
        // Check if we have precomputed data with info
        if (!precomputedFrames || !precomputedFrames.info_data) {
            return window.dash_clientside.no_update;
        }

        // Check if slider changed (note: position 0 is valid, so check for undefined/null)
        if (!relayoutData || !('sliders[0].active' in relayoutData)) {
            return window.dash_clientside.no_update;
        }

        const sliderPosition = relayoutData['sliders[0].active'];

        // Validate slider position is a number
        if (typeof sliderPosition !== 'number') {
            return window.dash_clientside.no_update;
        }
        const info = precomputedFrames.info_data[sliderPosition];

        if (!info) {
            return window.dash_clientside.no_update;
        }

        textColor = textColor || '#f5fba2';

        // Build dot display HTML
        let dotsHTML = '<div style="display: flex; justify-content: center; margin-top: 10px;">';
        for (let i = 0; i < info.n; i++) {
            const isInSet = info.set_array.includes(i + 1);
            const bgColor = isInSet ? textColor : 'transparent';
            dotsHTML += `
                <div style="display: inline-block; text-align: center; margin: 0 8px;">
                    <div style="width: 12px; height: 12px; border-radius: 50%; background-color: ${bgColor}; border: 2px solid ${textColor}; margin: 0 auto 4px auto;"></div>
                    <div style="font-size: 12px; color: ${textColor};">${i + 1}</div>
                </div>
            `;
        }
        dotsHTML += '</div>';

        // Build Base/Copy display values (add annotation for odd n)
        const baseLexDisplay = info.base_annotation ? info.base_lex + ' ' + info.base_annotation : info.base_lex;
        const baseColexDisplay = info.base_annotation ? info.base_colex + ' ' + info.base_annotation : info.base_colex;

        // Build complete HTML matching server-side structure: set_str, dots, spacing, table
        const completeHTML =
            `<div style="font-size: 18px; margin-bottom: 10px; color: ${textColor}; text-align: center;">${info.set}</div>` +
            dotsHTML +
            `<div style="margin-top: 15px;"></div>` +
            `<table style="width: 100%; font-size: 18px; color: ${textColor}; border-collapse: collapse; table-layout: fixed;"><tbody>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; border-top: 1px solid ${textColor}; width: 50%;"><i>n</i></td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; border-top: 1px solid ${textColor}; width: 50%;">${info.n}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; width: 50%;"><i>m</i></td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">${info.m}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; border-bottom: 1px solid ${textColor}; width: 50%;"><i>k</i></td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; border-bottom: 1px solid ${textColor}; width: 50%;">${info.k}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">Up/Down</td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">${info.direction}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">Size</td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">${info.size}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; border-bottom: 1px solid ${textColor}; width: 50%;">Entry</td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; border-bottom: 1px solid ${textColor}; width: 50%;">${info.entry}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">Union Size</td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">${info.union_size}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; border-bottom: 1px solid ${textColor}; width: 50%;">New Sets</td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; border-bottom: 1px solid ${textColor}; width: 50%;">${info.new_sets}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">Base lex</td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">${baseLexDisplay}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">Base colex</td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">${baseColexDisplay}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">Copy lex</td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; width: 50%;">${info.copy_lex}</td></tr>` +
            `<tr><td style="text-align: center; padding: 4px; color: ${textColor}; border-left: 1px solid ${textColor}; border-right: 1px solid ${textColor}; border-bottom: 1px solid ${textColor}; width: 50%;">Copy colex</td><td style="text-align: center; padding: 4px; color: ${textColor}; border-right: 1px solid ${textColor}; border-bottom: 1px solid ${textColor}; width: 50%;">${info.copy_colex}</td></tr>` +
            `</tbody></table>`;

        // Return a Dash Div component with complete HTML
        return {
            namespace: 'dash_html_components',
            type: 'Div',
            props: {
                style: { color: textColor },
                dangerouslySetInnerHTML: {
                    __html: completeHTML
                }
            }
        };
    }
    """,
    Output("info-details", "children", allow_duplicate=True),
    Input("cube-graph", "relayoutData"),
    State("precomputed-frames-store", "data"),
    State("col-text", "value"),
    prevent_initial_call=True,
)


# =========================================================
# Info panel callback
# =========================================================

@callback(
    Output("info-details", "children"),
    Input("cube-data-store", "data"),
    Input("sequence-state", "data"),
    Input("col-text", "value"),
    State("precomputed-frames-store", "data"),
    prevent_initial_call=True,
)
def update_info_panel(cube_data, state_data, text_color, precomputed_frames):
    # If frames are precomputed with info data, let clientside callback handle it
    if precomputed_frames and isinstance(precomputed_frames, dict) and 'info_data' in precomputed_frames:
        # Check what triggered this callback
        triggered = ctx.triggered_id
        # If sequence-state changed during animation mode, don't update (clientside handles it)
        if triggered == "sequence-state":
            raise PreventUpdate

    if not cube_data or not state_data:
        return html.Div("Loading...", style={"color": text_color or DEFAULT_STATE["col_text"]})

    state = SequenceState.from_dict(state_data)
    m_value = state.current_m
    n = state.n

    if m_value is None:
        return html.Div("No data", style={"color": text_color or DEFAULT_STATE["col_text"]})

    text_color = text_color or DEFAULT_STATE["col_text"]

    # Get current set
    current_set = cube_data['Sets'][m_value - 1]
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

    # Get union size and new sets count
    union_size = cube_data['cumulative_union_sizes'][m_value - 1]
    new_sets_count = len(cube_data['union_new_ranks'][m_value - 1])

    # Compute Base/Copy lex/colex ranks (only for even n)
    bc_ranks = compute_base_copy_ranks(current_set, n)

    # For odd n, compute middle value annotation
    if n % 2 == 1:
        mid_value = (n + 1) // 2
        if mid_value in current_set:
            base_annotation = f"(w/ {mid_value})"
        else:
            base_annotation = f"(w/o {mid_value})"
    else:
        base_annotation = None

    # Create combined info table with 2 columns (label | value)
    info_table = html.Table([
        html.Tbody([
            html.Tr([
                html.Td(html.I("n"), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'borderTop': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(str(n), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'borderTop': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td(html.I("m"), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(str(m_value), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td(html.I("k"), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'borderBottom': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(str(k), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'borderBottom': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td("Up/Down", style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(group_direction, style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td("Size", style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(str(block), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td("Entry", style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'borderBottom': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(str(I), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'borderBottom': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td("Union Size", style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(str(union_size), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td("New Sets", style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'borderBottom': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(str(new_sets_count), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'borderBottom': f'1px solid {text_color}', 'width': '50%'})
            ]),
            # Base/Copy lex/colex rows
            # For odd n, show middle element status annotation
            html.Tr([
                html.Td("Base lex", style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(f"{bc_ranks['base_lex']} {base_annotation}" if base_annotation else str(bc_ranks['base_lex']), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td("Base colex", style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(f"{bc_ranks['base_colex']} {base_annotation}" if base_annotation else str(bc_ranks['base_colex']), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td("Copy lex", style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(str(bc_ranks['copy_lex']), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'width': '50%'})
            ]),
            html.Tr([
                html.Td("Copy colex", style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderLeft': f'1px solid {text_color}', 'borderRight': f'1px solid {text_color}', 'borderBottom': f'1px solid {text_color}', 'width': '50%'}),
                html.Td(str(bc_ranks['copy_colex']), style={'textAlign': 'center', 'padding': '4px', 'color': text_color, 'borderRight': f'1px solid {text_color}', 'borderBottom': f'1px solid {text_color}', 'width': '50%'})
            ])
        ])
    ], style={'width': '100%', 'fontSize': '18px', 'color': text_color, 'borderCollapse': 'collapse', 'tableLayout': 'fixed'})

    # Create visual set display with dots
    dot_display = html.Div([
        html.Div([
            html.Div(
                style={
                    'display': 'inline-block',
                    'textAlign': 'center',
                    'margin': '0 8px'
                },
                children=[
                    html.Div(
                        style={
                            'width': '12px',
                            'height': '12px',
                            'borderRadius': '50%',
                            'backgroundColor': text_color if (i + 1) in current_set else 'transparent',
                            'border': f'2px solid {text_color}',
                            'margin': '0 auto 4px auto'
                        }
                    ),
                    html.Div(
                        str(i + 1),
                        style={
                            'fontSize': '12px',
                            'color': text_color
                        }
                    )
                ]
            )
            for i in range(n)
        ], style={'display': 'flex', 'justifyContent': 'center', 'marginTop': '10px'})
    ])

    return html.Div([
        html.Div(set_str, style={'fontSize': '18px', 'marginBottom': '10px', 'color': text_color, 'textAlign': 'center'}),
        dot_display,
        html.Div(style={'marginTop': '15px'}),
        info_table
    ], style={'color': text_color})


# =========================================================
# Theme callback - Update all colors when theme changes
# =========================================================

@callback(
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
    Input('theme-dropdown', 'value'),
    prevent_initial_call=True
)
def update_theme_colors(theme):
    """Update all color pickers when theme changes"""

    if theme == 'dark':
        # Dark theme: dark background, light text, pastel colors
        return (
            '#3C4B68',      # Background
            '#f5fba2',      # Text
            '#3c4b68',      # Input background
            '#f6ff7a',      # Past Sets
            '#9900ff',      # Seq Up/Down
            '#FF8C00',      # Tail Lines
            '#000000',      # FUI Union
            '#00fffb',      # FUI Up/Down
            '#5cff5c',      # New Sets
            '#ff5757',      # New Sets Up/Down
            '#88FF88',      # Shade
            '#FF8888',      # Shade Indicate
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
# Auto-update m-values and marker size when n changes
# =========================================================

@callback(
    Output('m-values-input', 'value'),
    Output('marker-size-input', 'value'),
    Input('n-value-dropdown', 'value'),
    prevent_initial_call=True
)
def update_m_values_on_n_change(n):
    """Auto-update m-values range and marker size when n changes"""
    marker_size_map = {3: 80, 4: 60, 5: 40, 6: 30, 7: 20, 8: 10, 9: 6, 10: 5, 11: 5, 12: 3}
    return f"1:{2**n}", marker_size_map.get(n, 20)


# =========================================================
# Navigation button disabled states
# =========================================================

@callback(
    Output('back-button-right', 'disabled'),
    Output('forward-button-right', 'disabled'),
    Output('goto-first-button-right', 'disabled'),
    Output('goto-last-button-right', 'disabled'),
    Input('sequence-state', 'data'),
)
def update_button_states(state_data):
    """Update navigation button disabled states based on current position"""
    if not state_data:
        return True, True, True, True

    state = SequenceState.from_dict(state_data)

    back_disabled = state.is_at_start
    forward_disabled = state.is_at_end
    first_disabled = state.is_at_start
    last_disabled = state.is_at_end

    return back_disabled, forward_disabled, first_disabled, last_disabled


# =========================================================
# Settings Save/Load/Default callbacks
# =========================================================

# Save button callback - writes to localStorage via dcc.Store
@callback(
    Output('settings-trigger', 'children'),
    Output('sequence-settings-local', 'data'),
    Input('settings-save-btn', 'n_clicks'),
    State('n-value-dropdown', 'value'),
    State('m-values-input', 'value'),
    State('allow-arrows-checkbox', 'value'),
    State('order-type-dropdown', 'value'),
    State('marker-size-input', 'value'),
    State('seq-show-past', 'value'),
    State('seq-indicate-ud', 'value'),
    State('seq-use-half-marker', 'value'),
    State('seq-tail-length', 'value'),
    State('fui-show-union', 'value'),
    State('fui-indicate-ud', 'value'),
    State('fui-show-new', 'value'),
    State('fui-indicate-ud-new', 'value'),
    State('fui-connect-new', 'value'),
    State('shad-identify-k', 'value'),
    State('shad-k-value', 'value'),
    State('shad-indicator', 'value'),
    prevent_initial_call=True
)
def save_settings(n_clicks, n_val, m_vals, allow_arrows, order_type, marker_size,
                  show_past, indicate_ud, half_marker, tail_len,
                  fui_union, fui_ud, fui_new, fui_ud_new, fui_connect,
                  shad_k, shad_k_val, shad_indicator):
    settings = {
        "seq_n_value": n_val,
        "seq_m_values": m_vals,
        "seq_allow_arrow_keys": allow_arrows,
        "seq_order_type": order_type,
        "seq_marker_size": marker_size,
        "seq_show_past": show_past,
        "seq_indicate_ud": indicate_ud,
        "seq_use_half_marker": half_marker,
        "seq_tail_length": tail_len,
        "fui_show_union": fui_union,
        "fui_indicate_ud": fui_ud,
        "fui_show_new": fui_new,
        "fui_indicate_ud_new": fui_ud_new,
        "fui_connect_new": fui_connect,
        "shad_identify_k": shad_k,
        "shad_k_value": shad_k_val,
        "shad_indicator": shad_indicator,
    }

    # Return settings to localStorage store
    return "Settings saved!", settings


# Load button callback - Step 1: Load n-value and store m-values/marker-size for later
# Now reads from localStorage via dcc.Store instead of server-side JSON file
@callback(
    Output('n-value-dropdown', 'value', allow_duplicate=True),
    Output('allow-arrows-checkbox', 'value', allow_duplicate=True),
    Output('order-type-dropdown', 'value', allow_duplicate=True),
    Output('seq-show-past', 'value', allow_duplicate=True),
    Output('seq-indicate-ud', 'value', allow_duplicate=True),
    Output('seq-use-half-marker', 'value', allow_duplicate=True),
    Output('seq-tail-length', 'value', allow_duplicate=True),
    Output('fui-show-union', 'value', allow_duplicate=True),
    Output('fui-indicate-ud', 'value', allow_duplicate=True),
    Output('fui-show-new', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-new', 'value', allow_duplicate=True),
    Output('fui-connect-new', 'value', allow_duplicate=True),
    Output('shad-identify-k', 'value', allow_duplicate=True),
    Output('shad-k-value', 'value', allow_duplicate=True),
    Output('shad-indicator', 'value', allow_duplicate=True),
    Output('settings-restore-store', 'data'),
    Input('settings-load-btn', 'n_clicks'),
    State('sequence-settings-local', 'data'),
    prevent_initial_call=True
)
def load_settings_step1(n_clicks, local_settings):
    # Read from localStorage store instead of server-side file
    settings = local_settings if local_settings else {}

    # Store m-values and marker-size to restore after auto-update
    restore_data = {
        "m_values": settings.get("seq_m_values", DEFAULT_STATE["seq_m_values"]),
        "marker_size": settings.get("seq_marker_size", DEFAULT_STATE.get("seq_marker_size", 14))
    }

    return (
        settings.get("seq_n_value", DEFAULT_STATE["seq_n_value"]),
        settings.get("seq_allow_arrow_keys", DEFAULT_STATE["seq_allow_arrow_keys"]),
        settings.get("seq_order_type", DEFAULT_STATE["seq_order_type"]),
        settings.get("seq_show_past", DEFAULT_STATE.get("seq_show_past", True)),
        settings.get("seq_indicate_ud", DEFAULT_STATE.get("seq_indicate_ud", True)),
        settings.get("seq_use_half_marker", DEFAULT_STATE.get("seq_use_half_marker", False)),
        settings.get("seq_tail_length", DEFAULT_STATE.get("seq_tail_length", 0)),
        settings.get("fui_show_union", DEFAULT_STATE.get("fui_show_union", True)),
        settings.get("fui_indicate_ud", DEFAULT_STATE.get("fui_indicate_ud", True)),
        settings.get("fui_show_new", DEFAULT_STATE.get("fui_show_new", True)),
        settings.get("fui_indicate_ud_new", DEFAULT_STATE.get("fui_indicate_ud_new", True)),
        settings.get("fui_connect_new", DEFAULT_STATE.get("fui_connect_new", True)),
        settings.get("shad_identify_k", DEFAULT_STATE.get("shad_identify_k", False)),
        settings.get("shad_k_value", DEFAULT_STATE.get("shad_k_value", 0)),
        settings.get("shad_indicator", DEFAULT_STATE.get("shad_indicator", "Square")),
        restore_data
    )


# Load button callback - Step 2: Restore m-values and marker-size after auto-update
@callback(
    Output('m-values-input', 'value', allow_duplicate=True),
    Output('marker-size-input', 'value', allow_duplicate=True),
    Input('settings-restore-store', 'data'),
    prevent_initial_call=True
)
def load_settings_step2(restore_data):
    if restore_data:
        return restore_data["m_values"], restore_data["marker_size"]
    return no_update, no_update


# Default button callback - Step 1: Load n-value and store m-values/marker-size for later
@callback(
    Output('n-value-dropdown', 'value', allow_duplicate=True),
    Output('allow-arrows-checkbox', 'value', allow_duplicate=True),
    Output('order-type-dropdown', 'value', allow_duplicate=True),
    Output('seq-show-past', 'value', allow_duplicate=True),
    Output('seq-indicate-ud', 'value', allow_duplicate=True),
    Output('seq-use-half-marker', 'value', allow_duplicate=True),
    Output('seq-tail-length', 'value', allow_duplicate=True),
    Output('fui-show-union', 'value', allow_duplicate=True),
    Output('fui-indicate-ud', 'value', allow_duplicate=True),
    Output('fui-show-new', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-new', 'value', allow_duplicate=True),
    Output('fui-connect-new', 'value', allow_duplicate=True),
    Output('shad-identify-k', 'value', allow_duplicate=True),
    Output('shad-k-value', 'value', allow_duplicate=True),
    Output('shad-indicator', 'value', allow_duplicate=True),
    Output('settings-restore-store', 'data', allow_duplicate=True),
    Input('settings-default-btn', 'n_clicks'),
    prevent_initial_call=True
)
def reset_to_defaults_step1(n_clicks):
    # Store m-values and marker-size to restore after auto-update
    restore_data = {
        "m_values": DEFAULT_STATE["seq_m_values"],
        "marker_size": DEFAULT_STATE.get("seq_marker_size", 14)
    }

    return (
        DEFAULT_STATE["seq_n_value"],
        DEFAULT_STATE["seq_allow_arrow_keys"],
        DEFAULT_STATE["seq_order_type"],
        DEFAULT_STATE.get("seq_show_past", True),
        DEFAULT_STATE.get("seq_indicate_ud", True),
        DEFAULT_STATE.get("seq_use_half_marker", False),
        DEFAULT_STATE.get("seq_tail_length", 0),
        DEFAULT_STATE.get("fui_show_union", True),
        DEFAULT_STATE.get("fui_indicate_ud", True),
        DEFAULT_STATE.get("fui_show_new", True),
        DEFAULT_STATE.get("fui_indicate_ud_new", True),
        DEFAULT_STATE.get("fui_connect_new", True),
        DEFAULT_STATE.get("shad_identify_k", False),
        DEFAULT_STATE.get("shad_k_value", 0),
        DEFAULT_STATE.get("shad_indicator", "Square"),
        restore_data
    )


# =========================================================
# Color Settings Save/Load/Default callbacks
# =========================================================

# Save color settings - writes to localStorage via dcc.Store
@callback(
    Output('color-settings-trigger', 'children'),
    Output('color-settings-local', 'data'),
    Input('color-settings-save-btn', 'n_clicks'),
    State('col-background', 'value'),
    State('col-text', 'value'),
    State('col-input-background', 'value'),
    State('seq-initial-color', 'value'),
    State('seq-show-past-color', 'value'),
    State('seq-indicate-ud-color', 'value'),
    State('seq-tail-color', 'value'),
    State('fui-show-union-color', 'value'),
    State('fui-indicate-ud-color', 'value'),
    State('fui-show-new-color', 'value'),
    State('fui-indicate-ud-new-color', 'value'),
    State('shad-shade-color', 'value'),
    State('shad-indicate-color', 'value'),
    prevent_initial_call=True
)
def save_color_settings(n_clicks, bg, text, input_bg, initial, past, ud, tail, fui_union, fui_ud, fui_new, fui_ud_new, shade, shade_ind):
    color_settings = {
        "col_background": bg,
        "col_text": text,
        "col_input_background": input_bg,
        "seq_initial_color": initial,
        "seq_show_past_color": past,
        "seq_indicate_ud_color": ud,
        "seq_tail_color": tail,
        "fui_show_union_color": fui_union,
        "fui_indicate_ud_color": fui_ud,
        "fui_show_new_color": fui_new,
        "fui_indicate_ud_new_color": fui_ud_new,
        "shad_shade_color": shade,
        "shad_indicate_color": shade_ind,
    }

    # Return settings to localStorage store
    return "Color settings saved!", color_settings


# Load color settings - reads from localStorage via dcc.Store
@callback(
    Output('col-background', 'value', allow_duplicate=True),
    Output('col-text', 'value', allow_duplicate=True),
    Output('col-input-background', 'value', allow_duplicate=True),
    Output('seq-initial-color', 'value', allow_duplicate=True),
    Output('seq-show-past-color', 'value', allow_duplicate=True),
    Output('seq-indicate-ud-color', 'value', allow_duplicate=True),
    Output('seq-tail-color', 'value', allow_duplicate=True),
    Output('fui-show-union-color', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-color', 'value', allow_duplicate=True),
    Output('fui-show-new-color', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-new-color', 'value', allow_duplicate=True),
    Output('shad-shade-color', 'value', allow_duplicate=True),
    Output('shad-indicate-color', 'value', allow_duplicate=True),
    Input('color-settings-load-btn', 'n_clicks'),
    State('color-settings-local', 'data'),
    prevent_initial_call=True
)
def load_color_settings(n_clicks, local_settings):
    # Read from localStorage store instead of server-side file
    settings = local_settings if local_settings else {}

    return (
        settings.get("col_background", DEFAULT_STATE["col_background"]),
        settings.get("col_text", DEFAULT_STATE["col_text"]),
        settings.get("col_input_background", DEFAULT_STATE["col_input_background"]),
        settings.get("seq_initial_color", DEFAULT_STATE.get("seq_initial_color", "#BEBEBE")),
        settings.get("seq_show_past_color", DEFAULT_STATE["seq_show_past_color"]),
        settings.get("seq_indicate_ud_color", DEFAULT_STATE["seq_indicate_ud_color"]),
        settings.get("seq_tail_color", DEFAULT_STATE.get("seq_tail_color", "#FF8C00")),
        settings.get("fui_show_union_color", DEFAULT_STATE["fui_show_union_color"]),
        settings.get("fui_indicate_ud_color", DEFAULT_STATE["fui_indicate_ud_color"]),
        settings.get("fui_show_new_color", DEFAULT_STATE["fui_show_new_color"]),
        settings.get("fui_indicate_ud_new_color", DEFAULT_STATE["fui_indicate_ud_new_color"]),
        settings.get("shad_shade_color", DEFAULT_STATE.get("shad_shade_color", "#00FF00")),
        settings.get("shad_indicate_color", DEFAULT_STATE.get("shad_indicate_color", "#FF0000")),
    )


# Reset colors to defaults
@callback(
    Output('col-background', 'value', allow_duplicate=True),
    Output('col-text', 'value', allow_duplicate=True),
    Output('col-input-background', 'value', allow_duplicate=True),
    Output('seq-initial-color', 'value', allow_duplicate=True),
    Output('seq-show-past-color', 'value', allow_duplicate=True),
    Output('seq-indicate-ud-color', 'value', allow_duplicate=True),
    Output('seq-tail-color', 'value', allow_duplicate=True),
    Output('fui-show-union-color', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-color', 'value', allow_duplicate=True),
    Output('fui-show-new-color', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-new-color', 'value', allow_duplicate=True),
    Output('shad-shade-color', 'value', allow_duplicate=True),
    Output('shad-indicate-color', 'value', allow_duplicate=True),
    Input('color-settings-default-btn', 'n_clicks'),
    prevent_initial_call=True
)
def reset_color_settings(n_clicks):
    return (
        DEFAULT_STATE["col_background"],
        DEFAULT_STATE["col_text"],
        DEFAULT_STATE["col_input_background"],
        DEFAULT_STATE.get("seq_initial_color", "#BEBEBE"),
        DEFAULT_STATE["seq_show_past_color"],
        DEFAULT_STATE["seq_indicate_ud_color"],
        DEFAULT_STATE.get("seq_tail_color", "#FF8C00"),
        DEFAULT_STATE["fui_show_union_color"],
        DEFAULT_STATE["fui_indicate_ud_color"],
        DEFAULT_STATE["fui_show_new_color"],
        DEFAULT_STATE["fui_indicate_ud_new_color"],
        DEFAULT_STATE.get("shad_shade_color", "#00FF00"),
        DEFAULT_STATE.get("shad_indicate_color", "#FF0000"),
    )


# =========================================================
# Reset All Button - resets both sequence settings and colors
# =========================================================

@callback(
    # Sequence settings outputs
    Output('n-value-dropdown', 'value', allow_duplicate=True),
    Output('allow-arrows-checkbox', 'value', allow_duplicate=True),
    Output('order-type-dropdown', 'value', allow_duplicate=True),
    Output('seq-show-past', 'value', allow_duplicate=True),
    Output('seq-indicate-ud', 'value', allow_duplicate=True),
    Output('seq-use-half-marker', 'value', allow_duplicate=True),
    Output('seq-tail-length', 'value', allow_duplicate=True),
    Output('fui-show-union', 'value', allow_duplicate=True),
    Output('fui-indicate-ud', 'value', allow_duplicate=True),
    Output('fui-show-new', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-new', 'value', allow_duplicate=True),
    Output('fui-connect-new', 'value', allow_duplicate=True),
    Output('shad-identify-k', 'value', allow_duplicate=True),
    Output('shad-k-value', 'value', allow_duplicate=True),
    Output('shad-indicator', 'value', allow_duplicate=True),
    Output('settings-restore-store', 'data', allow_duplicate=True),
    # Color settings outputs
    Output('col-background', 'value', allow_duplicate=True),
    Output('col-text', 'value', allow_duplicate=True),
    Output('col-input-background', 'value', allow_duplicate=True),
    Output('seq-initial-color', 'value', allow_duplicate=True),
    Output('seq-show-past-color', 'value', allow_duplicate=True),
    Output('seq-indicate-ud-color', 'value', allow_duplicate=True),
    Output('seq-tail-color', 'value', allow_duplicate=True),
    Output('fui-show-union-color', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-color', 'value', allow_duplicate=True),
    Output('fui-show-new-color', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-new-color', 'value', allow_duplicate=True),
    Output('shad-shade-color', 'value', allow_duplicate=True),
    Output('shad-indicate-color', 'value', allow_duplicate=True),
    Input('reset-all-btn', 'n_clicks'),
    prevent_initial_call=True
)
def reset_all_settings(n_clicks):
    """Reset all settings (sequence and colors) to defaults."""
    # Store m-values and marker-size to restore after auto-update
    restore_data = {
        "m_values": DEFAULT_STATE["seq_m_values"],
        "marker_size": DEFAULT_STATE.get("seq_marker_size", 14)
    }

    return (
        # Sequence settings
        DEFAULT_STATE["seq_n_value"],
        DEFAULT_STATE["seq_allow_arrow_keys"],
        DEFAULT_STATE["seq_order_type"],
        DEFAULT_STATE.get("seq_show_past", True),
        DEFAULT_STATE.get("seq_indicate_ud", True),
        DEFAULT_STATE.get("seq_use_half_marker", False),
        DEFAULT_STATE.get("seq_tail_length", 0),
        DEFAULT_STATE.get("fui_show_union", True),
        DEFAULT_STATE.get("fui_indicate_ud", True),
        DEFAULT_STATE.get("fui_show_new", True),
        DEFAULT_STATE.get("fui_indicate_ud_new", True),
        DEFAULT_STATE.get("fui_connect_new", True),
        DEFAULT_STATE.get("shad_identify_k", False),
        DEFAULT_STATE.get("shad_k_value", 0),
        DEFAULT_STATE.get("shad_indicator", "Square"),
        restore_data,
        # Color settings
        DEFAULT_STATE["col_background"],
        DEFAULT_STATE["col_text"],
        DEFAULT_STATE["col_input_background"],
        DEFAULT_STATE.get("seq_initial_color", "#BEBEBE"),
        DEFAULT_STATE["seq_show_past_color"],
        DEFAULT_STATE["seq_indicate_ud_color"],
        DEFAULT_STATE.get("seq_tail_color", "#FF8C00"),
        DEFAULT_STATE["fui_show_union_color"],
        DEFAULT_STATE["fui_indicate_ud_color"],
        DEFAULT_STATE["fui_show_new_color"],
        DEFAULT_STATE["fui_indicate_ud_new_color"],
        DEFAULT_STATE.get("shad_shade_color", "#00FF00"),
        DEFAULT_STATE.get("shad_indicate_color", "#FF0000"),
    )


# =========================================================
# Image Export Callbacks
# =========================================================

# Export single image
@callback(
    Output('download-single-image', 'data'),
    Input('export-single-btn', 'n_clicks'),
    State('cube-graph', 'figure'),
    State('sequence-state', 'data'),
    State('n-value-dropdown', 'value'),
    State('order-type-dropdown', 'value'),
    prevent_initial_call=True
)
def export_single_image(n_clicks, figure, state_data, n_value, order_type):
    """Export the current graph as a PNG image."""
    if not n_clicks or not figure or not state_data:
        return no_update

    try:
        # Get current m value from state
        state = SequenceState.from_dict(state_data)
        m_value = state.current_m

        if m_value is None:
            return no_update

        # Convert figure dict back to Plotly figure object
        fig = go.Figure(figure)

        # Export to bytes
        img_bytes = export_figure_to_bytes(fig, format='png', width=1200, height=800)

        # Generate filename
        filename = generate_filename(n_value, m_value, order_type, format='png')

        # Return download
        return dcc.send_bytes(img_bytes, filename)

    except Exception as e:
        print(f"Error exporting image: {e}")
        return no_update


# Export all m values as ZIP
@callback(
    Output('download-batch-images', 'data'),
    Input('export-batch-btn', 'n_clicks'),
    State('cube-data-store', 'data'),
    State('sequence-state', 'data'),
    State('n-value-dropdown', 'value'),
    State('m-values-input', 'value'),
    State('order-type-dropdown', 'value'),
    State('marker-size-input', 'value'),
    State('seq-show-past', 'value'),
    State('seq-indicate-ud', 'value'),
    State('seq-use-half-marker', 'value'),
    State('seq-tail-length', 'value'),
    State('fui-show-union', 'value'),
    State('fui-indicate-ud', 'value'),
    State('fui-show-new', 'value'),
    State('fui-indicate-ud-new', 'value'),
    State('fui-connect-new', 'value'),
    State('shad-shade-shadow', 'value'),
    State('shad-indicate', 'value'),
    State('col-text', 'value'),
    State('seq-show-past-color', 'value'),
    State('seq-indicate-ud-color', 'value'),
    State('seq-tail-color', 'value'),
    State('fui-show-union-color', 'value'),
    State('fui-indicate-ud-color', 'value'),
    State('fui-show-new-color', 'value'),
    State('fui-indicate-ud-new-color', 'value'),
    State('shad-shade-color', 'value'),
    State('shad-indicate-color', 'value'),
    State('col-background', 'value'),
    prevent_initial_call=True
)
def export_batch_images(n_clicks, cube_data, state_data, n_value, m_values_str, order_type,
                       marker_size, show_past, indicate_ud, use_half, tail_length,
                       fui_union, fui_ud, fui_new, fui_ud_new, fui_connect,
                       shad_shade, shad_indicate,
                       text_color, past_color, ud_color, tail_color,
                       union_color, fui_ud_color, new_color, fui_ud_new_color,
                       shade_color, indicate_color, bg_color):
    """Export all m values as a ZIP archive."""
    if not n_clicks or not cube_data or not state_data:
        return no_update

    try:
        # Parse m values
        m_list = parse_m_values(m_values_str, n_value)

        if not m_list:
            return no_update

        # Convert cube_data from JSON format back to numpy arrays
        result = {}
        for k, v in cube_data.items():
            if isinstance(v, list) and v and isinstance(v[0], list):
                result[k] = [np.array(x) for x in v]
            elif isinstance(v, list):
                try:
                    result[k] = np.array(v)
                except Exception:
                    result[k] = v
            else:
                result[k] = v

        # Build options dict for plotting (using correct key names expected by plotting.py)
        options = {
            'show_past': show_past,
            'indicate_ud': indicate_ud,
            'use_half_marker': use_half,
            'tail_length': tail_length or 0,
            'show_fui_union': fui_union,
            'indicate_fui_ud': fui_ud,
            'show_new': fui_new,
            'connect_new': fui_connect,
            'indicate_ud_new': fui_ud_new,
            'shad_shade': shad_shade,
            'shad_indicate': shad_indicate,
            'past_color': past_color,
            'indicate_ud_color': ud_color,
            'tail_color': tail_color,
            'fui_union_color': union_color,
            'fui_ud_color': fui_ud_color,
            'new_color': new_color,
            'indicate_ud_new_color': fui_ud_new_color,
            'shade_color': shade_color,
            'indicate_color': indicate_color,
            'background': bg_color,
            'text_color': text_color,
        }

        # Dictionary to store all image files
        file_dict = {}

        # Add marker_size to options
        options['marker_size'] = marker_size

        # Generate figure for each m value
        for m in m_list:
            # Create figure with this m value
            fig = create_cube_figure(
                result,
                m,
                options
            )

            # Export to bytes
            img_bytes = export_figure_to_bytes(fig, format='png', width=1200, height=800)

            # Generate filename
            filename = generate_filename(n_value, m, order_type, format='png')

            # Add to dictionary
            file_dict[filename] = img_bytes

        # Create ZIP archive
        zip_bytes = create_zip_archive(file_dict)

        # Generate ZIP filename
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        zip_filename = f"n{n_value}_all_m_values_{timestamp}.zip"

        # Return download
        return dcc.send_bytes(zip_bytes, zip_filename)

    except Exception as e:
        print(f"Error exporting batch images: {e}")
        import traceback
        traceback.print_exc()
        return no_update


# Update size estimate when m values or n value changes
@callback(
    Output('export-size-estimate', 'children'),
    Input('m-values-input', 'value'),
    Input('n-value-dropdown', 'value'),
    prevent_initial_call=False
)
def update_size_estimate(m_values_str, n_value):
    """Display estimated download size for batch export."""
    try:
        # Parse m values
        m_list = parse_m_values(m_values_str, n_value)

        if not m_list:
            return ""

        num_images = len(m_list)

        # Get estimate
        _, size_str = estimate_export_size(num_images, width=1200, height=800, format='png')

        # Format message
        if num_images == 1:
            return f"Batch export: 1 image, {size_str}"
        else:
            return f"Batch export: {num_images} images, {size_str}"

    except Exception:
        return ""


# =========================================================
# Auto-load settings from localStorage on page load
# =========================================================

# Auto-load sequence settings from localStorage on startup
@callback(
    Output('n-value-dropdown', 'value', allow_duplicate=True),
    Output('allow-arrows-checkbox', 'value', allow_duplicate=True),
    Output('order-type-dropdown', 'value', allow_duplicate=True),
    Output('seq-show-past', 'value', allow_duplicate=True),
    Output('seq-indicate-ud', 'value', allow_duplicate=True),
    Output('seq-use-half-marker', 'value', allow_duplicate=True),
    Output('seq-tail-length', 'value', allow_duplicate=True),
    Output('fui-show-union', 'value', allow_duplicate=True),
    Output('fui-indicate-ud', 'value', allow_duplicate=True),
    Output('fui-show-new', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-new', 'value', allow_duplicate=True),
    Output('fui-connect-new', 'value', allow_duplicate=True),
    Output('shad-identify-k', 'value', allow_duplicate=True),
    Output('shad-k-value', 'value', allow_duplicate=True),
    Output('shad-indicator', 'value', allow_duplicate=True),
    Output('settings-restore-store', 'data', allow_duplicate=True),
    Output('settings-loaded-flag', 'data'),
    Input('sequence-settings-local', 'modified_timestamp'),
    State('sequence-settings-local', 'data'),
    State('settings-loaded-flag', 'data'),
    prevent_initial_call='initial_duplicate'
)
def auto_load_sequence_settings(timestamp, local_settings, already_loaded):
    """Auto-load sequence settings from localStorage on page load."""
    # Only auto-load once on initial page load (when already_loaded is False)
    if already_loaded:
        raise PreventUpdate

    # If no saved settings, use defaults
    if not local_settings:
        raise PreventUpdate

    settings = local_settings

    # Store m-values and marker-size to restore after auto-update
    restore_data = {
        "m_values": settings.get("seq_m_values", DEFAULT_STATE["seq_m_values"]),
        "marker_size": settings.get("seq_marker_size", DEFAULT_STATE.get("seq_marker_size", 14))
    }

    return (
        settings.get("seq_n_value", DEFAULT_STATE["seq_n_value"]),
        settings.get("seq_allow_arrow_keys", DEFAULT_STATE["seq_allow_arrow_keys"]),
        settings.get("seq_order_type", DEFAULT_STATE["seq_order_type"]),
        settings.get("seq_show_past", DEFAULT_STATE.get("seq_show_past", True)),
        settings.get("seq_indicate_ud", DEFAULT_STATE.get("seq_indicate_ud", True)),
        settings.get("seq_use_half_marker", DEFAULT_STATE.get("seq_use_half_marker", False)),
        settings.get("seq_tail_length", DEFAULT_STATE.get("seq_tail_length", 0)),
        settings.get("fui_show_union", DEFAULT_STATE.get("fui_show_union", True)),
        settings.get("fui_indicate_ud", DEFAULT_STATE.get("fui_indicate_ud", True)),
        settings.get("fui_show_new", DEFAULT_STATE.get("fui_show_new", True)),
        settings.get("fui_indicate_ud_new", DEFAULT_STATE.get("fui_indicate_ud_new", True)),
        settings.get("fui_connect_new", DEFAULT_STATE.get("fui_connect_new", True)),
        settings.get("shad_identify_k", DEFAULT_STATE.get("shad_identify_k", False)),
        settings.get("shad_k_value", DEFAULT_STATE.get("shad_k_value", 0)),
        settings.get("shad_indicator", DEFAULT_STATE.get("shad_indicator", "Square")),
        restore_data,
        True  # Mark as loaded
    )


# Auto-load color settings from localStorage on startup
@callback(
    Output('col-background', 'value', allow_duplicate=True),
    Output('col-text', 'value', allow_duplicate=True),
    Output('col-input-background', 'value', allow_duplicate=True),
    Output('seq-initial-color', 'value', allow_duplicate=True),
    Output('seq-show-past-color', 'value', allow_duplicate=True),
    Output('seq-indicate-ud-color', 'value', allow_duplicate=True),
    Output('seq-tail-color', 'value', allow_duplicate=True),
    Output('fui-show-union-color', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-color', 'value', allow_duplicate=True),
    Output('fui-show-new-color', 'value', allow_duplicate=True),
    Output('fui-indicate-ud-new-color', 'value', allow_duplicate=True),
    Output('shad-shade-color', 'value', allow_duplicate=True),
    Output('shad-indicate-color', 'value', allow_duplicate=True),
    Input('color-settings-local', 'modified_timestamp'),
    State('color-settings-local', 'data'),
    State('settings-loaded-flag', 'data'),
    prevent_initial_call='initial_duplicate'
)
def auto_load_color_settings(timestamp, local_settings, already_loaded):
    """Auto-load color settings from localStorage on page load."""
    # Only auto-load once on initial page load (when already_loaded is False)
    if already_loaded:
        raise PreventUpdate

    # If no saved settings, use defaults
    if not local_settings:
        raise PreventUpdate

    settings = local_settings

    return (
        settings.get("col_background", DEFAULT_STATE["col_background"]),
        settings.get("col_text", DEFAULT_STATE["col_text"]),
        settings.get("col_input_background", DEFAULT_STATE["col_input_background"]),
        settings.get("seq_initial_color", DEFAULT_STATE.get("seq_initial_color", "#BEBEBE")),
        settings.get("seq_show_past_color", DEFAULT_STATE["seq_show_past_color"]),
        settings.get("seq_indicate_ud_color", DEFAULT_STATE["seq_indicate_ud_color"]),
        settings.get("seq_tail_color", DEFAULT_STATE.get("seq_tail_color", "#FF8C00")),
        settings.get("fui_show_union_color", DEFAULT_STATE["fui_show_union_color"]),
        settings.get("fui_indicate_ud_color", DEFAULT_STATE["fui_indicate_ud_color"]),
        settings.get("fui_show_new_color", DEFAULT_STATE["fui_show_new_color"]),
        settings.get("fui_indicate_ud_new_color", DEFAULT_STATE["fui_indicate_ud_new_color"]),
        settings.get("shad_shade_color", DEFAULT_STATE.get("shad_shade_color", "#00FF00")),
        settings.get("shad_indicate_color", DEFAULT_STATE.get("shad_indicate_color", "#FF0000")),
    )


if __name__ == "__main__":
    app.run(debug=True)