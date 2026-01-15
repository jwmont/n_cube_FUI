"""
defaults.py

Canonical default configuration for the cube sequence visualization app.

This module is the single source of truth for default values used by app.py.
It replaces any use of orig_app_defaults.py, which exists only as a refactoring
reference and must not be imported by the running application.
"""

DEFAULT_STATE = {
    # Sequence / navigation defaults
    "seq_n_value": 6,
    "seq_m_values": "1:64",
    "seq_order_type": "square rectangles",
    "seq_marker_size": 30,
    "seq_allow_arrow_keys": True,
    "show_cube_copies": True,

    # Sequence Sets
    "seq_show_past": True,
    "seq_indicate_ud": True,
    "seq_use_half_marker": True,
    "seq_tail_length": 0,
    "seq_initial_color": "#BEBEBE",
    "seq_tail_color": "#FF8C00",

    # Filter / Ideal (FUI)
    "fui_show_union": True,
    "fui_indicate_ud": True,
    "fui_show_new": True,
    "fui_indicate_ud_new": True,
    "fui_connect_new": True,

    # Shade / Shadow (reserved for future use)
    "shad_identify_k": False,
    "shad_k_value": 0,
    "shad_indicator": "Square",
    "shad_shade_shadow": False,
    "shad_indicate": False,

    # Colors / theme
    "col_background": "#3C4B68",
    "col_text": "#f5fba2",
    "col_input_background": "#3c4b68",
    "seq_show_past_color": "#f6ff7a",
    "seq_indicate_ud_color": "#9900ff",
    "fui_show_union_color": "#000000",
    "fui_indicate_ud_color": "#00fffb",
    "fui_show_new_color": "#5cff5c",
    "fui_indicate_ud_new_color": "#ff5757",
    "shad_shade_color": "#00FF00",
    "shad_indicate_color": "#FF0000",
}
