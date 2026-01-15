"""
input_sequence.py

Pure input handling and validation for cube sequence visualization.

Responsibilities:
- Parse and validate user-facing sequence inputs (n, m-values, order type)
- Provide a Dash-agnostic API for sequence selection logic
- NO Dash, Plotly, or UI dependencies

This module intentionally contains no stateful logic.
"""

from typing import List


def validate_n(n: int) -> int:
    """Validate cube dimension n."""
    if not isinstance(n, int):
        raise TypeError("n must be an integer")
    if not (3 <= n <= 12):
        raise ValueError("n must be between 3 and 12")
    return n


def validate_order_type(order_type: str) -> str:
    """Validate and normalize order type string."""
    if not isinstance(order_type, str):
        raise TypeError("order_type must be a string")

    order_type = order_type.strip().lower()
    valid = {
        "lexicographic",
        "colex",
        "cube copies",
        "square copies",
        "4-cube copies",
    }
    if order_type not in valid:
        raise ValueError(f"Invalid order type: {order_type}")
    return order_type


def parse_m_values(m_str: str, n: int) -> List[int]:
    """Parse an m-values string into a list of integers."""
    validate_n(n)

    if not isinstance(m_str, str):
        raise TypeError("m_str must be a string")

    m_str = m_str.strip().lower()
    max_val = 2 ** n

    if m_str == "all":
        return list(range(1, max_val + 1))

    # MATLAB-style range: start:stop or start:step:stop
    if ":" in m_str and not m_str.startswith("["):
        parts = m_str.split(":")
        try:
            if len(parts) == 2:
                start, stop = int(parts[0]), int(parts[1])
                return [m for m in range(start, stop + 1) if 1 <= m <= max_val]
            if len(parts) == 3:
                start, step, stop = int(parts[0]), int(parts[1]), int(parts[2])
                return [m for m in range(start, stop + 1, step) if 1 <= m <= max_val]
        except Exception:
            pass

    # Try eval for array notation like [5,7,9] or single integers
    try:
        result = eval(m_str)
        if isinstance(result, int):
            result = [result]
        elif isinstance(result, range):
            result = list(result)
        result = [int(m) for m in result]
        result = [m for m in result if 1 <= m <= max_val]
        if result:
            return result
    except Exception:
        pass

    # Fallback: Comma-separated list
    try:
        values = [int(x.strip()) for x in m_str.split(",") if x.strip()]
        values = [m for m in values if 1 <= m <= max_val]
        if values:
            return values
    except Exception:
        pass

    return [1]
