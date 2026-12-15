"""The tree picture viewer: smooth zoom and pan, click a box to select a node.

The viewer is a small self-contained web page (tree_viewer/index.html) shown
as a Streamlit component. It loads nothing from the internet.
"""
from __future__ import annotations

import base64
from pathlib import Path

import streamlit.components.v1 as components

_viewer = components.declare_component(
    "jigyasa_tree_viewer", path=str(Path(__file__).parent / "tree_viewer"))


def tree_viewer(png: bytes, width: int, height: int, boxes: list[dict],
                selected: int | None, frame_height: int, key: str) -> int | None:
    """Show the picture and return the node the user last clicked, if any.

    boxes: one dict per node with node, x0, y0, x1, y1 (pixels from the top
    left of the picture) and tip (lines of text shown on hover).
    """
    value = _viewer(
        source="data:image/png;base64," + base64.b64encode(png).decode("ascii"),
        width=int(width), height_px=int(height), boxes=boxes, selected=selected,
        height=int(frame_height), key=key, default=None)
    if isinstance(value, dict) and value.get("node") is not None:
        return int(value["node"])
    return None
