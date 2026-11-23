"""
Self-contained modern minimalist deepfake detection UI widget.
Callable inside Jupyter notebook or Flask template.
Zero emojis, clean glassmorphism dark canvas, Inter font, monospace telemetry.
"""

import os
from pathlib import Path

def get_widget_html() -> str:
    """Return self-contained HTML/CSS/JS string for the deepfake detection widget."""
    widget_file = Path(__file__).parent / "templates" / "modern_widget.html"
    if widget_file.exists():
        return widget_file.read_text(encoding="utf-8")
    raise FileNotFoundError(f"Widget template not found at {widget_file}")

def display_detection_widget():
    """Display widget directly in Jupyter Notebook cell via IPython.display.HTML."""
    from IPython.display import HTML, display
    html_content = get_widget_html()
    return display(HTML(html_content))

if __name__ == "__main__":
    print("Widget HTML length:", len(get_widget_html()), "bytes")
