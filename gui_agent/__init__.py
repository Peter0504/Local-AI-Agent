"""Private, fully-local desktop GUI agent."""
from .dpi import ensure_dpi_awareness

# Must run before pyautogui / mss / uiautomation are imported anywhere (see dpi.py).
ensure_dpi_awareness()

__version__ = "0.1.0"
