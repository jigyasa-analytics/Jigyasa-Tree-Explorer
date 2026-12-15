"""Double-click this file to start the jigyasa_tree app (Windows).

Python 3.10 or newer must be installed from python.org; it opens .py files
with a double-click. The first start sets everything up (needs the internet,
a few minutes). On a Mac, double-click "Start jigyasa_tree.command" instead.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import launch
    launch.main()
except SystemExit as stop:
    if stop.code not in (0, None):
        input("\nPress Enter to close this window.")
except Exception as exc:  # show the problem instead of closing the window
    print(f"\nPROBLEM: {exc}")
    input("\nPress Enter to close this window.")
