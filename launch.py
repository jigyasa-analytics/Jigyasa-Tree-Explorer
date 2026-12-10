"""Start the jigyasa_tree app with one click.

Double-click "Start jigyasa_tree.py" (Windows) or "Start jigyasa_tree.command"
(Mac); they run this file. It can also be run directly:  python launch.py

The first time, it creates a private Python environment in the .venv folder
and installs what the app needs (this needs the internet and takes a few
minutes). After that it starts straight away and opens the app in the browser.

Uses only Python's standard library, so it runs before anything is installed.
"""
from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
MARKER = VENV / "jigyasa_installed.txt"
WINDOWS = os.name == "nt"
PYTHON = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")


def say(text: str = "") -> None:
    print(text, flush=True)


def fail(text: str) -> None:
    say()
    say("PROBLEM: " + text)
    say("See the README (section \"Start with one click\") for help.")
    sys.exit(1)


def find_library_file() -> Path | None:
    """The jigyasa_tree .whl file, next to this folder or one level up."""
    # The app folder's own file comes first; the folder above is only a fallback.
    found = sorted(HERE.glob("jigyasa_tree-*.whl")) or sorted(HERE.parent.glob("jigyasa_tree-*.whl"))
    return found[-1] if found else None


def started_from_temporary_folder() -> bool:
    """True when the app runs from a temporary copy, e.g. opened inside the zip.

    Windows copies files opened inside a zip to a temporary folder that is
    emptied later, so the setup would have to be repeated every time.
    """
    path = str(HERE).replace("\\", "/").lower()
    return ("/appdata/local/temp/" in path or "/temp1_" in path or ".zip/" in path)


def setup_reason(state: str) -> str | None:
    """Why the setup has to run, or None when everything is already installed."""
    if not PYTHON.exists():
        return f"First start in this folder ({HERE}): setting up."
    if not MARKER.exists():
        return "The previous setup did not finish (the window may have been closed early): " \
               "finishing it now."
    if MARKER.read_text().strip() != state:
        return "The app's requirements or the library file have changed: updating."
    return None


def install_state(wheel: Path | None) -> str:
    """Changes when requirements.txt or the library file changes, so updates reinstall."""
    text = (HERE / "requirements.txt").read_bytes()
    # The file's contents, not only its name: a new build can keep the same name.
    text += (wheel.read_bytes() if wheel else b"")
    return hashlib.sha256(text).hexdigest()


def run(args: list, what: str) -> None:
    say(f"  {what}...")
    if subprocess.call([str(a) for a in args], cwd=HERE) != 0:
        fail(f"{what} did not work. Check the internet connection and try again.")


def library_installed() -> bool:
    code = ("import importlib.metadata as m, sys; "
            "from packaging.version import Version; "
            "sys.exit(0 if Version(m.version('jigyasa_tree')) >= Version('0.1.4') else 1)")
    return subprocess.call([str(PYTHON), "-c", code], cwd=HERE,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0


def set_up() -> None:
    if sys.version_info < (3, 10):
        fail(f"Python 3.10 or newer is needed; this is Python {sys.version.split()[0]}. "
             "Install a newer Python from python.org.")
    if started_from_temporary_folder():
        fail("The app is being started from inside the zip file or a temporary folder, so it "
             "would have to set itself up again every time. Right-click the zip file, choose "
             "Extract All, put the folder somewhere permanent (for example Documents) and "
             "start it from there.")
    wheel = find_library_file()
    state = install_state(wheel)
    reason = setup_reason(state)
    if reason is None:
        say(f"Already set up in {HERE}. Starting the app (no internet needed).")
        return

    say(reason)
    say("This takes a few minutes and needs the internet (unless a wheelhouse folder with "
        "the packages is included). It happens only once per folder.")
    if not PYTHON.exists():
        say("  Creating the app's own Python environment (.venv)...")
        try:
            venv.create(VENV, with_pip=True)
        except Exception as exc:  # e.g. Linux without the python3-venv package
            fail(f"Could not create the Python environment: {exc}")
    pip = [PYTHON, "-m", "pip", "install", "--disable-pip-version-check"]
    wheelhouse = HERE / "wheelhouse"
    if wheelhouse.is_dir():
        # No internet: install only from the packages downloaded into this folder.
        say("  Installing from the wheelhouse folder (no internet needed).")
        pip += ["--no-index", "--find-links", wheelhouse]
    if wheel:
        run(pip + [wheel], f"Installing the jigyasa_tree library ({wheel.name})")
        # pip skips a file whose version is already installed; make sure this exact
        # build is the one in use (it may replace an earlier build of the same version).
        run(pip + ["--force-reinstall", "--no-deps", wheel], "Making sure this build of the library is used")
    run(pip + ["-r", HERE / "requirements.txt"], "Installing the app's other packages")
    if not library_installed():
        fail("The jigyasa_tree library (0.1.4 or newer) is not installed. Put the file "
             "jigyasa_tree-0.1.4-py3-none-any.whl in the app folder (or the folder above it) "
             "and start again.")
    try:
        MARKER.write_text(state)
    except OSError as exc:
        say(f"  Warning: could not record that the setup is complete ({exc}). The next start "
            "will check the installation again.")
    say("  Done. Next time the app starts in a few seconds, without the internet.")


def free_port(start: int = 8501) -> int:
    for port in range(start, start + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    fail("No free port found between 8501 and 8530.")
    return start


def wait_until_up(url: str, process: subprocess.Popen, seconds: int = 90) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=2) as reply:
                if reply.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


def main() -> None:
    os.chdir(HERE)
    say("jigyasa_tree")
    say("============")
    set_up()
    port = free_port()
    url = f"http://localhost:{port}"
    say(f"Starting the app at {url} ...")
    # headless: no first-run e-mail question in this window; the browser is
    # opened below instead. Usage statistics stay off (also set in config.toml).
    process = subprocess.Popen(
        [str(PYTHON), "-m", "streamlit", "run", "app.py", "--server.headless", "true",
         "--server.port", str(port), "--browser.gatherUsageStats", "false"], cwd=HERE)
    try:
        if not wait_until_up(url, process):
            if process.poll() is None:
                process.terminate()
            fail("The app did not start. The messages above say why.")
        if os.environ.get("JIGYASA_NO_BROWSER") != "1":
            webbrowser.open(url)
        say()
        say(f"The app is running at {url} (opened in your browser).")
        say("Keep this window open while you use the app. To stop the app, close this window "
            "or press Ctrl+C.")
        process.wait()
    except KeyboardInterrupt:
        say("Stopping the app...")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


if __name__ == "__main__":
    main()
