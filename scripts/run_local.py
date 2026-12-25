"""Start the API and the dashboard together, then open the browser: ``python scripts/run_local.py``.

``run.bat`` calls this on Windows. Both programs listen on this computer only and need no internet, except for the
"Ask the data" page. If a port is taken by another program, the next free one is used. Ctrl+C or closing the window
stops both.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # so "common" is found no matter where this is started from

from common.config import get_settings, path  # noqa: E402

START_TIMEOUT_S = 120   # the first start after a reboot is slow: Python loads several hundred MB of libraries


def missing_files() -> list[str]:
    """What still has to be built before the app can start, as messages with the command to run."""
    settings = get_settings()
    model = ROOT / settings["modeling"]["artifacts_dir"] / settings["serving"]["yield_model"]
    steps = {path("warehouse"): "the warehouse: run the ingestion and the pipeline",
             model: "the trained model: run Phase 3 and Phase 4"}
    return [f"Missing {file.relative_to(ROOT)} ({step})" for file, step in steps.items() if not file.exists()]


def free_port(preferred: int) -> int:
    """The preferred port, or the next one that nothing is listening on."""
    for port in range(preferred, preferred + 50):
        # Connecting is the reliable test: on Windows a second program can sometimes bind a port already in use.
        with socket.socket() as probe:
            probe.settimeout(0.3)
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError(f"No free port between {preferred} and {preferred + 49}.")


def wait_until_up(url: str, process: subprocess.Popen, name: str) -> None:
    """Wait for ``url`` to answer; stop early if the program behind it has ended."""
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"The {name} stopped while starting. The reason is printed above.")
        try:
            with urllib.request.urlopen(url, timeout=3):
                return
        except (urllib.error.URLError, OSError):   # not listening yet
            time.sleep(0.5)
    raise RuntimeError(f"The {name} did not answer within {START_TIMEOUT_S} s.")


def main() -> int:
    """Start both programs and keep running until one ends or the user stops them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()

    if missing := missing_files():
        print("\n".join(missing), "\nThe commands are in docs/HOW_TO_RUN.md.", sep="\n")
        return 1

    running: list[subprocess.Popen] = []
    try:
        api_port, page_port = free_port(8000), free_port(8501)
        env = {**os.environ, "API_URL": f"http://127.0.0.1:{api_port}"}
        print("Starting the API (loading the model)...", flush=True)
        running.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.api:app", "--port", str(api_port), "--log-level", "warning"],
            cwd=ROOT, env=env))
        wait_until_up(f"http://127.0.0.1:{api_port}/health", running[0], "API")

        print("Starting the dashboard...", flush=True)
        running.append(subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app/dashboard.py", "--server.port", str(page_port),
             "--server.address", "127.0.0.1", "--server.headless", "true", "--browser.gatherUsageStats", "false"],
            cwd=ROOT, env=env))
        wait_until_up(f"http://127.0.0.1:{page_port}/_stcore/health", running[1], "dashboard")

        page = f"http://127.0.0.1:{page_port}"
        print(f"\n  Dashboard: {page}\n  API:       http://127.0.0.1:{api_port}/docs\n\n"
              "  Keep this window open. Close it, or press Ctrl+C, to stop the app.\n", flush=True)
        if not args.no_browser:
            webbrowser.open(page)
        while all(p.poll() is None for p in running):
            time.sleep(1)
        print("One of the two programs stopped, so the app is closing. The reason is printed above.")
        return 1
    except RuntimeError as e:
        print(f"\n{e}")
        return 1
    except KeyboardInterrupt:
        print("\nStopping...")
        return 0
    finally:
        for p in running:
            p.terminate()


if __name__ == "__main__":
    sys.exit(main())
