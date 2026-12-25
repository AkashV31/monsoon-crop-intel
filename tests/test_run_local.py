"""Local start script behind run.bat: port choice and the check for missing files. Starts no server."""

from __future__ import annotations

import importlib.util
import socket

from common.config import PROJECT_ROOT

spec = importlib.util.spec_from_file_location("run_local", PROJECT_ROOT / "scripts" / "run_local.py")
run_local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_local)


def test_free_port_skips_a_port_in_use():
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        assert taken < run_local.free_port(taken) <= taken + 49


def test_missing_data_is_named_with_the_step_that_builds_it(monkeypatch):
    monkeypatch.setattr(run_local, "path", lambda _: PROJECT_ROOT / "data" / "not_there.duckdb")
    message = "\n".join(run_local.missing_files())
    assert "not_there.duckdb" in message and "pipeline" in message
