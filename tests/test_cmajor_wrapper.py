from __future__ import annotations

import subprocess

import pytest

from scripts import sogitech_cmajor


def test_missing_cmajor_returns_clear_error(monkeypatch, capsys):
    monkeypatch.setattr(sogitech_cmajor, "resolve_cmaj", lambda executable: None)
    code = sogitech_cmajor.main(["test"])
    captured = capsys.readouterr()
    assert code == 2
    assert "No installation was attempted" in captured.err


def test_test_command_invokes_cmajor_test(monkeypatch, tmp_path):
    (tmp_path / "cmajor/tests").mkdir(parents=True)
    (tmp_path / sogitech_cmajor.TEST_FILE).write_text("test fixture")
    calls = []

    def fake_run(arguments, *, repo_root, executable):
        calls.append((list(arguments), repo_root, executable))
        return subprocess.CompletedProcess(arguments, 0, "tests passed\n", "")

    monkeypatch.setattr(sogitech_cmajor, "run_cmajor", fake_run)
    assert sogitech_cmajor.main(["--repo-root", str(tmp_path), "test"]) == 0
    assert calls == [(["test", sogitech_cmajor.TEST_FILE], tmp_path.resolve(), "cmaj")]


def test_play_selects_requested_manifest(monkeypatch, tmp_path):
    manifest = tmp_path / sogitech_cmajor.PATCHES["codec"]
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    calls = []

    def fake_run(arguments, *, repo_root, executable):
        calls.append(list(arguments))
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr(sogitech_cmajor, "run_cmajor", fake_run)
    assert sogitech_cmajor.main(
        ["--repo-root", str(tmp_path), "play", "codec"]
    ) == 0
    assert calls == [["play", sogitech_cmajor.PATCHES["codec"]]]


def test_nonzero_cmajor_status_is_preserved(monkeypatch, tmp_path):
    (tmp_path / sogitech_cmajor.TEST_FILE).parent.mkdir(parents=True)
    (tmp_path / sogitech_cmajor.TEST_FILE).write_text("test fixture")

    def fake_run(arguments, *, repo_root, executable):
        return subprocess.CompletedProcess(arguments, 7, "", "compile failed")

    monkeypatch.setattr(sogitech_cmajor, "run_cmajor", fake_run)
    assert sogitech_cmajor.main(["--repo-root", str(tmp_path), "test"]) == 7


def test_python_api_captures_output(monkeypatch):
    monkeypatch.setattr(sogitech_cmajor, "resolve_cmaj", lambda executable: "/usr/bin/cmaj")
    seen = {}

    def fake_subprocess_run(command, **kwargs):
        seen["command"] = command
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(command, 0, "Cmajor 1.x\n", "")

    monkeypatch.setattr(sogitech_cmajor.subprocess, "run", fake_subprocess_run)
    result = sogitech_cmajor.run_cmajor(["--version"], executable="cmaj")
    assert result.stdout == "Cmajor 1.x\n"
    assert seen["command"] == ["/usr/bin/cmaj", "--version"]
    assert seen["kwargs"]["capture_output"] is False
    assert seen["kwargs"]["stdout"] is subprocess.PIPE
    assert seen["kwargs"]["stderr"] is subprocess.PIPE
