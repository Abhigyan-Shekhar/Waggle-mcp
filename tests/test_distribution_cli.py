from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from waggle.server import (
    _build_parser,
    _run_setup,
    _write_antigravity,
    _write_claude_desktop,
    _write_codex,
    _write_cursor,
    _write_other,
)


@pytest.mark.parametrize(
    "args", [["--version"], ["--help"], ["setup", "--help"], ["ingest-github-event", "--help"], ["features"]]
)
def test_cli_information_works_without_importing_runtime_dependencies(tmp_path: Path, args: list[str]) -> None:
    # -S excludes installed third-party packages, so an eager runtime import fails immediately.
    source = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run(
        [sys.executable, "-S", "-m", "waggle.server", *args],
        env={**os.environ, "PYTHONPATH": str(source)},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "waggle-mcp" in result.stdout


def test_parser_accepts_explicit_serve_transport_override() -> None:
    parser = _build_parser()
    args = parser.parse_args(["serve", "--transport", "stdio"])

    assert args.command == "serve"
    assert args.transport == "stdio"


def test_list_api_keys_outputs_json_when_http_transport_is_configured(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "waggle.server", "list-api-keys", "--tenant-id", "local-default"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(repo / "src"), os.environ.get("PYTHONPATH", "")]),
            "WAGGLE_TRANSPORT": "http",
            "WAGGLE_BACKEND": "sqlite",
            "WAGGLE_DEMO_MODE": "true",
            "WAGGLE_MODEL": "deterministic",
            "WAGGLE_LOG_LEVEL": "INFO",
            "WAGGLE_DB_PATH": str(tmp_path / "memory.db"),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == []
    assert "waggle_startup" in result.stderr


@pytest.mark.parametrize("command_name", ["graph-studio", "open-studio"])
def test_parser_exposes_graph_studio_aliases(command_name: str) -> None:
    parser = _build_parser()
    args = parser.parse_args([command_name, "--port", "8787", "--no-open"])

    assert args.command == command_name
    assert args.port == 8787
    assert args.open is False


def test_distribution_commands_present_in_help(capsys):
    parser = _build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["--help"])

    output = capsys.readouterr().out

    for command in ("export", "push", "pull", "share"):
        assert command in output


@pytest.mark.parametrize(
    ("command", "expected_flags"),
    [
        (
            "export",
            [
                "--output",
                "--scope",
                "--project",
                "--session-id",
            ],
        ),
        (
            "push",
            [
                "--drive",
                "--folder-id",
                "--client-secret-path",
                "--token-path",
            ],
        ),
        (
            "pull",
            [
                "--folder-id",
                "--client-secret-path",
                "--token-path",
                "--merge-strategy",
            ],
        ),
        (
            "share",
            [
                "--folder-id",
                "--client-secret-path",
                "--token-path",
            ],
        ),
    ],
)
def test_distribution_command_help_contains_expected_flags(
    command: str,
    expected_flags: list[str],
    capsys,
):
    parser = _build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args([command, "--help"])

    output = capsys.readouterr().out

    for flag in expected_flags:
        assert flag in output, f"Expected flag {flag!r} missing from `{command} --help`"


def test_write_codex_config_uses_packaged_stdio_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    config_path = _write_codex(str(tmp_path / "memory.db"), "/tmp/fake-python")
    contents = config_path.read_text()

    assert 'command = "waggle-mcp"' in contents
    assert 'args = ["serve", "--transport", "stdio"]' in contents
    assert "WAGGLE_TRANSPORT" not in contents


@pytest.mark.parametrize(
    ("writer", "relative_path"),
    [
        (_write_claude_desktop, ".config/claude/claude_desktop_config.json"),
        (_write_cursor, ".cursor/mcp.json"),
        (_write_antigravity, ".gemini/antigravity/mcp_config.json"),
        (_write_other, "waggle-mcp-config.json"),
    ],
)
def test_json_client_writers_use_packaged_stdio_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    writer,
    relative_path: str,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr("waggle.server.sys.platform", "linux")

    config_path = writer(str(tmp_path / "memory.db"), "/tmp/fake-python")
    payload = json.loads(config_path.read_text())

    assert config_path == tmp_path / relative_path
    if relative_path == "waggle-mcp-config.json":
        assert payload["command"] == "waggle-mcp"
        assert payload["args"] == ["serve", "--transport", "stdio"]
        assert "WAGGLE_TRANSPORT" not in payload["env"]
    else:
        assert payload["mcpServers"]["waggle"]["command"] == "waggle-mcp"
        assert payload["mcpServers"]["waggle"]["args"] == ["serve", "--transport", "stdio"]
        assert "WAGGLE_TRANSPORT" not in payload["mcpServers"]["waggle"]["env"]


@pytest.mark.parametrize("contents", ['{"unfinished":', "[]", '{"mcpServers": []}'])
def test_setup_preserves_invalid_client_settings(tmp_path, monkeypatch, capsys, contents):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config_file = tmp_path / ".cursor" / "mcp.json"
    config_file.parent.mkdir()
    config_file.write_text(contents, encoding="utf-8")
    args = _build_parser().parse_args(["setup", "--yes", "--clients", "cursor", "--no-run-doctor"])
    assert _run_setup(args) == 1
    assert str(config_file) in capsys.readouterr().out
    assert config_file.read_text(encoding="utf-8") == contents


def test_codex_setup_keeps_other_servers_model_and_escapes_values(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir()
    config_file.write_text('[mcp_servers.other.env]\nWAGGLE_MODEL = "other-model"\n', encoding="utf-8")
    args = _build_parser().parse_args(
        [
            "setup",
            "--yes",
            "--clients",
            "codex",
            "--model",
            'custom"model',
            "--db",
            str(tmp_path / 'my "db"'),
            "--no-run-doctor",
            "--no-project-instructions",
            "--hooks",
            "none",
        ]
    )
    assert _run_setup(args) == 0
    assert _run_setup(args) == 0
    servers = tomllib.loads(config_file.read_text(encoding="utf-8"))["mcp_servers"]
    assert servers["other"]["env"]["WAGGLE_MODEL"] == "other-model"
    assert servers["waggle"]["env"]["WAGGLE_MODEL"] == args.model
    assert servers["waggle"]["env"]["WAGGLE_DB_PATH"] == str(Path(args.db).resolve())


def test_claude_desktop_uses_windows_appdata(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setattr("sys.platform", "win32")
    path = _write_claude_desktop(str(tmp_path / "memory.db"), "/tmp/fake-python")
    assert path == tmp_path / "Roaming" / "Claude" / "claude_desktop_config.json"


def test_desktop_config_can_launch_without_shell_path(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    bin_dir = tmp_path / "env with spaces"
    bin_dir.mkdir()
    launcher = bin_dir / ("waggle-mcp.exe" if os.name == "nt" else "waggle-mcp")
    launcher.touch(mode=0o700)
    path = _write_cursor(str(tmp_path / "memory.db"), str(bin_dir / "python"))
    assert json.loads(path.read_text())["mcpServers"]["waggle"]["command"] == str(launcher)


def test_setup_preserves_non_utf8_project_instructions(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    instructions = tmp_path / "AGENTS.md"
    contents = b"Instructions: caf\xe9\n"
    instructions.write_bytes(contents)
    args = _build_parser().parse_args(["setup", "--yes", "--clients", "codex", "--no-run-doctor"])

    assert _run_setup(args) == 1
    output = capsys.readouterr().out
    assert str(instructions) in output and "UTF-8" in output
    assert instructions.read_bytes() == contents
    assert not (tmp_path / ".codex").exists()


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_first_run_auto_setup_uses_client_directory_or_manual_snippet(tmp_path, monkeypatch, platform):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    monkeypatch.chdir(tmp_path)
    args = _build_parser().parse_args(["setup", "--yes", "--db", str(tmp_path / "memory.db"), "--no-run-doctor"])
    assert _run_setup(args) == 0
    assert (tmp_path / "waggle-mcp-config.json").is_file()
    assert not (tmp_path / ".codex").exists()
    assert not (tmp_path / ".claude").exists()
    assert not (tmp_path / "AGENTS.md").exists()
    (tmp_path / ".cursor").mkdir()
    assert _run_setup(args) == 0
    assert (tmp_path / ".cursor" / "mcp.json").is_file()
