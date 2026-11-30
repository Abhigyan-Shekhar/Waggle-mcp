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
    "args", [["--version"], ["--help"], ["setup", "--help"], ["telemetry", "--help"], ["features"]]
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


def test_parser_accepts_claude_self_host_options() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "claude-self-host",
            "--tenant-id",
            "workspace-a",
            "--db-path",
            "/tmp/waggle.db",
            "--host",
            "127.0.0.1",
            "--port",
            "18080",
            "--tunnel-url",
            "https://waggle.example.test",
            "--create-key",
            "--key-name",
            "claude-test",
            "--scopes",
            "graph:read",
            "--tunnel-provider",
            "cloudflare",
        ]
    )

    assert args.command == "claude-self-host"
    assert args.tenant_id == "workspace-a"
    assert args.db_path == "/tmp/waggle.db"
    assert args.host == "127.0.0.1"
    assert args.port == 18080
    assert args.tunnel_url == "https://waggle.example.test"
    assert args.create_key is True
    assert args.key_name == "claude-test"
    assert args.scopes == "graph:read"
    assert args.tunnel_provider == "cloudflare"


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
    bin_dir = tmp_path / "env with spaces"
    bin_dir.mkdir()
    launcher = bin_dir / ("waggle-mcp.exe" if os.name == "nt" else "waggle-mcp")
    launcher.touch(mode=0o700)
    path = _write_cursor(str(tmp_path / "memory.db"), str(bin_dir / "python"))
    assert json.loads(path.read_text())["mcpServers"]["waggle"]["command"] == str(launcher)


def test_first_run_auto_setup_uses_client_directory_or_manual_snippet(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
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
