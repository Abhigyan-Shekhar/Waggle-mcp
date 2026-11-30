from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tempfile
import threading
import tomllib
import webbrowser
from datetime import timedelta
from pathlib import Path
from typing import Any

import uvicorn

from waggle import __version__, telemetry
from waggle.abhi import (
    DEFAULT_ABHI_MERGE_STRATEGY,
    build_abhi_document,
    load_abhi_document,
)
from waggle.bootstrap import DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_FILES, bootstrap_repository
from waggle.config import DEFAULT_DB_PATH, AppConfig, resolve_default_db_path
from waggle.embeddings import EmbeddingModel
from waggle.entrypoints.cli import _FEATURES_GUIDE
from waggle.entrypoints.cli import _build_parser as _build_parser
from waggle.entrypoints.cli import main as main
from waggle.entrypoints.serve import configure_startup_logging, print_startup_banner
from waggle.entrypoints.serve import run_stdio as run_stdio
from waggle.errors import ValidationFailure, WaggleError
from waggle.graph import MemoryGraph
from waggle.models import TranscriptIngestionInput, utc_now

# Import utilities from server package
from .mcp import AUTOMATIC_MEMORY_RULE_TEXT, WaggleServer
from .routes import create_http_application
from .utils import (
    _assert_export_safe,
    _build_backend,
    _c,
    _default_graph,
    _default_stdio_command,
    _emit_cli_error,
    _fail,
    _ok,
    _parse_api_key_scopes,
    _python_exe,
    _resolve_drive_token_path,
    _resolve_passphrase,
    _serialize_api_key_record,
    _serialize_audit_event,
    _serialize_retention_policy,
    _serialize_retention_run,
)

# Optional drive_sync imports
try:
    from waggle.drive_sync import (
        download_drive_file,
        ensure_drive_credentials,
        merge_downloaded_abhi,
        push_file_to_drive,
        resolve_drive_file_id,
        share_drive_file,
    )
except Exception:
    download_drive_file = None
    ensure_drive_credentials = None
    merge_downloaded_abhi = None
    push_file_to_drive = None
    resolve_drive_file_id = None
    share_drive_file = None

from .drive import _require_drive_sync

LOGGER = logging.getLogger(__name__)

_KNOWN_CONFIG_PATHS: list[tuple[str, str]] = [
    ("Claude Desktop (macOS/Linux)", "~/.config/claude/claude_desktop_config.json"),
    ("Claude Desktop (macOS alt)", "~/Library/Application Support/Claude/claude_desktop_config.json"),
    ("Claude Desktop (Windows)", "%APPDATA%\\Claude\\claude_desktop_config.json"),
    ("Cursor (macOS/Linux)", "~/.cursor/mcp.json"),
    ("Cursor (Windows)", "%APPDATA%\\Cursor\\User\\mcp.json"),
    ("Antigravity AI agent (macOS/Linux)", "~/.gemini/antigravity/mcp_config.json"),
    ("Antigravity AI agent (Windows)", "%USERPROFILE%\\.gemini\\antigravity\\mcp_config.json"),
    ("VS Code extension (Windows)", "%APPDATA%\\Antigravity\\User\\mcp.json"),
    ("Gemini CLI", "~/.gemini/settings.json"),
    ("VS Code workspace", ".vscode/mcp.json"),
    ("Codex", "~/.codex/config.toml"),
]

_DOCTOR_KNOWN_GOTCHAS = """\
Known API gotchas (from the Waggle field error log):
  • observe_conversation requires fields 'user_message' and 'assistant_response'.
    Do NOT use 'user_text' / 'assistant_text' — those will be rejected.
  • get_topics does not support scope filtering. Passing 'project' etc. used to
    cause "additional properties" errors. It now accepts (and ignores) scope fields.
  • Use the official 'mcp' Python package for stdio clients, not hand-rolled JSON-RPC.
    Install: pip install mcp
    Use:     from mcp import ClientSession, StdioServerParameters
             from mcp.client.stdio import stdio_client
  • On Windows, stdio framing requires the official mcp client; raw subprocess I/O
    with manual \\n line endings will produce garbled or dropped messages.
  • Set WAGGLE_MODEL=deterministic for offline/offline-first environments.
    The default (all-MiniLM-L6-v2) downloads ~420 MB on first run and will
    block store_node indefinitely if no network is available.
"""

_ABHI_IMPORT_STRATEGIES = (
    "skip-existing",
    "overwrite",
    "branch",
)


def _run_graph_editor_command(config: AppConfig, args: argparse.Namespace) -> int:
    host = str(getattr(args, "host", "") or config.http_host or "127.0.0.1")
    port = int(getattr(args, "port", 8686) or 8686)
    should_open = bool(getattr(args, "open", True))
    mode = str(getattr(args, "command", "edit-graph")).strip().lower()
    page_mode = "view" if mode == "view-graph" else "edit"

    config.transport = "http"
    config.http_host = host
    config.http_port = port
    app_server = WaggleServer(config=config)
    http_app = create_http_application(app_server, config)
    url = f"http://{host}:{port}/graph?mode={page_mode}"

    print(f"Launching Waggle Graph Studio at {url}")
    print("Use Ctrl+C in this terminal to stop the editor server.")

    if should_open:

        def _open_browser() -> None:
            try:
                webbrowser.open(url)
            except Exception as exc:  # pragma: no cover
                LOGGER.warning("graph_editor_open_failed", extra={"error": str(exc), "url": url})

        timer = threading.Timer(0.4, _open_browser)
        timer.daemon = True
        timer.start()

    uvicorn.run(http_app, host=host, port=port, log_level=config.log_level.lower())
    return 0


def _run_claude_self_host_guide(args: argparse.Namespace) -> int:
    tenant_id = str(getattr(args, "tenant_id", "local-default") or "local-default").strip()
    db_path = str(Path(str(getattr(args, "db_path", "") or resolve_default_db_path())).expanduser())
    host = str(getattr(args, "host", "127.0.0.1") or "127.0.0.1").strip()
    port = int(getattr(args, "port", 8080) or 8080)
    key_name = str(getattr(args, "key_name", "claude-self-hosted") or "claude-self-hosted").strip()
    _parse_api_key_scopes(str(getattr(args, "scopes", "graph:read,graph:write") or "graph:read,graph:write"))
    if bool(getattr(args, "create_key", False)):
        print("`--create-key` is deprecated for this guide; use the create-api-key command below.")
        print()

    print("Waggle Claude self-hosting")
    print()
    print("1. Create an API key")
    print()
    print("```bash")
    print("WAGGLE_BACKEND=sqlite \\")
    print(f"WAGGLE_DEFAULT_TENANT_ID={tenant_id} \\")
    print(f"WAGGLE_DB_PATH={db_path} \\")
    print("waggle-mcp create-api-key \\")
    print(f"  --tenant-id {tenant_id} \\")
    print(f"  --name {key_name} \\")
    print("  --scopes graph:read,graph:write")
    print("```")
    print()
    print("2. Start the local HTTP server")
    print()
    print("```bash")
    print("WAGGLE_TRANSPORT=http \\")
    print("WAGGLE_BACKEND=sqlite \\")
    print(f"WAGGLE_DEFAULT_TENANT_ID={tenant_id} \\")
    print(f"WAGGLE_DB_PATH={db_path} \\")
    print(f"WAGGLE_HTTP_HOST={host} \\")
    print(f"WAGGLE_HTTP_PORT={port} \\")
    print("WAGGLE_API_KEY_ENVIRONMENT=local \\")
    print("waggle-mcp serve --transport http")
    print("```")
    print()
    print("3. Health checks")
    print()
    print("```bash")
    print("curl http://<local-host>:<port>/health/live")
    print("curl http://<local-host>:<port>/health/ready")
    print("```")
    print()
    print("4. Tunnel routes")
    print()
    print("```text")
    print("https://<user-owned-tunnel-domain>/mcp -> http://<local-host>:<port>/mcp")
    print("https://<user-owned-tunnel-domain>/health/live -> http://<local-host>:<port>/health/live")
    print("https://<user-owned-tunnel-domain>/health/ready -> http://<local-host>:<port>/health/ready")
    print("```")
    print()
    print("Docs: docs/claude-self-hosted-connector.md")
    return 0


def _normalize_pull_strategy_args(
    args: argparse.Namespace,
) -> argparse.Namespace:
    """Normalize current and legacy strategy arguments for Drive pull."""
    if getattr(args, "command", "") != "pull":
        return args

    raw_merge_strategy = getattr(args, "merge_strategy", None)
    explicit_import_strategy = getattr(args, "import_strategy", None)

    if raw_merge_strategy in _ABHI_IMPORT_STRATEGIES:
        if explicit_import_strategy is None:
            args.import_strategy = raw_merge_strategy

        args.merge_strategy = DEFAULT_ABHI_MERGE_STRATEGY
    else:
        args.merge_strategy = raw_merge_strategy or DEFAULT_ABHI_MERGE_STRATEGY
        if explicit_import_strategy is None:
            args.import_strategy = "skip-existing"

    return args


def _run_admin_command(config: AppConfig, args: argparse.Namespace) -> int:
    _CLI_COMMAND_ALIASES: dict[str, str] = {
        "commit": "export",
        "fsck": "validate",
        "show": "inspect",
        "grep": "query",
    }
    if args.command in _CLI_COMMAND_ALIASES:
        args.command = _CLI_COMMAND_ALIASES[args.command]
    if args.command == "doctor":
        return _run_doctor_command(config, args)
    backend = _build_backend(config)
    if args.command == "create-tenant":
        tenant = backend.ensure_tenant(args.tenant_id, args.name)
        print(json.dumps(tenant.model_dump(), indent=2))
        return 0
    if args.command == "create-api-key":
        expires_in_days = int(getattr(args, "expires_in_days", 0) or 0)
        expires_at = utc_now() + timedelta(days=expires_in_days) if expires_in_days > 0 else None
        tenant_backend = backend.for_tenant(args.tenant_id)
        created = tenant_backend.create_api_key(
            args.tenant_id,
            args.name,
            expires_at=expires_at,
            created_by=str(getattr(args, "created_by", "") or "").strip(),
            scopes=_parse_api_key_scopes(getattr(args, "scopes", "")) or None,
        )
        tenant_backend.emit_audit_event(
            event_type="api_key.created",
            actor_type="admin",
            actor_id=str(getattr(args, "created_by", "") or "").strip() or "local-cli",
            resource_type="api_key",
            resource_id=created.record.api_key_id,
            action="create",
            metadata={
                "name": created.record.name,
                "prefix": created.record.prefix,
                "expires_at": created.record.expires_at.isoformat() if created.record.expires_at else None,
                "scopes": created.record.scopes,
            },
        )
        print(json.dumps({"created": True}, indent=2))
        return 0
    if args.command == "list-api-keys":
        print(
            json.dumps(
                [_serialize_api_key_record(record) for record in backend.list_api_keys(args.tenant_id)], indent=2
            )
        )
        return 0
    if args.command == "revoke-api-key":
        tenant_backend = backend.for_tenant(getattr(args, "tenant_id", "") or config.default_tenant_id)
        tenant_backend.revoke_api_key(args.api_key_id)
        tenant_backend.emit_audit_event(
            event_type="api_key.revoked",
            actor_type="admin",
            actor_id="local-cli",
            resource_type="api_key",
            resource_id=args.api_key_id,
            action="revoke",
        )
        print(json.dumps({"revoked": True}))
        return 0
    if args.command in {
        "retention-status",
        "set-retention",
        "prune-retention",
        "list-retention-runs",
        "list-audit-events",
    }:
        retention_backend = backend.for_tenant(getattr(args, "tenant_id", "") or config.default_tenant_id)
        policy_kwargs = {
            "default_enabled": config.retention_enabled,
            "default_retention_days": config.retention_days,
            "default_prune_interval_hours": config.retention_prune_interval_hours,
        }
        if args.command == "retention-status":
            policy = retention_backend.get_retention_policy(**policy_kwargs)
            payload = _serialize_retention_policy(policy)
            payload["recent_runs"] = [
                _serialize_retention_run(run) for run in retention_backend.list_retention_runs(limit=5)
            ]
            print(json.dumps(payload, indent=2))
            return 0
        if args.command == "set-retention":
            policy = retention_backend.update_retention_policy(
                enabled=getattr(args, "enabled", None),
                retention_days=getattr(args, "days", None),
                prune_interval_hours=getattr(args, "interval_hours", None),
                **policy_kwargs,
            )
            retention_backend.emit_audit_event(
                event_type="retention.policy.updated",
                actor_type="admin",
                actor_id="local-cli",
                resource_type="retention_policy",
                resource_id=policy.tenant_id,
                action="update",
                metadata={
                    "enabled": policy.enabled,
                    "retention_days": policy.retention_days,
                    "prune_interval_hours": policy.prune_interval_hours,
                },
            )
            print(json.dumps(_serialize_retention_policy(policy), indent=2))
            return 0
        if args.command == "prune-retention":
            run = retention_backend.prune_retention(
                batch_size=getattr(args, "batch_size", 1000),
                **policy_kwargs,
            )
            payload = _serialize_retention_run(run)
            payload["policy"] = _serialize_retention_policy(retention_backend.get_retention_policy(**policy_kwargs))
            print(json.dumps(payload, indent=2))
            return 0
        if args.command == "list-audit-events":
            events = retention_backend.list_audit_events(
                limit=getattr(args, "limit", 100),
                event_type=getattr(args, "event_type", ""),
                actor_id=getattr(args, "actor_id", ""),
                resource_id=getattr(args, "resource_id", ""),
                resource_type=getattr(args, "resource_type", ""),
                status=getattr(args, "status", ""),
            )
            print(json.dumps([_serialize_audit_event(event) for event in events], indent=2))
            return 0
        runs = retention_backend.list_retention_runs(limit=getattr(args, "limit", 20))
        print(json.dumps([_serialize_retention_run(run) for run in runs], indent=2))
        return 0
    if args.command == "migrate-sqlite":
        if config.backend != "neo4j":
            raise ValidationFailure("migrate-sqlite requires WAGGLE_BACKEND=neo4j for the target environment.")
        source = MemoryGraph(
            args.db_path,
            EmbeddingModel(
                config.model_name,
                embedding_backend=config.embedding_backend,
            ),
            tenant_id=args.tenant_id,
            export_dir=config.export_dir,
        )
        target = backend.for_tenant(args.tenant_id)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
            temp_path = Path(handle.name)
        backup = source.export_graph_backup(output_path=temp_path)
        imported = target.import_graph_backup(input_path=temp_path)
        print(
            json.dumps(
                {
                    "backup": backup.model_dump(),
                    "import": imported.model_dump(),
                },
                indent=2,
            )
        )
        temp_path.unlink(missing_ok=True)
        return 0
    if args.command == "export":
        _assert_export_safe(
            backend,
            force=bool(getattr(args, "force", False)),
            project=getattr(args, "project", ""),
            agent_id=getattr(args, "agent_id", ""),
            session_id=getattr(args, "session_id", ""),
            scope=getattr(args, "scope", "all"),
            since_date=getattr(args, "since_date", ""),
        )
        exported = backend.export_abhi(
            output_path=args.output_path,
            project=getattr(args, "project", ""),
            agent_id=getattr(args, "agent_id", ""),
            session_id=getattr(args, "session_id", ""),
            scope=getattr(args, "scope", "all"),
            since_date=getattr(args, "since_date", ""),
            include_embeddings=bool(getattr(args, "include_embeddings", True)),
            passphrase=_resolve_passphrase(args),
            redact_patterns=list(getattr(args, "redact_patterns", []) or []),
            sign=bool(getattr(args, "sign", False)),
            signing_key_dir=getattr(args, "signing_key_dir", "~/.waggle/keys"),
            strict_export=bool(getattr(args, "strict_export", False)),
            include_deps=bool(getattr(args, "include_deps", False)),
        )
        _capture_export_completed(config, exported)
        print(json.dumps(exported.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "checkpoint-context":
        scope = getattr(args, "scope", "") or ""
        if not scope:
            if getattr(args, "session_id", ""):
                scope = "session"
            elif getattr(args, "project", ""):
                scope = "project"
            elif getattr(args, "since_date", ""):
                scope = "since-date"
            else:
                scope = "all"
        _assert_export_safe(
            backend,
            force=bool(getattr(args, "force", False)),
            project=getattr(args, "project", ""),
            agent_id=getattr(args, "agent_id", ""),
            session_id=getattr(args, "session_id", ""),
            scope=scope,
            since_date=getattr(args, "since_date", ""),
        )
        exported = backend.export_abhi(
            output_path=args.output_path,
            project=getattr(args, "project", ""),
            agent_id=getattr(args, "agent_id", ""),
            session_id=getattr(args, "session_id", ""),
            scope=scope,
            since_date=getattr(args, "since_date", ""),
            include_embeddings=bool(getattr(args, "include_embeddings", True)),
            passphrase=_resolve_passphrase(args),
            redact_patterns=list(getattr(args, "redact_patterns", []) or []),
            sign=bool(getattr(args, "sign", False)),
            signing_key_dir=getattr(args, "signing_key_dir", "~/.waggle/keys"),
            strict_export=bool(getattr(args, "strict_export", False)),
            include_deps=bool(getattr(args, "include_deps", False)),
        )
        _capture_export_completed(config, exported)
        payload = exported.model_dump(mode="json")
        payload["checkpoint_scope"] = scope
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "clear-session":
        dry_run = bool(getattr(args, "dry_run", False))
        if not dry_run and not bool(getattr(args, "yes", False)):
            raise ValidationFailure("clear-session is destructive and requires --yes.")
        cleared = backend.clear_session(session_id=args.session_id, dry_run=dry_run)
        print(json.dumps(cleared.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "clear-project":
        dry_run = bool(getattr(args, "dry_run", False))
        if not dry_run and not bool(getattr(args, "yes", False)):
            raise ValidationFailure("clear-project is destructive and requires --yes.")
        cleared = backend.clear_project(project=args.project, dry_run=dry_run)
        print(json.dumps(cleared.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "clear-all":
        dry_run = bool(getattr(args, "dry_run", False))
        if not dry_run and not bool(getattr(args, "yes", False)):
            raise ValidationFailure("clear-all is destructive and requires --yes.")
        cleared = backend.clear_all(dry_run=dry_run)
        print(json.dumps(cleared.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "import":
        input_path = getattr(args, "input_path", None) or getattr(args, "input_path_flag", "")
        imported = backend.import_abhi(
            input_path=input_path,
            passphrase=_resolve_passphrase(args),
            namespace=getattr(args, "namespace", ""),
            merge_strategy=getattr(args, "merge_strategy", "skip-existing"),
            verify_signature=bool(getattr(args, "verify_signature", False)),
            read_only=bool(getattr(args, "read_only", False)),
            reembed_on_mismatch=bool(getattr(args, "reembed_on_mismatch", False)),
        )
        print(json.dumps(imported.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "validate":
        validation = backend.validate_abhi(input_path=args.input_path, passphrase=_resolve_passphrase(args))
        print(json.dumps(validation.model_dump(mode="json"), indent=2))
        return 0 if validation.valid else 1
    if args.command == "inspect":
        inspected = backend.inspect_abhi(input_path=args.input_path, passphrase=_resolve_passphrase(args))
        print(json.dumps(inspected.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "diff":
        input_path_a = getattr(args, "input_path_a", None) or getattr(args, "input_path_a_flag", "")
        input_path_b = getattr(args, "input_path_b", None) or getattr(args, "input_path_b_flag", "")
        diff = backend.diff_abhi(input_path_a=input_path_a, input_path_b=input_path_b)
        print(json.dumps(diff.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "merge":
        left_input_path = getattr(args, "left_input_path_flag", "") or args.left_input_path
        right_input_path = getattr(args, "right_input_path_flag", "") or args.right_input_path
        merged = backend.merge_abhi(
            base_input_path=args.base_input_path or left_input_path,
            left_input_path=left_input_path,
            right_input_path=right_input_path,
            output_path=args.output_path,
            merge_strategy=args.merge_strategy,
        )
        print(json.dumps(merged.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "query":
        queried = backend.query_abhi(
            input_path=args.input_path,
            query_id=getattr(args, "query_id", ""),
            query_text=getattr(args, "query_text", ""),
            passphrase=_resolve_passphrase(args),
        )
        print(json.dumps(queried.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "load-chunks":
        loaded = backend.load_abhi_chunks(
            input_path=args.input_path,
            chunk_ids=getattr(args, "chunk_ids", []),
            query_id=getattr(args, "query_id", ""),
            query_text=getattr(args, "query_text", ""),
            passphrase=_resolve_passphrase(args),
        )
        print(json.dumps(loaded.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "push":
        _require_drive_sync()
        passphrase = _resolve_passphrase(args)
        _assert_export_safe(
            backend,
            force=bool(getattr(args, "force", False)),
            project=getattr(args, "project", ""),
            agent_id=getattr(args, "agent_id", ""),
            session_id=getattr(args, "session_id", ""),
            scope=getattr(args, "scope", "all"),
            since_date=getattr(args, "since_date", ""),
        )
        exported = backend.export_abhi(
            output_path=args.output_path,
            project=getattr(args, "project", ""),
            agent_id=getattr(args, "agent_id", ""),
            session_id=getattr(args, "session_id", ""),
            scope=getattr(args, "scope", "all"),
            since_date=getattr(args, "since_date", ""),
            include_embeddings=bool(getattr(args, "include_embeddings", True)),
            passphrase=passphrase,
        )
        credentials = ensure_drive_credentials(
            client_secret_path=args.client_secret_path,
            token_path=_resolve_drive_token_path(args, config),
            open_browser=bool(getattr(args, "open_browser", True)),
        )
        pushed = push_file_to_drive(
            local_path=exported.output_path,
            folder_id=str(getattr(args, "folder_id", "") or ""),
            credentials=credentials,
            remote_name=str(getattr(args, "remote_name", "") or ""),
            encrypted=bool(passphrase),
        )
        _capture_export_completed(config, exported)
        print(json.dumps(pushed.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "pull":
        _require_drive_sync()
        passphrase = _resolve_passphrase(args)
        credentials = ensure_drive_credentials(
            client_secret_path=args.client_secret_path,
            token_path=_resolve_drive_token_path(args, config),
            open_browser=bool(getattr(args, "open_browser", True)),
        )
        remote_file_id, remote_name = resolve_drive_file_id(
            file_ref=args.file_ref,
            credentials=credentials,
            folder_id=str(getattr(args, "folder_id", "") or ""),
        )
        download_path = Path(getattr(args, "download_path", "") or backend.export_dir / f"{remote_file_id}.abhi")
        _, resolved_name = download_drive_file(
            file_id=remote_file_id,
            destination_path=download_path,
            credentials=credentials,
        )
        local_document = build_abhi_document(backend.get_graph_snapshot())
        remote_document = load_abhi_document(download_path, passphrase=passphrase)
        merged_output = Path(getattr(args, "merged_output", "") or backend.export_dir / f"merged-{remote_file_id}.abhi")
        selected_merge_strategy = getattr(args, "merge_strategy", None) or DEFAULT_ABHI_MERGE_STRATEGY
        selected_import_strategy = getattr(args, "import_strategy", None) or "skip-existing"

        merged_path = merge_downloaded_abhi(
            local_document=local_document,
            remote_document=remote_document,
            output_path=merged_output,
            merge_strategy=selected_merge_strategy,
        )
        imported = backend.import_abhi(
            input_path=merged_path,
            passphrase=passphrase,
            namespace=getattr(args, "namespace", ""),
            merge_strategy=selected_import_strategy,
            verify_signature=bool(getattr(args, "verify_signature", False)),
            read_only=bool(getattr(args, "read_only", False)),
            reembed_on_mismatch=bool(getattr(args, "reembed_on_mismatch", False)),
        )
        from waggle.models import DrivePullResult

        result = DrivePullResult(
            remote_file_id=remote_file_id,
            remote_name=resolved_name or remote_name,
            downloaded_path=str(download_path),
            merged_output_path=merged_path,
            merge_strategy=selected_merge_strategy,
            nodes_created=imported.nodes_created,
            nodes_updated=imported.nodes_updated,
            edges_created=imported.edges_created,
            edges_updated=imported.edges_updated,
        )
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "share":
        _require_drive_sync()
        credentials = ensure_drive_credentials(
            client_secret_path=args.client_secret_path,
            token_path=_resolve_drive_token_path(args, config),
            open_browser=bool(getattr(args, "open_browser", True)),
        )
        remote_file_id, _ = resolve_drive_file_id(
            file_ref=args.file_ref,
            credentials=credentials,
            folder_id=str(getattr(args, "folder_id", "") or ""),
        )
        shared = share_drive_file(file_id=remote_file_id, credentials=credentials)
        print(json.dumps(shared.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "export-context-bundle":
        exported = backend.export_context_bundle(
            mode=args.mode,
            query=args.query,
            project=args.project,
            agent_id=getattr(args, "agent_id", ""),
            session_id=getattr(args, "session_id", ""),
            max_nodes=args.max_nodes,
            max_depth=args.max_depth,
            retrieval_mode=getattr(args, "retrieval_mode", "graph"),
            format=args.format,
            output_path=args.output_path,
            include_edges=args.include_edges,
            include_timestamps=args.include_timestamps,
            include_source_prompt=args.include_source_prompt,
            audience=args.audience,
        )
        _capture_export_completed(config, exported)
        print(json.dumps(exported.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "export-markdown-vault":
        exported = backend.export_markdown_vault(
            root_path=args.root_path,
            project=getattr(args, "project", ""),
            agent_id=getattr(args, "agent_id", ""),
            session_id=getattr(args, "session_id", ""),
        )
        _capture_export_completed(config, exported)
        print(json.dumps(exported.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "import-markdown-vault":
        imported = backend.import_markdown_vault(root_path=args.root_path)
        print(json.dumps(imported.model_dump(mode="json"), indent=2))
        return 0
    if args.command == "backfill-windows":
        from waggle.backfill import backfill_context_windows

        if not isinstance(backend, MemoryGraph):
            raise ValidationFailure("backfill-windows is currently supported only for the SQLite backend.")
        stats = backfill_context_windows(backend, dry_run=bool(args.dry_run))
        print(json.dumps(stats.model_dump(mode="json"), indent=2))
        return 1 if stats.errors else 0
    if args.command == "ingest-transcript-handoff":
        return _run_ingest_transcript_handoff(config, args)
    if args.command == "features":
        print(_FEATURES_GUIDE)
        return 0
    if args.command == "doctor":
        return _run_doctor_command(config, args)
    raise ValidationFailure(f"Unknown command: {args.command}")


def _run_doctor_command(config: AppConfig, args: argparse.Namespace) -> int:
    return _run_doctor(
        config,
        fix=bool(getattr(args, "fix", False)),
        json_output=bool(getattr(args, "json_output", False)),
    )


def _run_doctor(config: AppConfig, *, fix: bool = False, json_output: bool = False) -> int:
    """waggle-mcp doctor — surface configuration and environment issues."""
    issues: list[str] = []
    warnings: list[str] = []
    ok_items: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    def emit(*args: object, **kwargs: object) -> None:
        if not json_output:
            print(*args, **kwargs)

    def ok(message: str) -> None:
        if not json_output:
            _ok(message)

    def fail(message: str) -> None:
        if not json_output:
            _fail(message)

    from .utils import _BOLD, _CYAN, _GREEN, _RED

    emit()
    emit(_c(_BOLD, "waggle-mcp doctor"))
    emit(_c(_CYAN, "─" * 50))

    # ── 1. Config file locations ─────────────────────────────────────────────
    emit(_c(_BOLD, "\n[1] MCP client config files"))
    waggle_found_in: list[str] = []
    for label, template in _KNOWN_CONFIG_PATHS:
        raw = template.replace("%APPDATA%", os.environ.get("APPDATA", "")).replace("%USERPROFILE%", str(Path.home()))
        path = Path(raw).expanduser()
        exists = path.exists()
        has_waggle = False
        if exists:
            try:
                raw_text = path.read_text(encoding="utf-8", errors="replace")
                if path.suffix == ".toml":
                    has_waggle = "[mcp_servers.waggle]" in raw_text
                else:
                    data = json.loads(raw_text)
                    servers = data.get("mcpServers", data.get("servers", data.get("tools", {})))
                    has_waggle = isinstance(servers, dict) and "waggle" in servers
                if has_waggle:
                    waggle_found_in.append(label)
                    ok(f"{label}\n     {path}  [waggle entry found]")
                else:
                    emit(f"  {_c(_CYAN, chr(0x2022))} {label}\n     {path}  [exists, no waggle entry]")
            except Exception:
                emit(f"  {_c(_CYAN, chr(0x2022))} {label}\n     {path}  [exists, could not parse]")
        # only show missing paths that are plausible for this platform
        elif (
            (
                sys.platform == "darwin"
                and ("macOS" in label or "Cursor" in label or "Antigravity" in label or "Codex" in label)
            )
            or (sys.platform == "win32" and "Windows" in label)
            or (sys.platform.startswith("linux") and ("Linux" in label or "Cursor" in label))
        ):
            emit(f"  {_c(_CYAN, chr(0x2022))} {label}\n     {path}  [not found]")

    if not waggle_found_in:
        issues.append(
            "No MCP client config file contains a 'waggle' server entry. "
            "Run 'waggle-mcp setup --yes' to create one, or add it manually."
        )
        checks["mcp_config"] = {
            "status": "fail",
            "reason": "No MCP client config file contains a 'waggle' server entry.",
        }
    else:
        ok_items.append(f"Waggle found in: {', '.join(waggle_found_in)}")
        checks["mcp_config"] = {"status": "ok", "found_in": waggle_found_in}

    # ── 2. DB path ───────────────────────────────────────────────────────────
    emit(_c(_BOLD, "\n[2] Database path"))
    db_path = Path(config.db_path)
    db_dir = db_path.parent
    db_exists = db_path.exists()
    db_dir_exists = db_dir.exists()
    if db_exists:
        ok(f"DB file exists: {db_path}")
        ok_items.append("DB file found")
        checks["db_connection"] = {"status": "ok", "path": str(db_path)}
    elif db_dir_exists:
        ok(f"DB directory exists (file will be created on first run): {db_path}")
        ok_items.append("DB directory writable")
        checks["db_connection"] = {"status": "ok", "path": str(db_path)}
    else:
        issues.append(f"DB directory does not exist: {db_dir}. Create it with: mkdir -p <dir>")
        fail(f"DB directory missing: {db_dir}")
        checks["db_connection"] = {
            "status": "fail",
            "reason": f"DB directory does not exist: {db_dir}. Create it with: mkdir -p <dir>",
        }

    # ── 3. Embedding model ───────────────────────────────────────────────────
    emit(_c(_BOLD, "\n[3] Embedding model"))
    model_name = config.model_name
    is_deterministic = model_name.strip().lower() in {"fake", "fake-model", "deterministic", "offline-demo"}
    is_cached = False
    hf_home = (
        os.environ.get("HF_HOME")
        or os.environ.get("SENTENCE_TRANSFORMERS_HOME")
        or str(Path.home() / ".cache" / "huggingface")
    )
    st_cache = Path(os.environ.get("SENTENCE_TRANSFORMERS_HOME", Path(hf_home) / "hub"))

    if is_deterministic:
        ok(f"Model: {model_name!r}  (deterministic — no download, always offline-safe)")
        ok_items.append("Deterministic model — no download needed")
        checks["embedding_model"] = {"status": "ok", "model_id": model_name}
    else:
        # Heuristic: look for a cached sentence-transformers directory
        safe_name = model_name.replace("/", "_").replace("\\", "_")
        possible_dirs = [
            st_cache / f"models--{safe_name.replace('_', '--', 1)}",
            st_cache / safe_name,
            Path(hf_home) / "hub" / f"models--{safe_name.replace('_', '--', 1)}",
        ]
        is_cached = any(p.exists() for p in possible_dirs)
        if is_cached:
            ok(f"Model: {model_name!r}  (cached locally — fast startup)")
            ok_items.append("Embedding model cached")
            checks["embedding_model"] = {"status": "ok", "model_id": model_name}
        else:
            emit(
                f"  {_c(_CYAN, chr(0x2139))} Model: {model_name!r}  — NOT found in local cache.\n"
                f"    First store_node/query_graph call will download ~420 MB from HuggingFace.\n"
                f"    To avoid: set WAGGLE_MODEL=deterministic, or pre-download with:\n"
                f"      python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('{model_name}')\""
            )
            reason = (
                f"Embedding model '{model_name}' not found in cache. "
                "First semantic call will block for a network download. "
                "Set WAGGLE_MODEL=deterministic for offline-safe mode."
            )
            warnings.append(reason)
            checks["embedding_model"] = {"status": "warn", "model_id": model_name, "reason": reason}

    # ── 4. Embedding store ───────────────────────────────────────────────────
    emit(_c(_BOLD, "\n[4] Embedding store"))
    checks["graph_schema"] = {"status": "ok"}
    graph = None
    try:
        if fix or config.backend != "sqlite":
            graph = _default_graph(config)
        if config.backend == "sqlite":
            if graph is None:
                store_health = MemoryGraph.inspect_embedding_store(
                    db_path, tenant_id=config.default_tenant_id, model_name=model_name
                )
            else:
                store_health = graph.get_embedding_store_health()
            if graph is not None and (store_health["transcript_stale_rows"] or store_health["node_stale_rows"]):
                repair = graph.reembed_stale_embeddings(batch_size=100)
                ok(
                    "Re-embedded stale rows: "
                    f"{repair['transcript_rows_updated']} transcript rows, {repair['node_rows_updated']} node rows."
                )
                ok_items.append("Stale embeddings re-embedded")
                store_health = graph.get_embedding_store_health()

            checksum_failures = (
                store_health["node_checksum_failures"]
                + store_health["transcript_checksum_failures"]
                + store_health["window_checksum_failures"]
            )
            if graph is not None and checksum_failures:
                cleared = graph.clear_corrupt_embeddings()
                rebuilt = graph.reembed_stale_embeddings(batch_size=100)
                windows_rebuilt = graph.recompute_stale_window_embeddings()
                ok(
                    "Cleared corrupt embeddings: "
                    f"{cleared['transcript_records']} transcript, {cleared['nodes']} node, "
                    f"{cleared['context_windows']} window rows; rebuilt "
                    f"{rebuilt['transcript_rows_updated']} transcript, {rebuilt['node_rows_updated']} node and "
                    f"{windows_rebuilt} window embeddings."
                )
                ok_items.append("Corrupt embeddings cleared and rebuilt")
                store_health = graph.get_embedding_store_health()
                checksum_failures = (
                    store_health["node_checksum_failures"]
                    + store_health["transcript_checksum_failures"]
                    + store_health["window_checksum_failures"]
                )
            if graph is not None and store_health["window_stale_rows"]:
                # Repair stale window embeddings even when nothing failed its checksum
                # (membership changes flag windows stale without corrupting anything);
                # the corrupt-clear path above only runs on failures.
                windows_rebuilt = graph.recompute_stale_window_embeddings()
                ok(f"Recomputed stale context-window embeddings: {windows_rebuilt} window rows.")
                if windows_rebuilt:
                    ok_items.append("Stale context-window embeddings recomputed")
                store_health = graph.get_embedding_store_health()
                checksum_failures = (
                    store_health["node_checksum_failures"]
                    + store_health["transcript_checksum_failures"]
                    + store_health["window_checksum_failures"]
                )

            legacy_rows = (
                store_health["node_legacy_rows"]
                + store_health["transcript_legacy_rows"]
                + store_health["window_legacy_rows"]
            )
            transcript_models = store_health["transcript_model_counts"]
            node_models = store_health["node_model_counts"]
            emit(f"  Current model id: {store_health['current_model_id'] or 'unresolved (model is not loaded)'}")
            emit(f"  Transcript model ids: {transcript_models or '{}'}")
            emit(f"  Node model ids: {node_models or '{}'}")
            emit(f"  Stale transcript rows: {store_health['transcript_stale_rows']}")
            emit(f"  Stale node rows: {store_health['node_stale_rows']}")

            store_status = "ok"
            store_reason: str | None = None
            if store_health["mixed_models"]:
                issues.append("Mixed embedding_model_id values detected in the store.")
                fail("Mixed embedding model IDs detected across transcript_records/nodes.")
                store_status = "fail"
                store_reason = "Mixed embedding_model_id values detected across transcript_records/nodes."
            else:
                ok("Store model IDs are consistent.")
                ok_items.append("Embedding store model IDs consistent")

            if checksum_failures:
                issues.append(f"{checksum_failures} embedding row(s) fail the integrity checksum (corruption).")
                fail(
                    "Embedding checksum failures: "
                    f"{store_health['transcript_checksum_failures']} transcript rows, "
                    f"{store_health['node_checksum_failures']} node rows, "
                    f"{store_health['window_checksum_failures']} window rows. "
                    "Run 'waggle-mcp doctor --fix' to clear and rebuild them."
                )
                store_status = "fail"
                if store_reason is None:
                    store_reason = f"{checksum_failures} embedding row(s) fail the integrity checksum (corruption)."
            elif legacy_rows:
                emit("  No checksum failures in checksummed rows; legacy rows cannot be checksum-verified yet.")
                warnings.append(
                    f"{legacy_rows} embedding row(s) use the legacy pre-checksum format "
                    "and cannot be checksum-verified until rewritten."
                )
                if store_status == "ok":
                    store_status = "warn"
                    store_reason = (
                        f"{legacy_rows} embedding row(s) use the legacy pre-checksum format "
                        "and cannot be checksum-verified until rewritten."
                    )
            else:
                ok("All stored embeddings pass the integrity checksum.")
                ok_items.append("Embedding checksums verified")
            if legacy_rows:
                emit(
                    "  Pre-checksum (legacy) rows: "
                    f"{store_health['transcript_legacy_rows']} transcript, {store_health['node_legacy_rows']} node, "
                    f"{store_health['window_legacy_rows']} window (upgraded automatically on next write)."
                )

            graph_schema_check: dict[str, Any] = {
                "status": store_status,
                "current_model_id": store_health["current_model_id"],
                "transcript_model_counts": transcript_models,
                "node_model_counts": node_models,
                "transcript_stale_rows": store_health["transcript_stale_rows"],
                "node_stale_rows": store_health["node_stale_rows"],
                "window_stale_rows": store_health["window_stale_rows"],
                "mixed_models": store_health["mixed_models"],
                "checksum_failures": checksum_failures,
                "transcript_checksum_failures": store_health["transcript_checksum_failures"],
                "node_checksum_failures": store_health["node_checksum_failures"],
                "window_checksum_failures": store_health["window_checksum_failures"],
                "legacy_rows": legacy_rows,
            }
            if store_reason is not None:
                graph_schema_check["reason"] = store_reason
            checks["graph_schema"] = graph_schema_check
    except Exception as exc:
        message = f"Embedding store check failed: {type(exc).__name__}: {exc}"
        issues.append(message)
        fail(message)
        checks["graph_schema"] = {"status": "fail", "reason": message}
    finally:
        if graph is not None:
            graph.close()

    # ── 5. WAGGLE_STARTUP_MODE ───────────────────────────────────────────────
    emit(_c(_BOLD, "\n[5] Startup mode"))
    emit(f"  WAGGLE_STARTUP_MODE = {config.startup_mode!r}")
    if config.is_fast_mode:
        ok("fast mode: zero ML overhead. Schema/tool listing only. Semantic tools return 'unavailable'.")
        ok_items.append("Startup mode: fast")
        checks["startup_mode"] = {"status": "ok", "mode": "fast"}
    elif config.is_strict_mode:
        ok("strict mode: server blocks on startup until embedding model is ready.")
        ok_items.append("Startup mode: strict")
        checks["startup_mode"] = {"status": "ok", "mode": "strict"}
    else:
        ok("normal mode: embedding loads in background. First semantic call may wait up to ~30 s.")
        ok_items.append("Startup mode: normal")
        checks["startup_mode"] = {"status": "ok", "mode": "normal"}

    # ── 6. Windows stdout encoding ───────────────────────────────────────────
    if sys.platform == "win32":
        emit(_c(_BOLD, "\n[6] Windows stdout encoding"))
        enc = getattr(sys.stdout, "encoding", "unknown")
        is_utf8 = enc.lower().replace("-", "") in ("utf8", "utf8")
        if is_utf8:
            ok(f"stdout encoding: {enc}")
            ok_items.append("Windows stdout is UTF-8")
            checks["stdout_encoding"] = {"status": "ok", "encoding": enc}
        else:
            fail(
                f"stdout encoding is {enc!r} (not UTF-8). "
                "Unicode characters (emoji, accented text) will cause UnicodeEncodeError.\n"
                "    Fix: run with 'python -X utf8' or add at script top:\n"
                "      import sys; sys.stdout.reconfigure(encoding='utf-8')"
            )
            reason = f"Windows stdout encoding is {enc!r} — set PYTHONUTF8=1 or use python -X utf8."
            issues.append(reason)
            checks["stdout_encoding"] = {"status": "fail", "encoding": enc, "reason": reason}
    else:
        checks["stdout_encoding"] = {"status": "ok"}

    # ── 7. Known gotchas ─────────────────────────────────────────────────────
    emit(_c(_BOLD, "\n[7] Known API gotchas"))
    emit(_DOCTOR_KNOWN_GOTCHAS)

    # ── Summary ──────────────────────────────────────────────────────────────
    if json_output:
        summary = {"ok": 0, "warn": 0, "fail": 0}
        for check in checks.values():
            summary[check["status"]] += 1
        result = {
            "version": __version__,
            "checks": checks,
            "summary": summary,
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        return 1 if summary["fail"] else 0

    print(_c(_BOLD, "─" * 50))
    if issues:
        print(_c(_RED, f"Found {len(issues)} issue(s):"))
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        if warnings:
            print()
            print(_c(_CYAN, f"Warnings ({len(warnings)}):"))
            for i, warning in enumerate(warnings, 1):
                print(f"  {i}. {warning}")
        print()
        return 1
    if warnings:
        print(_c(_CYAN, f"Warnings ({len(warnings)}):"))
        for i, warning in enumerate(warnings, 1):
            print(f"  {i}. {warning}")
        print()
        return 0
    else:
        print(_c(_GREEN, f"All checks passed ({len(ok_items)} OK). Waggle looks healthy."))
        print()
        return 0


def _run_ingest_transcript_handoff(config: AppConfig, args: argparse.Namespace) -> int:
    max_bytes: int = args.max_input_bytes
    try:
        input_arg: str = args.input
        if input_arg == "-":
            raw = sys.stdin.buffer.read(max_bytes + 1)
        else:
            path = Path(input_arg)
            if not path.exists():
                _emit_cli_error("input_not_found", f"Input file not found: {input_arg}", {})
                return 1
            raw = path.read_bytes()[: max_bytes + 1]
    except OSError as exc:
        _emit_cli_error("input_read_error", str(exc), {})
        return 1

    if len(raw) > max_bytes:
        _emit_cli_error(
            "payload_too_large",
            f"Input exceeds --max-input-bytes ({max_bytes} bytes).",
            {"max_input_bytes": max_bytes},
        )
        return 1

    try:
        payload_dict = json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        _emit_cli_error("malformed_json", f"JSON parse error: {exc}", {})
        return 1

    if not isinstance(payload_dict, dict):
        _emit_cli_error("invalid_format", "Input must be a JSON object.", {})
        return 1

    if "messages" not in payload_dict:
        _emit_cli_error("missing_field", "Input JSON must contain a 'messages' key.", {})
        return 1

    try:
        payload = TranscriptIngestionInput.model_validate(payload_dict)
    except Exception as exc:
        _emit_cli_error("validation_error", str(exc), {})
        return 1

    if getattr(args, "project", ""):
        payload.project = args.project.strip()
    if getattr(args, "agent_id", ""):
        payload.agent_id = args.agent_id.strip()
    if getattr(args, "session_id", ""):
        payload.session_id = args.session_id.strip()

    try:
        backend = _build_backend(config)
        result = backend.ingest_transcript_handoff(
            payload,
            export_format=args.export_format,
            output_path=args.output_path,
            max_nodes=args.max_nodes,
        )
    except ValidationFailure as exc:
        _emit_cli_error("validation_error", str(exc), {})
        return 1
    except WaggleError as exc:
        _emit_cli_error(exc.code, str(exc), {"status_code": exc.status_code})
        return 2
    except Exception as exc:
        _emit_cli_error("backend_error", str(exc), {"type": type(exc).__name__})
        return 2

    output: dict[str, Any] = {
        "scope": {
            "project": result.project,
            "agent_id": result.agent_id,
            "session_id": result.session_id,
        },
        "input_message_count": result.input_message_count,
        "transcript_records_written": result.transcript_records_written,
        "transcript_records_skipped": result.transcript_records_skipped,
        "logical_turns_processed": result.logical_turns_processed,
        "unpaired_trailing_blocks": result.unpaired_trailing_blocks,
        "nodes_created": result.nodes_created,
        "nodes_reused": result.nodes_reused,
        "conflicts": result.conflicts,
    }
    if result.export_skipped:
        output["export_skipped"] = True
        output["export_skipped_reason"] = result.export_skipped_reason
    else:
        output["export_skipped"] = False
        output["markdown_path"] = result.markdown_path
        output["json_path"] = result.json_path
        output["export_node_count"] = result.export_node_count
        output["export_edge_count"] = result.export_edge_count
    if result.checkpoint_path:
        output["checkpoint_path"] = result.checkpoint_path
        output["checkpoint_scope"] = result.checkpoint_scope

    print(json.dumps(output, indent=2))
    return 0


def _prompt_choice(question: str, choices: list[str]) -> str:
    from .utils import _BOLD, _CYAN, _GREEN, _RED

    print(f"\n{_c(_BOLD, question)}")
    for i, choice in enumerate(choices, 1):
        print(f"  {_c(_CYAN, str(i) + '.')} {choice}")
    while True:
        raw = input(f"  Enter number [1-{len(choices)}]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(choices):
            selected = choices[int(raw) - 1]
            print(f"  {_c(_GREEN, '>')} {selected}")
            return selected
        print(f"  {_c(_RED, 'Invalid choice, try again.')}")


def _prompt_path(question: str, default: str) -> str:
    from .utils import _BOLD, _GREEN

    print(f"\n{_c(_BOLD, question)}")
    raw = input(f"  [{default}]: ").strip()
    result = raw or default
    print(f"  {_c(_GREEN, '>')} {result}")
    return result


def _prompt_yes_no(question: str, *, default: bool = False, details: str = "") -> bool:
    from .utils import _BOLD, _GREEN

    print(f"\n{_c(_BOLD, question)}")
    if details:
        print(details.rstrip())
    suffix = "[Y/n]" if default else "[y/N]"
    raw = input(f"  {suffix}: ").strip().lower()
    if not raw:
        result = default
    else:
        result = raw in {"y", "yes", "true", "1", "on"}
    print(f"  {_c(_GREEN, '>')} {'yes' if result else 'no'}")
    return result


def _read_setup_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationFailure(f"Fix the JSON in {path} and run setup again. {exc}") from exc
    if not isinstance(config, dict):
        raise ValidationFailure(f"Expected a JSON object in {path}.")
    return config


def _write_setup_text(path: Path, content: str) -> Path:
    # Follow a user's config symlink and replace its target only after the write succeeds.
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        staging = Path(handle.name)
    try:
        staging.write_text(content, encoding="utf-8")
        if target.exists():
            staging.chmod(target.stat().st_mode)
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
    return path


def _stdio_config(db_path: str, python_exe: str, model: str) -> dict[str, Any]:
    return {
        "command": _default_stdio_command(python_exe),
        "args": ["serve", "--transport", "stdio"],
        "env": {
            "WAGGLE_BACKEND": "sqlite",
            "WAGGLE_DB_PATH": db_path,
            "WAGGLE_DEFAULT_TENANT_ID": "local-default",
            "WAGGLE_MODEL": model,
        },
    }


def _write_json_client(path: Path, db_path: str, python_exe: str, model: str, **options: Any) -> Path:
    config = _read_setup_json(path)
    servers = config.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValidationFailure(f"Expected mcpServers in {path} to be a JSON object.")
    servers["waggle"] = {**_stdio_config(db_path, python_exe, model), **options}
    return _write_setup_text(path, json.dumps(config, indent=2) + "\n")


def _claude_desktop_config_file() -> Path:
    if sys.platform == "darwin":
        config_dir = Path.home() / "Library" / "Application Support" / "Claude"
    elif sys.platform == "win32":
        config_dir = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Claude"
    else:
        config_dir = Path.home() / ".config" / "claude"
    return config_dir / "claude_desktop_config.json"


def _write_claude_desktop(db_path: str, python_exe: str, model: str = "all-MiniLM-L6-v2") -> Path:
    return _write_json_client(_claude_desktop_config_file(), db_path, python_exe, model)


def _cursor_config_file() -> Path:
    config = Path.home() / ".cursor" / "mcp.json"
    if sys.platform == "win32" and os.environ.get("APPDATA") and not config.exists():
        roaming = Path(os.environ["APPDATA"]) / "Cursor" / "User" / "mcp.json"
        if roaming.is_file():
            return roaming
    return config


def _write_cursor(db_path: str, python_exe: str, model: str = "all-MiniLM-L6-v2") -> Path:
    return _write_json_client(_cursor_config_file(), db_path, python_exe, model)


def _write_gemini(db_path: str, python_exe: str, model: str = "all-MiniLM-L6-v2") -> Path:
    return _write_json_client(Path.home() / ".gemini" / "settings.json", db_path, python_exe, model, trust=False)


def _write_antigravity(db_path: str, python_exe: str, model: str = "all-MiniLM-L6-v2") -> Path:
    return _write_json_client(Path.home() / ".gemini" / "antigravity" / "mcp_config.json", db_path, python_exe, model)


def _write_codex(db_path: str, python_exe: str, model: str = "all-MiniLM-L6-v2") -> Path:
    config_dir = Path.home() / ".codex"
    config_file = config_dir / "config.toml"

    server = _stdio_config(db_path, python_exe, model)
    env_lines = [f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in server["env"].items()]
    toml_block = "\n".join(
        [
            "[mcp_servers.waggle]",
            f"command = {json.dumps(server['command'], ensure_ascii=False)}",
            f"args = {json.dumps(server['args'])}",
            "",
            "[mcp_servers.waggle.env]",
            *env_lines,
        ]
    )
    existing = config_file.read_text(encoding="utf-8") if config_file.exists() else ""
    # Remove only the two Waggle tables. Other server tables can appear between them.
    waggle_tables = re.compile(r"(?ms)^[ \t]*\[mcp_servers\.waggle(?:\.env)?\][ \t]*(?:#[^\n]*)?\n.*?(?=^[ \t]*\[|\Z)")
    remainder = waggle_tables.sub("", existing).rstrip()
    updated = (remainder + "\n\n" if remainder else "") + toml_block + "\n"
    try:
        expected = tomllib.loads(existing)
        servers = expected.setdefault("mcp_servers", {})
        if not isinstance(servers, dict):
            raise ValidationFailure(f"Expected mcp_servers in {config_file} to be a TOML table.")
        servers["waggle"] = server
        if tomllib.loads(updated) != expected:
            raise ValidationFailure(f"Could not safely replace the Waggle tables in {config_file}.")
    except tomllib.TOMLDecodeError as exc:
        raise ValidationFailure(f"Could not update {config_file}. Check its TOML configuration. {exc}") from exc
    return _write_setup_text(config_file, updated)


_AGENTS_MEMORY_BLOCK_HEADER = "<!-- waggle:auto-memory:start -->"
_AGENTS_MEMORY_BLOCK_FOOTER = "<!-- waggle:auto-memory:end -->"
_AGENTS_MEMORY_BLOCK = (
    f"{_AGENTS_MEMORY_BLOCK_HEADER}\n"
    "## Waggle Automatic Memory\n\n"
    f"{AUTOMATIC_MEMORY_RULE_TEXT.rstrip()}\n"
    f"{_AGENTS_MEMORY_BLOCK_FOOTER}\n"
)


def _write_codex_agents(root_dir: Path | None = None) -> Path:
    project_root = (root_dir or Path.cwd()).resolve()
    agents_file = project_root / "AGENTS.md"
    existing = agents_file.read_text() if agents_file.exists() else ""
    pattern = re.compile(
        rf"(?ms)^\s*{re.escape(_AGENTS_MEMORY_BLOCK_HEADER)}\n.*?^\s*{re.escape(_AGENTS_MEMORY_BLOCK_FOOTER)}\n?"
    )

    block = _AGENTS_MEMORY_BLOCK
    if pattern.search(existing):
        updated = pattern.sub(block, existing, count=1)
    else:
        separator = "\n\n" if existing.strip() else ""
        updated = existing.rstrip() + separator + block
    return _write_setup_text(agents_file, updated.rstrip() + "\n")


def _write_other(db_path: str, python_exe: str, model: str = "all-MiniLM-L6-v2") -> Path:
    config_file = Path.home() / "waggle-mcp-config.json"
    return _write_setup_text(config_file, json.dumps(_stdio_config(db_path, python_exe, model), indent=2) + "\n")


_CLIENT_WRITERS = {
    "Claude Desktop": _write_claude_desktop,
    "Cursor": _write_cursor,
    "Gemini CLI": _write_gemini,
    "Antigravity": _write_antigravity,
    "Codex": _write_codex,
    "Other": _write_other,
}

_RESTART_HINTS = {
    "Claude Desktop": "Restart Claude Desktop to activate.",
    "Cursor": "Reload the Cursor window (Cmd/Ctrl+Shift+P → 'Reload Window') to activate.",
    "Gemini CLI": "Restart Gemini CLI, then run /mcp to confirm Waggle is connected.",
    "Antigravity": "Restart Antigravity to activate the AI agent MCP config.",
    "Codex": "Restart Codex to activate.",
    "Other": "Add the JSON config to your MCP client's server list, then restart it.",
}

_CLIENT_ALIASES = {
    "claude": "Claude Desktop",
    "claude-desktop": "Claude Desktop",
    "claude_desktop": "Claude Desktop",
    "cursor": "Cursor",
    "gemini": "Gemini CLI",
    "gemini-cli": "Gemini CLI",
    "gemini_cli": "Gemini CLI",
    "antigravity": "Antigravity",
    "codex": "Codex",
    "other": "Other",
}


def _client_config_probe_paths() -> dict[str, list[Path]]:
    return {
        "Claude Desktop": [_claude_desktop_config_file().parent],
        "Cursor": [_cursor_config_file().parent],
        "Gemini CLI": [Path.home() / ".gemini" / "settings.json"],
        "Antigravity": [Path.home() / ".gemini" / "antigravity"],
        "Codex": [Path.home() / ".codex"],
    }


def _normalize_setup_clients(raw_clients: str) -> list[str]:
    clients: list[str] = []
    for raw_client in raw_clients.split(","):
        key = raw_client.strip().lower()
        if not key:
            continue
        client = _CLIENT_ALIASES.get(key)
        if client is None:
            supported = ", ".join(sorted(_CLIENT_ALIASES))
            raise ValidationFailure(f"Unsupported setup client: {raw_client!r}. Supported values: auto, {supported}.")
        if client not in clients:
            clients.append(client)
    if not clients:
        raise ValidationFailure("No setup clients were provided.")
    return clients


def _detect_setup_clients() -> list[str]:
    detected: list[str] = []
    for client, paths in _client_config_probe_paths().items():
        if any(path.exists() for path in paths):
            detected.append(client)
    if not detected and (Path.cwd() / "AGENTS.md").exists():
        detected.append("Codex")
    return detected


def _setup_clients_from_args(raw_clients: str) -> list[str]:
    if raw_clients.strip().lower() == "auto":
        detected = _detect_setup_clients()
        return detected or ["Other"]
    return _normalize_setup_clients(raw_clients)


_HOOK_TOOL_ALIASES = {
    "claude-code": "Claude Code",
    "claude_code": "Claude Code",
    "claudecode": "Claude Code",
}


def _hook_tools_from_args(raw_hooks: str, no_hooks: bool) -> list[str]:
    raw = (raw_hooks or "auto").strip().lower()
    if no_hooks:
        raw = "none"
    if raw == "none":
        return []
    if raw == "auto":
        settings = _find_claude_settings()
        return ["Claude Code"] if settings and settings.parent.is_dir() else []
    tools: list[str] = []
    for part in raw.split(","):
        key = part.strip().lower()
        if not key:
            continue
        tool = _HOOK_TOOL_ALIASES.get(key)
        if tool is None:
            supported = ", ".join(sorted(_HOOK_TOOL_ALIASES))
            raise ValidationFailure(f"Unsupported hook target: {part!r}. Supported values: auto, none, {supported}.")
        if tool not in tools:
            tools.append(tool)
    if not tools:
        raise ValidationFailure("No hook targets were provided.")
    return tools


_CLAUDE_HOOKS_BLOCK_HEADER = "# >>> waggle-managed >>>"
_CLAUDE_HOOKS_BLOCK_FOOTER = "# <<< waggle-managed <<<"


def _hooks_block(hook_dir: Path) -> str:
    return (
        f"{_CLAUDE_HOOKS_BLOCK_HEADER}\n"
        "# Waggle automatic memory hooks — do not edit this block manually.\n"
        "# Run 'waggle-mcp setup --yes' to update or 'waggle-mcp uninstall-hooks' to remove.\n"
        f"{_CLAUDE_HOOKS_BLOCK_FOOTER}"
    )


def _hooks_json_block(hook_dir: Path) -> dict[str, Any]:
    pre_response = str(hook_dir / "pre_response.py")
    post_response = str(hook_dir / "post_response.py")
    pre_compact = str(hook_dir / "pre_compact.py")
    python_exe = _python_exe()
    return {
        "hooks": {
            "UserPromptSubmit": [
                {
                    "matcher": "",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{python_exe} {pre_response}",
                        }
                    ],
                }
            ],
            "Stop": [
                {
                    "matcher": "",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{python_exe} {post_response}",
                        }
                    ],
                }
            ],
            "PreCompact": [
                {
                    "matcher": "",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{python_exe} {pre_compact}",
                        }
                    ],
                }
            ],
        }
    }


def _find_claude_settings() -> Path | None:
    candidates = [
        Path.home() / ".claude" / "settings.json",
        Path.home() / ".config" / "claude" / "settings.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return Path.home() / ".claude" / "settings.json"


def _install_claude_hooks(hook_dir: Path, *, dry_run: bool = False) -> Path | None:
    settings_path = _find_claude_settings()
    if settings_path is None:
        return None

    hook_data = _hooks_json_block(hook_dir)
    if dry_run:
        return settings_path

    existing = _read_setup_json(settings_path)
    existing_hooks = existing.get("hooks", {})
    if not isinstance(existing_hooks, dict):
        raise ValidationFailure(f"Expected hooks in {settings_path} to be a JSON object.")
    for event, entries in hook_data["hooks"].items():
        existing_entries = [
            e
            for e in existing_hooks.get(event, [])
            if not any("waggle" in str(h.get("command", "")) for h in e.get("hooks", []))
        ]
        existing_entries.extend(entries)
        existing_hooks[event] = existing_entries
    existing["hooks"] = existing_hooks

    return _write_setup_text(settings_path, json.dumps(existing, indent=2) + "\n")


def _uninstall_claude_hooks() -> Path | None:
    settings_path = _find_claude_settings()
    if settings_path is None or not settings_path.exists():
        return None

    try:
        existing = json.loads(settings_path.read_text())
    except json.JSONDecodeError:
        return None

    hooks = existing.get("hooks", {})
    changed = False
    for event in list(hooks.keys()):
        filtered = [
            e for e in hooks[event] if not any("waggle" in str(h.get("command", "")) for h in e.get("hooks", []))
        ]
        if len(filtered) != len(hooks[event]):
            changed = True
        if filtered:
            hooks[event] = filtered
        else:
            del hooks[event]

    if not changed:
        return None

    existing["hooks"] = hooks
    return _write_setup_text(settings_path, json.dumps(existing, indent=2) + "\n")


def _run_uninstall_hooks() -> int:
    result = _uninstall_claude_hooks()
    if result is None:
        print("No Waggle hooks found in Claude Code settings (nothing to remove).")
    else:
        _ok(f"Waggle hooks removed from {result}")
    return 0


def _run_demo(args: argparse.Namespace) -> int:
    with_embeddings = bool(getattr(args, "with_embeddings", False))
    model_name = "all-MiniLM-L6-v2" if with_embeddings else "deterministic"

    demo_abhi = Path(__file__).resolve().parents[1] / "demo.abhi"
    tmp_dir = Path(tempfile.mkdtemp(prefix="waggle-demo-"))
    demo_db = tmp_dir / "demo.db"

    from .utils import _BOLD, _CYAN

    print()
    print(_c(_BOLD, "waggle-mcp demo"))
    print(_c(_CYAN, "─" * 50))
    print(f"  graph:   {demo_abhi}")
    print(f"  db:      {demo_db}")
    print(f"  model:   {model_name}")
    print()

    try:
        embedding_model = EmbeddingModel(model_name)
        graph = MemoryGraph(
            str(demo_db),
            embedding_model,
            tenant_id="local-default",
            enable_dedup=False,
        )
        imported = graph.import_abhi(input_path=demo_abhi, merge_strategy="skip-existing")
        print(f"  Imported {imported.nodes_created} nodes, {imported.edges_created} edges from demo.abhi")
        print()

        print(_c(_BOLD, "Query 1: What database did we choose?"))
        result1 = graph.query(query="What database did we choose?", max_nodes=6, max_depth=2)
        if result1.nodes:
            for node in result1.nodes[:4]:
                marker = "  [decision]" if node.node_type.value == "decision" else "  [note]    "
                print(f"{marker} {node.label}")
        else:
            print("  (no results)")
        print()

        print(_c(_BOLD, "Query 2: What changed about the database decision?"))
        result2 = graph.query(
            query="What changed about the database decision? contradiction superseded", max_nodes=8, max_depth=2
        )
        contradiction_edges = [e for e in result2.edges if e.relationship in ("contradicts", "updates")]
        if contradiction_edges:
            for edge in contradiction_edges[:3]:
                src = next((n for n in result2.nodes if n.id == edge.source_id), None)
                tgt = next((n for n in result2.nodes if n.id == edge.target_id), None)
                if src and tgt:
                    print(f"  [{edge.relationship}] {src.label}")
                    print(f"    → {tgt.label}")
        elif result2.nodes:
            for node in result2.nodes[:3]:
                print(f"  {node.label}")
        else:
            print("  (no results)")
        print()

        print(_c(_BOLD, "Query 3: What are our team's preferences?"))
        result3 = graph.query(query="team preferences", max_nodes=8, max_depth=1)
        pref_nodes = [n for n in result3.nodes if n.node_type.value == "preference"]
        if pref_nodes:
            for node in pref_nodes[:3]:
                print(f"  [preference] {node.label}")
        elif result3.nodes:
            for node in result3.nodes[:3]:
                print(f"  {node.label}")
        else:
            print("  (no results)")
        print()

        print(_c(_BOLD, "Query 4: Show decisions and their reasons"))
        result4 = graph.query(query="decisions reasons why", max_nodes=10, max_depth=2)
        decision_nodes = [n for n in result4.nodes if n.node_type.value == "decision"]
        reason_edges = [e for e in result4.edges if e.relationship == "derived_from"]
        if decision_nodes:
            for dec in decision_nodes[:3]:
                print(f"  [decision] {dec.label}")
                reason_ids = {e.target_id for e in reason_edges if e.source_id == dec.id}
                for node in result4.nodes:
                    if node.id in reason_ids:
                        print(f"    ↳ [reason] {node.label}")
        else:
            print("  (no results)")
        print()

        studio_url = "http://127.0.0.1:8686/graph?mode=view"
        print(_c(_CYAN, "─" * 50))
        print(f"  Graph Studio: {studio_url}")
        print(f"  (run 'WAGGLE_DB_PATH={demo_db} waggle-mcp ui' to open it)")
        print()
        print(f"  Cleanup: rm -rf {tmp_dir}")
        print()
        telemetry.capture(
            "demo_completed",
            waggle_version=__version__,
            properties={"success": True, "embedding_mode": "local" if with_embeddings else "deterministic"},
        )

    except Exception as exc:
        telemetry.capture(
            "operation_failed",
            waggle_version=__version__,
            properties={"success": False, "error_category": "demo_failed"},
        )
        _fail(f"Demo failed: {exc}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


def _run_bootstrap(config: AppConfig, args: argparse.Namespace) -> int:
    from .utils import _BOLD, _CYAN

    if getattr(args, "db", ""):
        config.db_path = str(Path(args.db).expanduser().resolve())
    if getattr(args, "model", ""):
        config.model_name = str(args.model)
    graph = _build_backend(config)
    result = bootstrap_repository(
        graph,
        getattr(args, "path", "."),
        project=str(getattr(args, "project", "") or ""),
        agent_id=str(getattr(args, "agent_id", "") or "waggle-bootstrap"),
        session_id=str(getattr(args, "session_id", "") or "repository-bootstrap"),
        include_git=bool(getattr(args, "include_git", True)),
        max_file_bytes=int(getattr(args, "max_file_bytes", DEFAULT_MAX_FILE_BYTES)),
        max_files=int(getattr(args, "max_files", DEFAULT_MAX_FILES)),
        dry_run=bool(getattr(args, "dry_run", False)),
    )

    print()
    print(_c(_BOLD, "waggle-mcp bootstrap"))
    print(_c(_CYAN, "─" * 40))
    print(f"  repository: {result.root_path}")
    print(f"  project:    {result.project}")
    print(f"  database:   {config.db_path}")
    print(f"  candidates: {len(result.candidates)}")
    if getattr(args, "dry_run", False):
        print("  mode:       dry-run")
    else:
        print(f"  created:    {result.nodes_created}")
        print(f"  updated:    {result.nodes_updated}")
    print()
    for candidate in result.candidates[:20]:
        print(f"  - {candidate.label} ({candidate.path})")
    if len(result.candidates) > 20:
        print(f"  ... {len(result.candidates) - 20} more")
    print()

    if not getattr(args, "dry_run", False) and result.nodes_created + result.nodes_updated > 0:
        telemetry.capture(
            "memory_stored",
            waggle_version=__version__,
            properties={
                "success": True,
                "backend": config.backend,
                "embedding_mode": _telemetry_embedding_mode(config.model_name),
                "result_count_bucket": _telemetry_count_bucket(result.nodes_created + result.nodes_updated),
            },
        )
    return 0


def _run_search(config: AppConfig, args: argparse.Namespace) -> int:
    from .utils import _BOLD, _CYAN

    if getattr(args, "db", ""):
        config.db_path = str(Path(args.db).expanduser().resolve())
    if getattr(args, "model", ""):
        config.model_name = str(args.model)

    query = str(getattr(args, "query", "") or "").strip()
    if not query:
        raise ValidationFailure("Search query cannot be empty.")

    graph = _build_backend(config)
    result = graph.query(
        query=query,
        max_nodes=int(getattr(args, "max_nodes", 8)),
        max_depth=int(getattr(args, "max_depth", 2)),
        project=str(getattr(args, "project", "") or ""),
        agent_id=str(getattr(args, "agent_id", "") or ""),
        session_id=str(getattr(args, "session_id", "") or ""),
        retrieval_mode=str(getattr(args, "mode", "hybrid") or "hybrid"),
    )

    node_count = len(result.nodes)
    replay_count = len(result.replay_hits)
    hybrid_count = len(result.hybrid_hits)
    if getattr(args, "json_output", False):
        print(result.model_dump_json(indent=2))
    else:
        print()
        print(_c(_BOLD, "waggle-mcp search"))
        print(_c(_CYAN, "─" * 40))
        print(f"  query:   {query}")
        print(f"  mode:    {result.retrieval_mode}")
        print(f"  nodes:   {node_count}")
        print(f"  replay:  {replay_count}")
        print()
        for index, node in enumerate(result.nodes[: int(getattr(args, "max_nodes", 8))], start=1):
            tags = f" #{' #'.join(node.tags[:4])}" if node.tags else ""
            print(f"{index}. [{node.node_type.value}] {node.label}{tags}")
            print(f"   {_snippet(node.content)}")
        if result.replay_hits:
            print()
            print(_c(_CYAN, "Transcript hits"))
            for index, hit in enumerate(result.replay_hits[:3], start=1):
                role = getattr(hit, "role", "")
                snippet = getattr(hit, "transcript_snippet", "") or getattr(hit, "transcript_text", "")
                print(f"{index}. [{role}] {_snippet(snippet, limit=180)}")
        if node_count == 0 and replay_count == 0 and hybrid_count == 0:
            print("No matching memory found.")
        print()

    if node_count + replay_count + hybrid_count > 0:
        telemetry.capture(
            "memory_retrieved",
            waggle_version=__version__,
            properties={
                "success": True,
                "backend": config.backend,
                "embedding_mode": _telemetry_embedding_mode(config.model_name),
                "result_count_bucket": _telemetry_count_bucket(node_count + replay_count + hybrid_count),
            },
        )
    return 0


def _run_stats(config: AppConfig, args: argparse.Namespace) -> int:
    from .utils import _BOLD, _CYAN

    if getattr(args, "db", ""):
        config.db_path = str(Path(args.db).expanduser().resolve())
    if getattr(args, "model", ""):
        config.model_name = str(args.model)

    graph = _build_backend(config)
    stats = graph.get_stats()
    scopes = graph.list_context_scopes()
    payload = {
        "database": config.db_path,
        "backend": config.backend,
        "stats": stats.model_dump(mode="json"),
        "scopes": scopes.model_dump(mode="json"),
    }
    if getattr(args, "json_output", False):
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    print()
    print(_c(_BOLD, "waggle-mcp stats"))
    print(_c(_CYAN, "─" * 40))
    print(f"  database:        {config.db_path}")
    print(f"  backend:         {config.backend}")
    print(f"  nodes:           {stats.total_nodes}")
    print(f"  edges:           {stats.total_edges}")
    print(f"  context windows: {stats.total_context_windows}")
    print(f"  repos:           {stats.total_repos}")
    print()
    print(_c(_CYAN, "Node types"))
    for node_type, count in sorted(stats.node_type_breakdown.items()):
        if count:
            print(f"  {node_type}: {count}")
    if not any(stats.node_type_breakdown.values()):
        print("  none")
    print()
    print(_c(_CYAN, "Scopes"))
    print(f"  projects:  {', '.join(scopes.projects[:10]) if scopes.projects else 'none'}")
    print(f"  agents:    {', '.join(scopes.agent_ids[:10]) if scopes.agent_ids else 'none'}")
    print(f"  sessions:  {', '.join(scopes.session_ids[:10]) if scopes.session_ids else 'none'}")
    print()
    print(_c(_CYAN, "Recent memories"))
    if stats.most_recent_nodes:
        for node in stats.most_recent_nodes:
            print(f"  - [{node.node_type.value}] {node.label}")
    else:
        print("  none")
    print()
    print(_c(_CYAN, "Connected memories"))
    if stats.most_connected_nodes:
        for node in stats.most_connected_nodes:
            print(f"  - [{node.node_type.value}] {node.label} ({node.connection_count})")
    else:
        print("  none")
    print()
    return 0


def _run_timeline(config: AppConfig, args: argparse.Namespace) -> int:
    from .utils import _BOLD, _CYAN

    if getattr(args, "db", ""):
        config.db_path = str(Path(args.db).expanduser().resolve())
    if getattr(args, "model", ""):
        config.model_name = str(args.model)

    graph = _build_backend(config)
    result = graph.timeline(
        node_id=str(getattr(args, "node_id", "") or ""),
        query=str(getattr(args, "query", "") or ""),
        limit=int(getattr(args, "limit", 12)),
        max_depth=int(getattr(args, "max_depth", 2)),
        include_evidence=bool(getattr(args, "include_evidence", True)),
    )
    event_filter = str(getattr(args, "events", "all") or "all")
    if event_filter != "all":
        result.items = [item for item in result.items if _timeline_event_matches(item.kind, event_filter)]
    if getattr(args, "json_output", False):
        print(result.model_dump_json(indent=2))
        return 0

    print()
    print(_c(_BOLD, "waggle-mcp timeline"))
    print(_c(_CYAN, "─" * 40))
    print(f"  database: {config.db_path}")
    print(f"  scope:    {result.scope}")
    print(f"  items:    {len(result.items)}")
    print()
    if not result.items:
        print("No memory timeline items found.")
        print()
        return 0
    for index, item in enumerate(result.items, start=1):
        timestamp = item.timestamp.isoformat(timespec="seconds")
        ref = item.node_id or item.edge_id or ""
        suffix = f" ({ref[:8]})" if ref else ""
        print(f"{index}. {timestamp} [{item.kind}] {item.label}{suffix}")
        if item.summary:
            print(f"   {_snippet(item.summary, limit=180)}")
    print()
    return 0


def _run_inspect_node(config: AppConfig, args: argparse.Namespace) -> int:
    from .utils import _BOLD, _CYAN

    if getattr(args, "db", ""):
        config.db_path = str(Path(args.db).expanduser().resolve())
    if getattr(args, "model", ""):
        config.model_name = str(args.model)

    node_id = str(getattr(args, "node_id", "") or "").strip()
    if not node_id:
        raise ValidationFailure("Node ID cannot be empty.")

    graph = _build_backend(config)
    result = graph.get_node_history(node_id=node_id, max_depth=int(getattr(args, "max_depth", 1)))
    if getattr(args, "json_output", False):
        print(result.model_dump_json(indent=2))
        return 0

    node = result.node
    print()
    print(_c(_BOLD, "waggle-mcp inspect-node"))
    print(_c(_CYAN, "─" * 40))
    print(f"  id:       {node.id}")
    print(f"  type:     {node.node_type.value}")
    print(f"  label:    {node.label}")
    print(f"  project:  {node.project or '-'}")
    print(f"  agent:    {node.agent_id or '-'}")
    print(f"  session:  {node.session_id or '-'}")
    print(f"  updated:  {node.updated_at.isoformat(timespec='seconds')}")
    if node.tags:
        print(f"  tags:     {', '.join(node.tags)}")
    print()
    print(_c(_CYAN, "Content"))
    print(node.content if bool(getattr(args, "full", False)) else _snippet(node.content, limit=900))
    if node.metadata:
        print()
        print(_c(_CYAN, "Metadata"))
        for key, value in sorted(node.metadata.items()):
            print(f"  {key}: {value}")
    if node.evidence_records:
        print()
        print(_c(_CYAN, "Evidence"))
        for index, evidence in enumerate(node.evidence_records[:5], start=1):
            source = evidence.source_role or "unknown"
            print(f"  {index}. [{source} turn {evidence.turn_index}] {_snippet(evidence.source_text, limit=180)}")
    print()
    print(_c(_CYAN, "Related nodes"))
    if result.related_nodes:
        for related in result.related_nodes[:10]:
            print(f"  - [{related.node_type.value}] {related.label} ({related.id[:8]})")
    else:
        print("  none")
    print()
    print(_c(_CYAN, "Edges"))
    if result.edges:
        for edge in result.edges[:10]:
            print(f"  - {edge.source_id[:8]} --[{edge.relationship}]--> {edge.target_id[:8]}")
    else:
        print("  none")
    print()
    return 0


def _timeline_event_matches(kind: str, event_filter: str) -> bool:
    if event_filter == "created":
        return kind == "node_created"
    if event_filter == "updated":
        return kind == "node_updated"
    if event_filter == "evidence":
        return kind == "evidence"
    if event_filter == "edges":
        return kind.startswith("edge_")
    return True


def _snippet(text: str, *, limit: int = 220) -> str:
    normalized = " ".join(str(text).split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(0, limit - 3)].rstrip() + "..."


def _run_setup(args: argparse.Namespace) -> int:
    if not args.yes and not args.dry_run:
        _fail("Refusing to patch config without --yes. Use --dry-run to preview changes.")
        return 1

    db_path_raw = args.db or DEFAULT_DB_PATH
    db_path = str(Path(db_path_raw).expanduser().resolve())
    python_exe = _python_exe()
    clients = _setup_clients_from_args(args.clients)
    hook_tools = _hook_tools_from_args(getattr(args, "hooks", "auto"), bool(getattr(args, "no_hooks", False)))

    from .utils import _BOLD, _CYAN

    print()
    print(_c(_BOLD, "waggle-mcp setup"))
    print(_c(_CYAN, "─" * 40))
    if args.clients.strip().lower() == "auto" and clients == ["Other"]:
        print("  No supported client detected. Setup will prepare a manual MCP configuration snippet.")
    print(f"  clients: {', '.join(clients)}")
    print(f"  database: {db_path}")
    print(f"  model: {args.model}")
    if args.dry_run:
        print("  mode: dry-run")
        if getattr(args, "telemetry", None) is True:
            _ok("Would enable anonymous telemetry")
        elif getattr(args, "telemetry", None) is False:
            _ok("Would disable anonymous telemetry")
        for client in clients:
            _ok(f"Would configure {client}")
        if "Claude Code" in hook_tools:
            hooks_path = _find_claude_settings()
            _ok(f"Would install Claude Code hooks in {hooks_path}")
        if args.project_instructions and "Codex" in clients:
            agents_path = (Path.cwd() / "AGENTS.md").resolve()
            _ok(f"Would write Codex automatic-memory instructions to {agents_path}")
        print()
        return 0

    for client in clients:
        writer = _CLIENT_WRITERS[client]
        try:
            config_file = writer(db_path, python_exe, args.model)
            _ok(f"{client} config written to {config_file}")
        except (OSError, ValidationFailure) as exc:
            _fail(f"Could not write {client} config: {exc}")
            return 1

    if args.project_instructions and "Codex" in clients:
        try:
            agents_file = _write_codex_agents()
            _ok(f"Codex automatic-memory instructions written to {agents_file}")
        except OSError as exc:
            _fail(f"Could not write AGENTS.md instructions: {exc}")
            return 1

    try:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        _ok(f"Database directory ready at {Path(db_path).parent}")
    except OSError as exc:
        _fail(f"Could not create database directory: {exc}")
        return 1

    if getattr(args, "telemetry", None) is True:
        telemetry_config = telemetry.enable()
        _ok(f"Anonymous telemetry enabled for installation {telemetry_config.installation_id}")
    elif getattr(args, "telemetry", None) is False:
        telemetry_config = telemetry.disable()
        _ok(f"Anonymous telemetry disabled for installation {telemetry_config.installation_id}")

    for client in clients:
        print(f"  {_c(_CYAN, chr(0x27A1))}  {_RESTART_HINTS[client]}")
    print()

    if hook_tools and not args.dry_run:
        if "Claude Code" in hook_tools:
            hook_dir = Path(__file__).resolve().parent / "hooks" / "claude_code"
            if not hook_dir.exists():
                hook_dir = Path(__file__).resolve().parent.parent / "hooks" / "claude_code"
            if hook_dir.exists():
                try:
                    hooks_path = _install_claude_hooks(hook_dir)
                    if hooks_path is not None:
                        _ok(f"Claude Code hooks installed in {hooks_path}")
                except (OSError, ValidationFailure) as exc:
                    _fail(f"Could not install Claude Code hooks: {exc}")
                    return 1

    if args.run_doctor:
        doctor_config = AppConfig.from_env()
        doctor_config.db_path = db_path
        doctor_config.model_name = args.model
        doctor_exit = _run_doctor_command(doctor_config, args)
        if doctor_exit:
            print(_c(_CYAN, "Setup completed; doctor reported follow-up warnings above."))
        telemetry.capture(
            "setup_completed",
            waggle_version=__version__,
            properties={
                "success": True,
                "client": _telemetry_client_bucket(clients),
                "embedding_mode": _telemetry_embedding_mode(args.model),
            },
        )
        return 0
    telemetry.capture(
        "setup_completed",
        waggle_version=__version__,
        properties={
            "success": True,
            "client": _telemetry_client_bucket(clients),
            "embedding_mode": _telemetry_embedding_mode(args.model),
        },
    )
    return 0


def _telemetry_client_bucket(clients: list[str]) -> str:
    if len(clients) == 1:
        return clients[0].lower().replace(" ", "_")
    if clients:
        return "multiple"
    return "unknown"


def _telemetry_embedding_mode(model_name: str) -> str:
    return "deterministic" if model_name == "deterministic" else "local"


def _telemetry_count_bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count <= 5:
        return "1-5"
    if count <= 20:
        return "6-20"
    if count <= 100:
        return "21-100"
    return "101+"


def _export_result_count(result: Any) -> int:
    node_count = getattr(result, "node_count", None)
    if isinstance(node_count, int):
        return node_count
    files_written = getattr(result, "files_written", None)
    if isinstance(files_written, list):
        return len(files_written)
    return 0


def _capture_export_completed(config: AppConfig, result: Any) -> None:
    telemetry.capture(
        "export_completed",
        waggle_version=__version__,
        properties={
            "success": True,
            "backend": config.backend,
            "embedding_mode": _telemetry_embedding_mode(config.model_name),
            "result_count_bucket": _telemetry_count_bucket(_export_result_count(result)),
        },
    )


def _run_init() -> int:
    from .utils import _BOLD, _CYAN

    print()
    print(_c(_BOLD, "waggle-mcp setup wizard"))
    print(_c(_CYAN, "─" * 40))

    clients = list(_CLIENT_WRITERS.keys())
    client = _prompt_choice("Which MCP client are you using?", clients)

    default_db = DEFAULT_DB_PATH
    db_path_raw = _prompt_path("Where should the database be stored?", default_db)
    db_path = str(Path(db_path_raw).expanduser().resolve())

    python_exe = _python_exe()
    print()

    writer = _CLIENT_WRITERS[client]
    try:
        config_file = writer(db_path, python_exe)
        _ok(f"Config written to {config_file}")
    except (OSError, ValidationFailure) as exc:
        _fail(f"Could not write config: {exc}")
        return 1

    if client == "Codex":
        try:
            agents_file = _write_codex_agents()
            _ok(f"Automatic memory instructions written to {agents_file}")
        except OSError as exc:
            _fail(f"Could not write AGENTS.md instructions: {exc}")
            return 1

    db_dir = Path(db_path).parent
    try:
        db_dir.mkdir(parents=True, exist_ok=True)
        _ok(f"Database directory ready at {db_dir}")
    except OSError as exc:
        _fail(f"Could not create database directory: {exc}")
        return 1

    enable_telemetry = _prompt_yes_no(
        "Help improve Waggle by sharing anonymous usage metrics?",
        default=False,
        details=(
            "  Collected: Waggle version, MCP client type, successful feature usage, "
            "errors, and performance buckets.\n"
            "  Never collected: conversations, memories, prompts, repository names, "
            "file paths, source code, or personal information."
        ),
    )
    telemetry_config = telemetry.enable() if enable_telemetry else telemetry.disable()
    if enable_telemetry:
        _ok(f"Anonymous telemetry enabled for installation {telemetry_config.installation_id}")
    else:
        _ok("Anonymous telemetry disabled")

    print(f"  {_c(_CYAN, chr(0x27A1))}  {_RESTART_HINTS[client]}")
    print()
    return 0


_APP: WaggleServer | None = None


def get_app(config: AppConfig | None = None) -> WaggleServer:
    global _APP
    if _APP is None:
        _APP = WaggleServer(config=config or AppConfig.from_env())
    return _APP


def run_http(config: AppConfig) -> None:
    app_server = get_app(config)
    http_app = create_http_application(app_server, config)
    uvicorn.run(http_app, host=config.http_host, port=config.http_port, log_level=config.log_level.lower())


def run_command(args: argparse.Namespace) -> None:
    from .utils import _assert_runtime_feature_parity

    _assert_runtime_feature_parity()
    args = _normalize_pull_strategy_args(args)
    command = args.command

    if command == "setup":
        try:
            sys.exit(_run_setup(args))
        except ValidationFailure as exc:
            _emit_cli_error("validation_error", str(exc), {})
            sys.exit(1)
    if command == "demo":
        try:
            sys.exit(_run_demo(args))
        except Exception as exc:
            _emit_cli_error("internal_error", str(exc), {"type": type(exc).__name__})
            sys.exit(1)
    memory_commands = {
        "bootstrap": _run_bootstrap,
        "search": _run_search,
        "stats": _run_stats,
        "timeline": _run_timeline,
        "inspect-node": _run_inspect_node,
    }
    if command in memory_commands:
        try:
            sys.exit(memory_commands[command](AppConfig.from_env(), args))
        except ValidationFailure as exc:
            _emit_cli_error("validation_error", str(exc), {})
            sys.exit(1)
        except Exception as exc:
            _emit_cli_error("internal_error", str(exc), {"type": type(exc).__name__})
            sys.exit(1)
    if command == "uninstall-hooks":
        sys.exit(_run_uninstall_hooks())
    if command == "init":
        sys.exit(_run_init())
    if command == "claude-self-host":
        sys.exit(_run_claude_self_host_guide(args))
    if command == "doctor":
        config = AppConfig.from_env()
        sys.exit(_run_admin_command(config, args))

    config = AppConfig.from_env()
    graph_editor = command in {"edit-graph", "view-graph", "ui", "graph-studio", "open-studio"}
    if graph_editor:
        print_startup_banner(config, args)
    configure_startup_logging(config)
    handler = _run_graph_editor_command if graph_editor else _run_admin_command
    try:
        exit_code = handler(config, args)
    except ValidationFailure as exc:
        _emit_cli_error("validation_error", str(exc), {})
        sys.exit(1)
    except WaggleError as exc:
        _emit_cli_error(exc.code, str(exc), {"status_code": exc.status_code})
        sys.exit(2)
    except Exception as exc:
        _emit_cli_error("internal_error", str(exc), {"type": type(exc).__name__})
        sys.exit(3)
    sys.exit(exit_code or 0)
