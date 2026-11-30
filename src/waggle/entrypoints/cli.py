"""Parse CLI commands before loading the graph and transport implementations."""

from __future__ import annotations

import argparse
import json
import sys

from waggle import __version__, telemetry
from waggle.defaults import ABHI_MERGE_STRATEGIES, DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_FILES
from waggle.errors import ValidationFailure

_FEATURES_GUIDE = """\
waggle-mcp feature guide
========================

Core graph workflow
-------------------
1. Ingest memory
   - observe_conversation : extract structured facts/decisions from a finished turn
   - decompose_and_store  : split long content into linked atomic nodes
   - store_node           : save one standalone node directly
   - store_edge           : connect nodes explicitly when relationship is known

2. Retrieve context
   - query_graph          : semantic retrieval over nodes plus graph/replay/fusion context
   - get_related          : walk outward from one node to inspect connected context
   - get_node_history     : inspect one node's evidence, validity, and linked context
   - timeline             : see recent graph events chronologically
   - prime_context        : build a compact briefing for a new model/session

3. Resolve conflicts
   - list_conflicts       : list contradiction/update edges
   - resolve_conflict     : mark a conflict as resolved without deleting history

4. Export / handoff  (git-vocabulary)
   - commit                : snapshot memory to a portable .abhi file (waggle commit)
   - checkpoint-context    : scoped handoff checkpoint for session/app switches
   - pull                  : load a .abhi file into the graph (waggle pull)
   - push                  : upload to Google Drive (waggle push)
   - diff                  : compare two .abhi files (waggle diff)
   - merge                 : three-way merge .abhi files (waggle merge)
   - fsck                  : validate an .abhi file (waggle fsck)
   - show                  : inspect an .abhi file without importing (waggle show)
   - grep                  : query an .abhi file (waggle grep)
   - export_markdown_vault : export one-file-per-node markdown for manual editing
   - import_markdown_vault : re-import edited markdown vault files
   - export_graph_html     : interactive graph visualization

5. Inspect the graph
   - get_stats            : node/edge counts and high-level graph stats
   - list_context_scopes  : available project / agent / session scopes
   - get_topics           : topic clusters via community detection
   - graph_diff           : recently changed nodes and edges

Important behavior
------------------
- store_node alone does not create edges.
- Edges come from:
  - explicit store_edge calls
  - observe_conversation extraction
  - decompose_and_store inferred structure
  - automatic contradiction/update detection in some cases
- The graph-aware tools are what bring connected context back to the model:
  - query_graph
  - get_related
  - get_node_history
  - prime_context
  - commit (waggle commit — snapshot memory to .abhi)

Common workflows
----------------
- Quick setup:
  waggle-mcp setup --yes

- Start the MCP server:
  waggle-mcp serve

- Export a handoff bundle:
  waggle-mcp export-context-bundle --mode query --query "why did we choose PostgreSQL?"

- Checkpoint the current context before switching sessions/apps:
  waggle-mcp checkpoint-context --project MCP --session-id thread-123 --output ./handoff.abhi

- Resume from a portable checkpoint when scoped DB recall is cold:
  waggle-mcp pull ./handoff.abhi

- Edit memory as markdown:
  waggle-mcp export-markdown-vault --root-path ./vault
  waggle-mcp import-markdown-vault --root-path ./vault
"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="waggle-mcp",
        description=(
            "Persistent graph memory for MCP-compatible AI clients. "
            "Use 'waggle-mcp features' for a detailed guide to ingestion, graph retrieval, "
            "conflict handling, and export workflows."
        ),
        epilog="Examples: 'waggle-mcp setup --yes', 'waggle-mcp serve', 'waggle-mcp features'.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--quiet", dest="global_quiet", action="store_true", help="Suppress startup banners and messages."
    )
    quiet_parent = argparse.ArgumentParser(add_help=False)
    quiet_parent.add_argument("--quiet", action="store_true", help="Suppress startup banners and messages.")
    subparsers = parser.add_subparsers(dest="command")
    serve = subparsers.add_parser(
        "serve",
        parents=[quiet_parent],
        help="Run the MCP server using the configured stdio or HTTP transport.",
    )
    serve.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default=None,
        help="Override WAGGLE_TRANSPORT for this run.",
    )
    graph_editor = subparsers.add_parser(
        "edit-graph",
        parents=[quiet_parent],
        help="Launch the visual graph editor in a browser window.",
        description=(
            "Start the Waggle HTTP app for local graph editing and open /graph in the browser by default. "
            "Use this for mouse-and-keyboard graph editing: add, remove, connect, reposition, import, and export."
        ),
    )
    graph_editor.add_argument("--host", default="127.0.0.1")
    graph_editor.add_argument("--port", type=int, default=8686)
    graph_editor.add_argument("--open", action=argparse.BooleanOptionalAction, default=True)

    graph_viewer = subparsers.add_parser(
        "view-graph",
        parents=[quiet_parent],
        help="Launch the visual graph viewer/editor in a browser window.",
        description="Alias for edit-graph. Starts the local graph UI and opens it in the browser by default.",
    )
    graph_viewer.add_argument("--host", default="127.0.0.1")
    graph_viewer.add_argument("--port", type=int, default=8686)
    graph_viewer.add_argument("--open", action=argparse.BooleanOptionalAction, default=True)

    graph_ui = subparsers.add_parser(
        "ui",
        parents=[quiet_parent],
        help="Launch the local graph UI in the browser.",
        description="Alias for edit-graph. Starts the localhost Graph Studio and opens it by default.",
    )
    graph_ui.add_argument("--host", default="127.0.0.1")
    graph_ui.add_argument("--port", type=int, default=8686)
    graph_ui.add_argument("--open", action=argparse.BooleanOptionalAction, default=True)

    graph_studio = subparsers.add_parser(
        "graph-studio",
        parents=[quiet_parent],
        help="Alias for the local Graph Studio browser UI.",
        description="Alias for ui/edit-graph. Starts the localhost Graph Studio and opens it by default.",
    )
    graph_studio.add_argument("--host", default="127.0.0.1")
    graph_studio.add_argument("--port", type=int, default=8686)
    graph_studio.add_argument("--open", action=argparse.BooleanOptionalAction, default=True)

    open_studio = subparsers.add_parser(
        "open-studio",
        parents=[quiet_parent],
        help="Alias for graph-studio.",
        description="Alias for graph-studio/ui/edit-graph. Starts the localhost Graph Studio and opens it by default.",
    )
    open_studio.add_argument("--host", default="127.0.0.1")
    open_studio.add_argument("--port", type=int, default=8686)
    open_studio.add_argument("--open", action=argparse.BooleanOptionalAction, default=True)

    create_tenant = subparsers.add_parser(
        "create-tenant", help="Create or update a tenant record in the active backend."
    )
    create_tenant.add_argument("--tenant-id", required=True)
    create_tenant.add_argument("--name", default="")

    create_api_key = subparsers.add_parser("create-api-key", help="Issue an API key for a tenant.")
    create_api_key.add_argument("--tenant-id", required=True)
    create_api_key.add_argument("--name", default="")
    create_api_key.add_argument("--expires-in-days", type=int, default=0)
    create_api_key.add_argument("--created-by", default="")
    create_api_key.add_argument("--scopes", default="graph:read,graph:write,admin:read,admin:write")

    claude_self_host = subparsers.add_parser(
        "claude-self-host",
        help="Print the self-hosted Claude web/mobile connector setup commands.",
        description=(
            "Print a guide for running Waggle locally over HTTP, creating an API key, "
            "and connecting Claude web/mobile through a user-owned HTTPS tunnel."
        ),
    )
    claude_self_host.add_argument("--tenant-id", default="local-default")
    claude_self_host.add_argument("--db-path", default="")
    claude_self_host.add_argument("--host", default="127.0.0.1")
    claude_self_host.add_argument("--port", type=int, default=8080)
    claude_self_host.add_argument("--tunnel-url", default="https://<user-owned-tunnel-domain>")
    claude_self_host.add_argument(
        "--create-key",
        action="store_true",
        help="Deprecated compatibility flag; the guide prints the create-api-key command instead.",
    )
    claude_self_host.add_argument("--key-name", default="claude-self-hosted")
    claude_self_host.add_argument("--scopes", default="graph:read,graph:write")
    claude_self_host.add_argument(
        "--tunnel-provider",
        choices=["generic", "cloudflare", "ngrok", "tailscale"],
        default="generic",
        help="Include a tunnel command example for a common provider.",
    )

    list_api_keys = subparsers.add_parser("list-api-keys", help="List API keys for a tenant.")
    list_api_keys.add_argument("--tenant-id", required=True)

    revoke_api_key = subparsers.add_parser("revoke-api-key", help="Revoke an API key.")
    revoke_api_key.add_argument("--api-key-id", required=True)
    revoke_api_key.add_argument("--tenant-id", default="")

    retention_status = subparsers.add_parser("retention-status", help="Show the active retention policy for a tenant.")
    retention_status.add_argument("--tenant-id", default="")

    set_retention = subparsers.add_parser("set-retention", help="Create or update the retention policy for a tenant.")
    set_retention.add_argument("--tenant-id", default="")
    set_retention.add_argument("--enabled", action=argparse.BooleanOptionalAction, default=None)
    set_retention.add_argument("--days", type=int, default=None)
    set_retention.add_argument("--interval-hours", type=int, default=None)

    prune_retention = subparsers.add_parser("prune-retention", help="Run retention pruning immediately for a tenant.")
    prune_retention.add_argument("--tenant-id", default="")
    prune_retention.add_argument("--batch-size", type=int, default=1000)

    list_retention_runs = subparsers.add_parser(
        "list-retention-runs", help="List recent retention prune runs for a tenant."
    )
    list_retention_runs.add_argument("--tenant-id", default="")
    list_retention_runs.add_argument("--limit", type=int, default=20)

    list_audit_events = subparsers.add_parser("list-audit-events", help="List recent audit events for a tenant.")
    list_audit_events.add_argument("--tenant-id", default="")
    list_audit_events.add_argument("--limit", type=int, default=100)
    list_audit_events.add_argument("--type", dest="event_type", default="")
    list_audit_events.add_argument("--actor-id", default="")
    list_audit_events.add_argument("--resource-id", default="")
    list_audit_events.add_argument("--resource-type", default="")
    list_audit_events.add_argument("--status", default="")

    migrate_sqlite = subparsers.add_parser(
        "migrate-sqlite", help="Export a SQLite graph and import it into the configured Neo4j backend."
    )
    migrate_sqlite.add_argument("--db-path", required=True)
    migrate_sqlite.add_argument("--tenant-id", required=True)

    export_abhi = subparsers.add_parser(
        "export",
        help="Export the current memory graph in a portable format. (alias: commit)",
    )
    export_abhi.add_argument("--output", dest="output_path", default=None)
    export_abhi.add_argument("--project", default="")
    export_abhi.add_argument("--agent-id", default="")
    export_abhi.add_argument("--session-id", default="")
    export_abhi.add_argument("--scope", choices=["all", "project", "session", "since-date"], default="all")
    export_abhi.add_argument("--since-date", default="")
    export_abhi.add_argument("--include-embeddings", action=argparse.BooleanOptionalAction, default=True)
    export_abhi.add_argument("--encrypt", action="store_true")
    export_abhi.add_argument("--sign", action="store_true")
    export_abhi.add_argument("--signing-key-dir", default="~/.waggle/keys")
    export_abhi.add_argument("--redact", dest="redact_patterns", action="append", default=[])
    export_abhi.add_argument("--passphrase-env", default="")
    export_abhi.add_argument("--strict-export", action="store_true")
    export_abhi.add_argument("--include-deps", action="store_true")
    export_abhi.add_argument(
        "--force", action="store_true", help="Export even if transcript secret scan finds likely credentials or tokens."
    )

    commit_abhi = subparsers.add_parser(
        "commit",
        help="Snapshot the current memory graph to a portable .abhi file. (waggle commit)",
        description=(
            "Save the current memory graph as a portable .abhi file — like git commit for your AI context. "
            "The output file can be shared, diffed, merged, and pulled into any Waggle-enabled client."
        ),
    )
    commit_abhi.add_argument("--output", dest="output_path", default=None)
    commit_abhi.add_argument("--project", default="")
    commit_abhi.add_argument("--agent-id", default="")
    commit_abhi.add_argument("--session-id", default="")
    commit_abhi.add_argument("--scope", choices=["all", "project", "session", "since-date"], default="all")
    commit_abhi.add_argument("--since-date", default="")
    commit_abhi.add_argument("--include-embeddings", action=argparse.BooleanOptionalAction, default=True)
    commit_abhi.add_argument("--encrypt", action="store_true")
    commit_abhi.add_argument("--sign", action="store_true")
    commit_abhi.add_argument("--signing-key-dir", default="~/.waggle/keys")
    commit_abhi.add_argument("--redact", dest="redact_patterns", action="append", default=[])
    commit_abhi.add_argument("--passphrase-env", default="")
    commit_abhi.add_argument("--strict-export", action="store_true")
    commit_abhi.add_argument("--include-deps", action="store_true")
    commit_abhi.add_argument(
        "--force", action="store_true", help="Commit even if transcript secret scan finds likely credentials or tokens."
    )

    checkpoint_context = subparsers.add_parser(
        "checkpoint-context",
        help="Create a scoped .abhi checkpoint for context-switch handoff.",
        description=(
            "Checkpoint the current project/session context to a portable .abhi file before switching "
            "sessions or apps. This is a thin wrapper around the existing scoped export flow: keep SQLite "
            "as the live store, use .abhi as the portable handoff artifact."
        ),
    )
    checkpoint_context.add_argument("--output", dest="output_path", default=None)
    checkpoint_context.add_argument("--project", default="")
    checkpoint_context.add_argument("--agent-id", default="")
    checkpoint_context.add_argument("--session-id", default="")
    checkpoint_context.add_argument("--scope", choices=["project", "session", "all", "since-date"], default="")
    checkpoint_context.add_argument("--since-date", default="")
    checkpoint_context.add_argument("--include-embeddings", action=argparse.BooleanOptionalAction, default=True)
    checkpoint_context.add_argument("--encrypt", action="store_true")
    checkpoint_context.add_argument("--sign", action="store_true")
    checkpoint_context.add_argument("--signing-key-dir", default="~/.waggle/keys")
    checkpoint_context.add_argument("--redact", dest="redact_patterns", action="append", default=[])
    checkpoint_context.add_argument("--passphrase-env", default="")
    checkpoint_context.add_argument("--strict-export", action="store_true")
    checkpoint_context.add_argument("--include-deps", action="store_true")
    checkpoint_context.add_argument(
        "--force",
        action="store_true",
        help="Checkpoint even if transcript secret scan finds likely credentials or tokens.",
    )

    clear_session = subparsers.add_parser(
        "clear-session",
        help="Delete all graph memory data for one session.",
    )
    clear_session.add_argument("--session-id", required=True)
    clear_session.add_argument("--yes", action="store_true", help="Confirm the destructive clear operation.")
    clear_session.add_argument(
        "--dry-run", action="store_true", help="Preview the clear operation without deleting data."
    )

    clear_project = subparsers.add_parser(
        "clear-project",
        help="Delete all graph memory data for one project/repository scope.",
    )
    clear_project.add_argument("--project", required=True)
    clear_project.add_argument("--yes", action="store_true", help="Confirm the destructive clear operation.")
    clear_project.add_argument(
        "--dry-run", action="store_true", help="Preview the clear operation without deleting data."
    )

    clear_all = subparsers.add_parser(
        "clear-all",
        help="Delete all graph memory data for the current tenant.",
    )
    clear_all.add_argument("--yes", action="store_true", help="Confirm the destructive clear operation.")
    clear_all.add_argument("--dry-run", action="store_true", help="Preview the clear operation without deleting data.")

    import_abhi = subparsers.add_parser(
        "import",
        help="Import a portable memory file into the active backend. (alias: pull <local-file>)",
    )
    import_abhi.add_argument("input_path", nargs="?")
    import_abhi.add_argument("--input", dest="input_path_flag", default="")
    import_abhi.add_argument("--namespace", default="")
    import_abhi.add_argument(
        "--merge-strategy", choices=["skip-existing", "overwrite", "branch"], default="skip-existing"
    )
    import_abhi.add_argument("--verify-signature", action="store_true")
    import_abhi.add_argument("--read-only", action="store_true")
    import_abhi.add_argument("--reembed-on-mismatch", action="store_true")
    import_abhi.add_argument("--passphrase-env", default="")

    validate_abhi = subparsers.add_parser(
        "validate",
        help="Validate a portable .abhi memory file. (alias: fsck)",
    )
    validate_abhi.add_argument("--input", dest="input_path", required=True)
    validate_abhi.add_argument("--passphrase-env", default="")

    fsck_abhi = subparsers.add_parser(
        "fsck",
        help="Verify integrity of an .abhi memory file. (waggle fsck)",
        description=(
            "Verify the integrity hash, schema compliance, and constraint satisfaction of an .abhi file "
            "without importing it — like git fsck for your memory graph."
        ),
    )
    fsck_abhi.add_argument("--input", dest="input_path", required=True)
    fsck_abhi.add_argument("--passphrase-env", default="")

    inspect_abhi = subparsers.add_parser(
        "inspect",
        help="Inspect an .abhi memory file without importing it. (alias: show)",
    )
    inspect_abhi.add_argument("--input", dest="input_path", required=True)
    inspect_abhi.add_argument("--passphrase-env", default="")

    show_abhi = subparsers.add_parser(
        "show",
        help="Inspect an .abhi memory file without importing it. (waggle show)",
        description=(
            "Show summary stats, node/edge type breakdowns, and metadata counts for an .abhi file "
            "without loading it into the graph — like git show for a commit object."
        ),
    )
    show_abhi.add_argument("--input", dest="input_path", required=True)
    show_abhi.add_argument("--passphrase-env", default="")

    diff_abhi = subparsers.add_parser(
        "diff",
        help="Compare two .abhi memory files.",
    )
    diff_abhi.add_argument("input_path_a", nargs="?")
    diff_abhi.add_argument("input_path_b", nargs="?")
    diff_abhi.add_argument("--file-a", dest="input_path_a_flag", default="")
    diff_abhi.add_argument("--file-b", dest="input_path_b_flag", default="")

    merge_abhi = subparsers.add_parser(
        "merge",
        help="Three-way merge .abhi memory files.",
    )
    merge_abhi.add_argument("left_input_path", nargs="?")
    merge_abhi.add_argument("right_input_path", nargs="?")
    merge_abhi.add_argument("--base", dest="base_input_path", default="")
    merge_abhi.add_argument("--left", dest="left_input_path_flag", default="")
    merge_abhi.add_argument("--right", dest="right_input_path_flag", default="")
    merge_abhi.add_argument("--output", dest="output_path", required=True)
    merge_abhi.add_argument(
        "--merge-strategy", choices=["prefer_right", "prefer_left", "last_write_wins"], default="prefer_right"
    )

    query_abhi = subparsers.add_parser(
        "query",
        help="Execute a query against an .abhi memory file. (alias: grep)",
    )
    query_abhi.add_argument("--input", dest="input_path", required=True)
    query_abhi.add_argument("--query-id", default="")
    query_abhi.add_argument("--query-text", default="")
    query_abhi.add_argument("--passphrase-env", default="")

    grep_abhi = subparsers.add_parser(
        "grep",
        help="Search an .abhi memory file with a query. (waggle grep)",
        description=(
            "Execute a saved or ad hoc query against an .abhi file and return matching nodes — "
            "like git grep but for your memory graph."
        ),
    )
    grep_abhi.add_argument("--input", dest="input_path", required=True)
    grep_abhi.add_argument("--query-id", default="")
    grep_abhi.add_argument("--query-text", default="")
    grep_abhi.add_argument("--passphrase-env", default="")

    load_abhi_chunks = subparsers.add_parser(
        "load-chunks",
        help="Load selected or query-relevant chunks from an .abhi memory file.",
    )
    load_abhi_chunks.add_argument("--input", dest="input_path", required=True)
    load_abhi_chunks.add_argument("--chunk-id", dest="chunk_ids", action="append", default=[])
    load_abhi_chunks.add_argument("--query-id", default="")
    load_abhi_chunks.add_argument("--query-text", default="")
    load_abhi_chunks.add_argument("--passphrase-env", default="")

    push_abhi = subparsers.add_parser(
        "push",
        help="Export the current graph to .abhi and upload it to Google Drive.",
    )
    push_abhi.add_argument("--drive", action="store_true")
    push_abhi.add_argument("--output", dest="output_path", default=None)
    push_abhi.add_argument("--project", default="")
    push_abhi.add_argument("--agent-id", default="")
    push_abhi.add_argument("--session-id", default="")
    push_abhi.add_argument("--scope", choices=["all", "project", "session", "since-date"], default="all")
    push_abhi.add_argument("--since-date", default="")
    push_abhi.add_argument("--include-embeddings", action=argparse.BooleanOptionalAction, default=True)
    push_abhi.add_argument("--encrypt", action=argparse.BooleanOptionalAction, default=True)
    push_abhi.add_argument("--passphrase-env", default="")
    push_abhi.add_argument(
        "--force",
        action="store_true",
        help="Export/upload even if transcript secret scan finds likely credentials or tokens.",
    )
    push_abhi.add_argument("--folder-id", default="")
    push_abhi.add_argument("--remote-name", default="")
    push_abhi.add_argument("--client-secret-path", default="~/.waggle/google-client-secret.json")
    push_abhi.add_argument("--token-path", default="")
    push_abhi.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=True)

    pull_abhi = subparsers.add_parser(
        "pull",
        help="Download a Google Drive .abhi file and merge it into the current graph.",
    )
    pull_abhi.add_argument("file_ref")
    pull_abhi.add_argument("--folder-id", default="")
    pull_abhi.add_argument("--download-path", default="")
    pull_abhi.add_argument("--merged-output", default="")
    pull_abhi.add_argument("--passphrase-env", default="")
    pull_abhi.add_argument("--client-secret-path", default="~/.waggle/google-client-secret.json")
    pull_abhi.add_argument("--token-path", default="")
    pull_abhi.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=True)
    pull_abhi.add_argument("--namespace", default="")
    pull_abhi.add_argument(
        "--merge-strategy",
        choices=[
            *ABHI_MERGE_STRATEGIES,
            "skip-existing",
            "overwrite",
            "branch",
        ],
        default=None,
        help=(
            "Conflict strategy used when merging local memory with the "
            "downloaded Drive document. Legacy import values are deprecated; "
            "use --import-strategy for those."
        ),
    )
    pull_abhi.add_argument(
        "--import-strategy",
        choices=["skip-existing", "overwrite", "branch"],
        default=None,
        help="Strategy used to import the merged document into the active graph.",
    )
    pull_abhi.add_argument("--verify-signature", action="store_true")
    pull_abhi.add_argument("--read-only", action="store_true")
    pull_abhi.add_argument("--reembed-on-mismatch", action="store_true")

    share_abhi = subparsers.add_parser(
        "share",
        help="Create an anyone-with-link share URL for a Google Drive file.",
    )
    share_abhi.add_argument("file_ref")
    share_abhi.add_argument("--folder-id", default="")
    share_abhi.add_argument("--client-secret-path", default="~/.waggle/google-client-secret.json")
    share_abhi.add_argument("--token-path", default="")
    share_abhi.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=True)

    export_context_bundle = subparsers.add_parser(
        "export-context-bundle",
        help="Export a markdown/json context package for another model or conversation.",
        description=(
            "Build a portable context bundle from the graph. "
            "Use mode=query for question-focused handoff, mode=prime for a fresh-session brief, "
            "and mode=graph for a broader graph export."
        ),
    )
    export_context_bundle.add_argument("--mode", choices=["prime", "query", "graph"], default="prime")
    export_context_bundle.add_argument("--query", default="")
    export_context_bundle.add_argument("--project", default="")
    export_context_bundle.add_argument("--agent-id", default="")
    export_context_bundle.add_argument("--session-id", default="")
    export_context_bundle.add_argument("--max-nodes", type=int, default=25)
    export_context_bundle.add_argument("--max-depth", type=int, default=2)
    export_context_bundle.add_argument("--retrieval-mode", choices=["graph", "verbatim", "hybrid"], default="graph")
    export_context_bundle.add_argument("--format", choices=["markdown", "json", "both"], default="both")
    export_context_bundle.add_argument("--output-path", default=None)
    export_context_bundle.add_argument("--include-edges", action=argparse.BooleanOptionalAction, default=True)
    export_context_bundle.add_argument("--include-timestamps", action=argparse.BooleanOptionalAction, default=True)
    export_context_bundle.add_argument("--include-source-prompt", action=argparse.BooleanOptionalAction, default=False)
    export_context_bundle.add_argument("--audience", choices=["llm", "human"], default="llm")

    export_markdown_vault = subparsers.add_parser(
        "export-markdown-vault",
        help="Export graph memory as an Obsidian-style markdown vault.",
    )
    export_markdown_vault.add_argument("--root-path", required=True)
    export_markdown_vault.add_argument("--project", default="")
    export_markdown_vault.add_argument("--agent-id", default="")
    export_markdown_vault.add_argument("--session-id", default="")

    import_markdown_vault = subparsers.add_parser(
        "import-markdown-vault",
        help="Import an edited markdown vault back into the graph.",
    )
    import_markdown_vault.add_argument("--root-path", required=True)

    backfill_windows = subparsers.add_parser(
        "backfill-windows",
        help="Retroactively assign legacy nodes to context windows grouped by project/session.",
    )
    backfill_windows.add_argument(
        "--dry-run",
        action="store_true",
        help="Show backfill stats without assigning nodes or creating windows.",
    )

    ingest_transcript_handoff = subparsers.add_parser(
        "ingest-transcript-handoff",
        help="Ingest a full session transcript as a rollover handoff, extract memory, export a context bundle, and emit a session checkpoint.",
        description=(
            "Client-triggered rollover handoff: pass the full ordered transcript as JSON, "
            "Waggle stores all messages as transcript provenance, extracts durable memory from "
            "logical user->assistant turns, exports a session-scoped context bundle, and emits a session-scoped .abhi checkpoint. "
            "Supported backend: SQLite only in v1. Neo4j support is deferred."
        ),
    )
    ingest_transcript_handoff.add_argument(
        "--input",
        default="-",
        metavar="PATH_OR_DASH",
        help="Path to the JSON transcript file, or '-' to read from stdin (default: stdin).",
    )
    ingest_transcript_handoff.add_argument("--project", default="", help="Scope override: project name.")
    ingest_transcript_handoff.add_argument("--agent-id", default="", help="Scope override: agent identifier.")
    ingest_transcript_handoff.add_argument("--session-id", default="", help="Scope override: session identifier.")
    ingest_transcript_handoff.add_argument("--output-path", default=None, help="Optional export output path prefix.")
    ingest_transcript_handoff.add_argument(
        "--export-format",
        choices=["markdown", "json", "both"],
        default="both",
        help="Export format for the post-ingestion context bundle (default: both).",
    )
    ingest_transcript_handoff.add_argument(
        "--max-nodes",
        type=int,
        default=25,
        help="Maximum nodes included in the exported context bundle (default: 25).",
    )
    ingest_transcript_handoff.add_argument(
        "--max-input-bytes",
        type=int,
        default=16 * 1024 * 1024,
        help="Hard input-size cap in bytes (default: 16 MiB). Oversized payloads fail with exit code 1.",
    )

    setup = subparsers.add_parser(
        "setup",
        help="Non-interactive one-line setup — auto-patch supported MCP clients.",
        description=(
            "Patch supported MCP client config files without prompts. "
            "By default, --clients auto updates detected clients; use --yes to run from install scripts."
        ),
    )
    setup.add_argument(
        "--yes",
        action="store_true",
        help="Confirm non-interactive setup. Required unless --dry-run is used.",
    )
    setup.add_argument(
        "--clients",
        default="auto",
        help=(
            "Comma-separated clients to configure, or 'auto'. "
            "Supported: codex, claude-desktop, cursor, gemini, antigravity, other."
        ),
    )
    setup.add_argument("--db", default="", help="Database path. Default: ~/.waggle/waggle.db")
    setup.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="Embedding model for client env. Use 'deterministic' for offline-safe startup.",
    )
    setup.add_argument(
        "--project-instructions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write supported project instruction files, currently Codex AGENTS.md.",
    )
    setup.add_argument("--dry-run", action="store_true", help="Show what would change without writing files.")
    setup.add_argument("--run-doctor", action=argparse.BooleanOptionalAction, default=True)
    setup.add_argument(
        "--hooks",
        default="auto",
        help=(
            "Which hook-capable tools to install automatic memory hooks for: "
            "'auto' (all detected, currently Claude Code), 'none', or a comma-separated "
            "list (currently supported: claude-code)."
        ),
    )
    setup.add_argument(
        "--no-hooks",
        action="store_true",
        help="Deprecated alias for --hooks none. Skip all hook installation.",
    )
    setup.add_argument(
        "--telemetry",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable or disable anonymous telemetry during setup. Default: leave current setting unchanged.",
    )

    subparsers.add_parser("init", help="Interactive setup wizard — configure an MCP client to use waggle-mcp.")
    subparsers.add_parser(
        "features",
        help="Explain the main tools, graph workflows, and how connected context reaches the model.",
        description="Print a detailed guide to the waggle-mcp feature surface.",
    )
    doctor = subparsers.add_parser(
        "doctor",
        help="Check your Waggle installation: config files, embedding model status, DB path, and common mistakes.",
        description=(
            "Inspect the waggle-mcp environment and surface any configuration issues before they become runtime errors. "
            "Checks: config file locations per MCP client, embedding model cache, DB path writability, "
            "WAGGLE_STARTUP_MODE, stdout encoding (Windows), and known API gotchas."
        ),
    )
    doctor.add_argument(
        "--fix", action="store_true", help="Re-embed stale transcript/node rows to the current model ID."
    )
    doctor.add_argument(
        "--json",
        "--as-json",
        dest="json_output",
        action="store_true",
        help="Print a machine-readable JSON report instead of the human-readable doctor output.",
    )

    demo_cmd = subparsers.add_parser(
        "demo",
        help="Run a 60-second local demo with a pre-loaded example graph. No MCP client required.",
        description=(
            "Import the bundled example graph into a temporary SQLite DB, "
            "run 4 scripted queries, and print results. Uses WAGGLE_MODEL=deterministic by default "
            "for instant startup. Pass --with-embeddings to use the real sentence-transformers model."
        ),
    )
    demo_cmd.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Use the real sentence-transformers model instead of deterministic mode.",
    )

    bootstrap_cmd = subparsers.add_parser(
        "bootstrap",
        help="Seed project memory from high-signal repository files.",
        description=(
            "Scan README/docs/config/git metadata and store concise project-memory nodes so a fresh agent "
            "can answer repository-context questions immediately. Source files are not scanned by default."
        ),
    )
    bootstrap_cmd.add_argument(
        "path", nargs="?", default=".", help="Repository path to bootstrap. Default: current directory."
    )
    bootstrap_cmd.add_argument("--project", default="", help="Project scope name. Default: repository folder name.")
    bootstrap_cmd.add_argument("--agent-id", default="waggle-bootstrap")
    bootstrap_cmd.add_argument("--session-id", default="repository-bootstrap")
    bootstrap_cmd.add_argument("--db", default="", help="Database path. Default: WAGGLE_DB_PATH or ~/.waggle/waggle.db")
    bootstrap_cmd.add_argument(
        "--model", default="", help="Embedding model override. Use deterministic for fast local bootstrap."
    )
    bootstrap_cmd.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES)
    bootstrap_cmd.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES)
    bootstrap_cmd.add_argument("--include-git", action=argparse.BooleanOptionalAction, default=True)
    bootstrap_cmd.add_argument(
        "--dry-run", action="store_true", help="Show what would be stored without writing memory."
    )

    search_cmd = subparsers.add_parser(
        "search",
        help="Search project memory from the terminal.",
        description=(
            "Run Waggle retrieval without opening an MCP client. Useful after 'waggle-mcp bootstrap' "
            "or when checking whether project decisions were remembered."
        ),
    )
    search_cmd.add_argument("query", help="Search query.")
    search_cmd.add_argument("--project", default="", help="Project scope filter.")
    search_cmd.add_argument("--agent-id", default="", help="Agent/client scope filter.")
    search_cmd.add_argument("--session-id", default="", help="Session scope filter.")
    search_cmd.add_argument("--db", default="", help="Database path. Default: WAGGLE_DB_PATH or ~/.waggle/waggle.db")
    search_cmd.add_argument(
        "--model", default="", help="Embedding model override. Use deterministic for fast local search."
    )
    search_cmd.add_argument("--max-nodes", type=int, default=8)
    search_cmd.add_argument("--max-depth", type=int, default=2)
    search_cmd.add_argument("--mode", choices=["graph", "verbatim", "hybrid"], default="hybrid")
    search_cmd.add_argument("--json", "--as-json", dest="json_output", action="store_true")

    stats_cmd = subparsers.add_parser(
        "stats",
        help="Show local project-memory statistics.",
        description="Inspect node/edge counts, memory scopes, node types, and recent memories from the terminal.",
    )
    stats_cmd.add_argument("--db", default="", help="Database path. Default: WAGGLE_DB_PATH or ~/.waggle/waggle.db")
    stats_cmd.add_argument(
        "--model", default="", help="Embedding model override. Use deterministic for fast local stats."
    )
    stats_cmd.add_argument("--json", "--as-json", dest="json_output", action="store_true")

    timeline_cmd = subparsers.add_parser(
        "timeline",
        help="Show recent memory events in time order.",
        description=(
            "Inspect recent memory changes, optionally focused around a query or node. "
            "Use this to see what a local coding agent is likely to remember about a project."
        ),
    )
    timeline_cmd.add_argument("--query", default="", help="Focus timeline around memories matching a query.")
    timeline_cmd.add_argument("--node-id", default="", help="Focus timeline around one node and its related graph.")
    timeline_cmd.add_argument("--db", default="", help="Database path. Default: WAGGLE_DB_PATH or ~/.waggle/waggle.db")
    timeline_cmd.add_argument(
        "--model", default="", help="Embedding model override. Use deterministic for fast local timeline."
    )
    timeline_cmd.add_argument("--limit", type=int, default=12)
    timeline_cmd.add_argument("--max-depth", type=int, default=2)
    timeline_cmd.add_argument(
        "--events",
        choices=["all", "created", "updated", "evidence", "edges"],
        default="all",
        help="Filter timeline event kinds. Default: all.",
    )
    timeline_cmd.add_argument("--include-evidence", action=argparse.BooleanOptionalAction, default=True)
    timeline_cmd.add_argument("--json", "--as-json", dest="json_output", action="store_true")

    inspect_node_cmd = subparsers.add_parser(
        "inspect-node",
        help="Inspect one memory node and its related graph context.",
        description=(
            "Show the full content, scope, metadata, evidence, related nodes, and edges for a memory node. "
            "Use node IDs from 'waggle-mcp search' or 'waggle-mcp timeline'."
        ),
    )
    inspect_node_cmd.add_argument("node_id", help="Memory node ID.")
    inspect_node_cmd.add_argument(
        "--db", default="", help="Database path. Default: WAGGLE_DB_PATH or ~/.waggle/waggle.db"
    )
    inspect_node_cmd.add_argument(
        "--model", default="", help="Embedding model override. Use deterministic for fast local inspect."
    )
    inspect_node_cmd.add_argument("--max-depth", type=int, default=1)
    inspect_node_cmd.add_argument("--full", action=argparse.BooleanOptionalAction, default=False)
    inspect_node_cmd.add_argument("--json", "--as-json", dest="json_output", action="store_true")

    telemetry_cmd = subparsers.add_parser(
        "telemetry",
        help="Manage opt-in anonymous usage telemetry.",
        description=(
            "Telemetry is disabled by default. These commands manage the local opt-in setting and "
            "show the exact anonymous payload shape Waggle may send when enabled."
        ),
    )
    telemetry_subcommands = telemetry_cmd.add_subparsers(dest="telemetry_command")
    telemetry_subcommands.add_parser("status", help="Show whether anonymous telemetry is enabled.")
    telemetry_subcommands.add_parser("enable", help="Enable anonymous telemetry for this installation.")
    telemetry_subcommands.add_parser("disable", help="Disable anonymous telemetry for this installation.")
    telemetry_subcommands.add_parser("show", help="Print an example sanitized telemetry payload.")

    subparsers.add_parser(
        "uninstall-hooks",
        help="Remove the Waggle managed hooks block from Claude Code settings.",
        description="Idempotent: removes the waggle-managed block from ~/.claude/settings.json if present.",
    )

    return parser


def _run_telemetry_command(args: argparse.Namespace) -> int:
    subcommand = getattr(args, "telemetry_command", None) or "status"
    if subcommand == "enable":
        config = telemetry.enable()
        print("Anonymous telemetry enabled.")
        print(f"Installation ID: {config.installation_id}")
        return 0
    if subcommand == "disable":
        config = telemetry.disable()
        print("Anonymous telemetry disabled.")
        print(f"Installation ID: {config.installation_id}")
        return 0
    if subcommand == "show":
        payload = telemetry.preview_payload(
            "memory_retrieved",
            waggle_version=__version__,
            properties={
                "client": "codex",
                "transport": "stdio",
                "backend": "sqlite",
                "embedding_mode": "local",
                "success": True,
                "duration_bucket": "100-500ms",
                "result_count_bucket": "1-5",
                "query": "never sent",
                "file_path": "never sent",
            },
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    if subcommand == "status":
        print(json.dumps(telemetry.status_payload(), indent=2, sort_keys=True))
        return 0
    raise ValidationFailure(f"Unsupported telemetry command: {subcommand}")


def main() -> None:
    if sys.platform == "win32":
        try:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            if hasattr(sys.stderr, "reconfigure"):
                sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = _build_parser().parse_args()
    args.quiet = getattr(args, "global_quiet", False) or getattr(args, "quiet", False)
    if args.command in (None, "serve"):
        from waggle.entrypoints.serve import serve

        serve(args)
        return
    if args.command == "features":
        print(_FEATURES_GUIDE)
        return
    if args.command == "telemetry":
        _run_telemetry_command(args)
        return

    from waggle.server.cli import run_command

    run_command(args)
