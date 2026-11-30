<p align="center">
  <strong>waggle-mcp</strong>
</p>

<p align="center">
  <strong>Persistent memory that remembers decisions, reasons, and contradictions across sessions.</strong><br/>
  Your AI forgets everything when the context window closes. Waggle gives it a graph-backed brain that persists.
</p>

<p align="center">
  <em>Not a code indexer. A conversational memory engine — it stores what you decided, why you decided it, and what changed, so the next session picks up where the last one left off.</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/waggle-mcp"><img src="https://img.shields.io/pypi/v/waggle-mcp?color=39d5cf&label=pypi" alt="PyPI"/></a>
  <a href="https://pepy.tech/projects/waggle-mcp"><img src="https://static.pepy.tech/personalized-badge/waggle-mcp?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads" alt="PyPI Downloads"/></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/MCP-compatible-brightgreen" alt="MCP compatible"/>
  <img src="https://img.shields.io/badge/license-Apache--2.0-black" alt="Apache-2.0"/>
  <img src="https://img.shields.io/badge/embeddings-local%2C%20no%20API%20key-orange" alt="Local embeddings"/>
</p>

---

## Quick Start

```bash
# Install globally (no venv needed)
pipx install waggle-mcp

# One-line setup — detects your MCP clients and writes config
waggle-mcp setup --yes

# Try a sample graph in a temporary database
waggle-mcp demo
```

*(No `pipx`? Run `brew install pipx && pipx ensurepath` first.)*

Run setup from your project directory. It configures detected clients, adds project instructions for Codex, and runs `doctor`. Use `--dry-run` to preview the changes or `--clients cursor` to select a client. When setup finds no supported client, it writes a manual configuration snippet to `~/waggle-mcp-config.json`. Restart your client after setup.

To check cross-session memory, ask your agent to remember a decision for this project. Open a new chat in the same project and ask why you made that decision. Both calls should use the same project identifier.

The [client installation guide](docs/install/README.md) also covers the bundled Codex plugin, the VS Code extension, Claude Code, and manual stdio configuration.

> **Windows users:** Run all commands with `python -X utf8` or set `PYTHONUTF8=1` to avoid `UnicodeEncodeError` from emoji in log output.

---

## WebMCP — use Waggle from your browser

**Shared project memory, governed by humans.**

Agent memory is often invisible to the people who depend on it: an agent can
retrieve stale context, silently replace a decision, or lose the reason a fact
changed. Waggle makes that memory a shared workspace. ChatGPT reads the same
authoritative project memory the human sees, agents propose corrections, and a
human decides exactly what becomes the new truth.

The [WebMCP adapter](apps/mcp/graph-ui/src/lib/webmcp.js) registers tools with
`document.modelContext.registerTool` in a compatible browser. The open Workspace
provides their scope and executes the calls. This browser integration is separate
from Waggle's installed MCP server; existing local users keep their current setup
and their local database. Opening the hosted demo does not connect to or upload
that database.

**[Open the live Workspace](https://waggle-webmcp.onrender.com/)** ·
**[Open Graph Studio](https://waggle-webmcp.onrender.com/graph)** ·
**[Challenge branch](https://github.com/Abhigyan-Shekhar/Waggle-mcp/tree/codex/waggle-webmcp)**

> **Challenge Demo:** The hosted experience is a seeded, isolated judge mode.
> It demonstrates Waggle's governance loop without setup; it is not a claim
> that the Render deployment itself uses local-first storage. The production
> demo uses ephemeral SQLite and may take 50 seconds or more to wake on
> Render's free tier. If state disappears after a restart or redeploy, the
> deterministic fixture is recreated automatically.

### Submission visuals

![Waggle Workspace showing shared project context, authoritative decisions, recent memories, and a live memory graph.](docs/assets/webmcp-submission/01-waggle-webmcp-cover.png)

| Human-governed proposal | Focused memory lineage |
|---|---|
| ![Waggle proposal review showing the exact human-approved SQLite decision frozen for later application by ChatGPT.](docs/assets/webmcp-submission/03-proposal-human-governance.png) | ![Waggle Graph Studio focused on current and previous memory workflow nodes connected by an updates edge.](docs/assets/webmcp-submission/04-graph-studio-lineage.png) |

![Human and ChatGPT meet in the Waggle Workspace, where WebMCP tools cross a human approval boundary before updating governed memory.](docs/assets/webmcp-submission/05-webmcp-architecture.png)

### See Waggle in action

1. Open the [Workspace](https://waggle-webmcp.onrender.com/) in ChatGPT's
   built-in browser with a model and account configuration that supports Site
   tools.
2. In the built-in browser address bar, open **Site tools → Available site
   tools** and confirm five Waggle tools are listed. The four governance tools
   remain the judged flow; `load_abhi_for_session` adds private, temporary
   browser-session memory. Tool availability depends on the browser, account,
   and model configuration; if none are listed, check the browser's Site-tool
   permissions and reload before continuing. Waggle's WebMCP
   integration is page-level; it is not installed from the plugin catalog.
3. Select **See Waggle in Action**. Starting or restarting the guide resets
   only your isolated browser session to the deterministic fixture.
4. Use each **Copy Prompt** action in the guide and send the prompt to ChatGPT.
   The guide advances only when the corresponding real WebMCP invocation or
   human-review event succeeds.
5. At the proposal step, edit the replacement to
   **“Use SQLite by default; Neo4j remains optional.”** and approve it. Waggle
   freezes that exact human-approved payload.
6. Ask ChatGPT to apply the approved proposal using its actual proposal ID.
   If browser security review blocks the call, manually select **Apply approved
   change** on the approved card and confirm the frozen value. This human action
   uses the same approval and freshness checks; it does not disable browser
   safeguards. Recall the decision again, then follow **Explore lineage in
   Graph Studio** to inspect the real `updates` edge and provenance.
7. Use **Restart demo** to reproduce the flow or **Exit demo** to leave the
   guide without resetting the workspace.

Exact judge prompts:

```text
Call the Waggle Site tool `get_project_brief` with `project_id`: `waggle-webmcp`. Use its result to catch me up; do not answer from chat history.
Call the Waggle Site tool `recall_memory` with `project_id`: `waggle-webmcp`, `query`: `storage architecture`, and `limit`: 5. Report the authoritative decision from the tool result.
Using the authoritative storage memory returned in the previous Waggle tool result, call the Waggle Site tool `propose_memory_change` for `project_id`: `waggle-webmcp`. Propose a local-first replacement, but do not change authoritative memory directly.
Call the Waggle Site tool `apply_approved_memory_change` with the `proposal_id` I approved in Waggle. Do not supply replacement content.
Call the Waggle Site tool `recall_memory` with `project_id`: `waggle-webmcp`, `query`: `storage architecture`, and `limit`: 5. Confirm the current authoritative decision from the tool result; do not answer from chat history.
```

The public project identifier used by the registered tools is
`waggle-webmcp`.

### Bring your own project memory (`.abhi`)

You do not need to upload a repository to get a brief. Waggle builds the brief
from a memory graph: goals, decisions, constraints, and open questions that have
already been recorded. Existing users can bring a portable `.abhi` graph into
the browser without connecting their local MCP server to the public site.

1. Open the Workspace and select **Load private .abhi**.
2. Choose your Waggle `.abhi` file. The current importer supports unencrypted
   schema 2.x files up to 700 KiB, with a 4 MiB expanded-data limit.
3. Confirm **Private session graph** appears and the memories/brief reflect
   your file. The import replaces the active tab's workspace view; it does not
   merge with the demo graph or affect other visitors.
4. Ask ChatGPT to call `get_project_brief` or `recall_memory` using the active
   workspace ID (`waggle-webmcp` on the hosted demo), not the original project
   name stored in your archive. Proposals and approvals now operate on this
   temporary imported copy.
5. Select **Reset Demo** when finished. It clears the private copy and restores
   the seeded demo for your session. Changes do not write back to your original
   `.abhi` file or local Waggle database.

You can also attach the file in chat and ask:

```text
Use Waggle's load_abhi_for_session Site tool to load the attached .abhi file into project waggle-webmcp for this browser session. Then call get_project_brief and catch me up from the imported memories.
```

The agent must be able to read the attachment bytes and pass them as base64;
the tool does not accept a local path or download URL. If attachment access is
unavailable, use **Load private .abhi** in the page.

**Privacy and lifetime:** this importer parses the file in the page and stores
the graph in the tab's `sessionStorage`, without uploading it to Waggle's
backend. It survives reloads; browser session restoration can also preserve it.
Use **Reset Demo** for explicit clearing—closing a ChatGPT conversation is not
a guaranteed deletion signal for the browser tab. Files attached to ChatGPT and
memories returned in tool calls are still shared with that AI service under its
own data policies. Browser storage is not encrypted by this importer.

### Human + agent loop

```mermaid
sequenceDiagram
    participant H as Human
    participant C as ChatGPT
    participant W as Waggle Workspace
    participant M as Governed Memory

    H->>C: Ask for project context
    C->>W: get_project_brief / recall_memory
    W->>M: Read current authority
    M-->>C: Memory + provenance
    H->>C: Ask for a correction proposal
    C->>W: propose_memory_change
    W-->>H: Pending proposal; memory unchanged
    H->>W: Edit & Approve exact payload
    H->>C: Apply the change I approved
    alt Site-tool application succeeds
        C->>W: apply_approved_memory_change
    else Browser blocks application
        H->>W: Manually confirm Apply approved change
    end
    W->>M: Create new authority + updates lineage
    H->>C: Recall the decision again
    C->>W: recall_memory
    M-->>C: Human-approved authoritative value
```

### Five WebMCP tools

| Tool | Input | Contract |
|---|---|---|
| `get_project_brief` | `project_id` | Returns a compact brief assembled from the authoritative goal, decisions, constraints, current state, and open questions visible in the Workspace. |
| `recall_memory` | `project_id`, `query`, optional `limit` | Searches Waggle's existing scoped graph retrieval and returns only current authoritative memories, with direct supersession provenance when present. |
| `propose_memory_change` | `project_id`, `memory_id`, `proposed_content`, optional `reason` and `evidence_ids` | Creates a pending, idempotent proposal for human review. It does not modify authoritative memory. |
| `apply_approved_memory_change` | `proposal_id` | Applies only an already approved proposal. The tool cannot provide replacement content or bypass the human boundary. |
| `load_abhi_for_session` | `project_id`, `file_name`, `content_base64` | Parses a portable graph locally and replaces this tab's active workspace with a temporary private copy; returns counts and a brief. |

The first four tools form the governance flow. The fifth supplies your own
memory graph. Keep the same Workspace tab open throughout the flow so recall,
proposal review, and application use the same state. A manually applied change
is a human action, not evidence that the native apply Site tool succeeded.

### Governance semantics

- **Human approval is the write boundary.** An agent may suggest a replacement,
  but only a human can approve or edit-and-approve it.
- **The approved payload is immutable.** Application accepts only the proposal
  ID, so the agent cannot alter what the human reviewed.
- **Stale proposals fail closed.** A proposal fingerprints its target version.
  If that memory changes before review or application, Waggle marks the
  proposal stale instead of overwriting newer truth.
- **History is preserved.** Application creates a new authoritative memory and
  a native `updates` edge to the previous, superseded memory. Normal recall
  excludes superseded and expired values.
- **Provenance remains inspectable.** Proposal author, human reviewer, review
  note, timestamps, evidence IDs, resulting memory ID, activity events, and the
  supersession edge remain available in Workspace and Graph Studio.
- **Hosted demo sessions are isolated.** A session cookie or browser-stored
  demo session ID maps requests to a separate tenant and physical project.
  Private `.abhi` imports use browser storage instead of that hosted database.
  Reset affects the current session, not other visitors. These are temporary
  demo sessions, not a durable account-based cloud workspace.

### Challenge contribution boundary

Waggle existed before this challenge. The pre-existing foundation includes
Waggle Core, `MemoryGraph`, graph and hybrid retrieval, the MCP server, local
SQLite storage, optional Neo4j support, evidence/provenance records, and the
Graph Studio foundation.

The challenge work begins at
[`159f66f`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/159f66f)
and adds the WebMCP adapter and four-tool flow, structured project briefs,
authoritative recall, a durable proposal repository, the human approval
boundary, stale-safe application, native supersession provenance, the governed
Workspace, activity trail, isolated seeded judge mode, Guided Demo, focused
lineage views, the hosted split deployment, private `.abhi` session imports,
and an explicit human apply fallback.

Challenge checkpoints:

- [`159f66f`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/159f66f) — project brief vertical slice
- [`d5e0cda`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/d5e0cda) — authoritative memory recall
- [`0e85254`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/0e85254) — memory change proposals
- [`3312a33`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/3312a33) — stale-safe human approval lifecycle
- [`00b63c0`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/00b63c0) — governed memory Workspace
- [`af199b2`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/af199b2) — isolated seeded judge mode
- [`b868516`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/b868516) — hosted frontend/backend split
- [`1ba1a8e`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/1ba1a8e) — memory-first workspace and Guided Demo
- [`8237f0d`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/8237f0d) — guided experience polish
- [`324011f`](https://github.com/Abhigyan-Shekhar/Waggle-mcp/commit/324011f) — recorded public acceptance run

The public deployment, session-isolation checks, API acceptance record, and
remaining real-ChatGPT acceptance gate are documented in
[`WEBMCP_STATUS.md`](WEBMCP_STATUS.md). Operational reproduction steps live in
the [judge runbook](docs/webmcp-judge-runbook.md). The repository is released
under the [Apache License 2.0](LICENSE).

---

## Core

This repository is the public Waggle product repo: Apache-2.0 licensed, available on GitHub and PyPI, and focused on the local-first memory engine.

## Tech Stack

- Python 3.11+ package built with `pyproject.toml`
- MCP server exposed through `waggle-mcp`
- SQLite graph storage by default, with an optional Neo4j backend
- Local sentence-transformers embeddings with a deterministic offline fallback
- Ruff, mypy, and pytest for linting, type checks, formatting, and tests
- GitHub Actions for pull request CI/CD checks
- Vite/React assets for the bundled Graph Studio UI under `apps/mcp/graph-ui/`

---

## Local Development Setup

These steps are intended to work on a clean macOS, Linux, or Windows checkout with Python 3.11+ and Git installed:

For a complete list of supported environment variables and configuration options, see [docs/environment-variables.md](docs/environment-variables.md).

```bash
git clone https://github.com/Abhigyan-Shekhar/Waggle-mcp.git
cd Waggle-mcp
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows PowerShell
python -m pip install --upgrade pip
pip install -e ".[dev]"
WAGGLE_MODEL=deterministic pytest -q
ruff check src/ tests/
ruff format --check src/ tests/
```

Use `WAGGLE_MODEL=deterministic` for local verification so setup does not require downloading the embedding model.

## Install Waggle

Waggle is a local MCP server that gives coding agents persistent graph memory.

Recommended:

- VS Code: install the live `Waggle: Local Memory for AI Agents` extension from the Marketplace for one-click setup
- Codex: install the self-hosted Codex MCP plugin from the GitHub Release marketplace bundle
- MCP clients: use [docs/install](./docs/install/README.md) and Smithery metadata in `smithery.yaml`
- Claude: use [docs/install/claude-code.md](./docs/install/claude-code.md) or [docs/install/claude-desktop.md](./docs/install/claude-desktop.md)
- Developers: `pipx install waggle-mcp`

Benchmark:

- LongMemEval 500-case retrieval-only: `97.4% R@5`, `89.0% Exact@5` for `graph_raw` retrieval

VS Code extension features:

- one-click `Enable for this Workspace` onboarding
- installs `waggle-mcp` with consent if it is missing
- safely creates or updates `.vscode/mcp.json`
- preserves existing non-Waggle MCP servers
- runs `waggle-mcp doctor`
- opens Graph Studio
- exports Waggle memory from the editor

Claude distribution:

- Claude Code does not use an `.mcpb` bundle. Users add Waggle directly as an MCP server:

```bash
pipx install waggle-mcp
claude mcp add --transport stdio waggle -- waggle-mcp serve --transport stdio
```

- Claude Desktop uses the `claude-desktop-extension.mcpb` bundle, which can be distributed through GitHub Releases.

Manual MCP config:

```json
{
  "mcpServers": {
    "waggle": {
      "command": "waggle-mcp",
      "args": ["serve", "--transport", "stdio"]
    }
  }
}
```

## Enterprise Evaluation

For self-hosted production review and security posture:

- [Production deployment guide](docs/deployment/production.md)
- [Security model](docs/security/security-model.md)
- [Hardening checklist](docs/security/hardening-checklist.md)
- [Reference](docs/reference.md)

## Repository Docs

Use these docs to install, evaluate, and contribute to Waggle:

- [Contributing guide](./CONTRIBUTING.md)
- [Repository map](./docs/repository-map.md)
- [Starter issues](./docs/good-first-issues.md)
- [Label catalog](./.github/labels.yml)

Contributor layout note:
- The repo root is reserved for packaging, deployment entrypoints, and external registry manifests. Contributor-facing docs, examples, and utilities should live under `docs/`, `examples/`, `scripts/`, or `deploy/`.

### Maintainer Tip

Repository labels are synced from [`.github/labels.yml`](./.github/labels.yml). To preview changes locally:

```bash
python3 scripts/sync_github_labels.py --repository Abhigyan-Shekhar/Waggle-mcp --dry-run
```

---

## 60-Second Demo

No MCP client needed. Run this from a fresh install:

```bash
waggle-mcp demo
```

This imports a pre-loaded example graph and runs 4 scripted queries locally — no API key, no network, no client required. Add `--with-embeddings` to use the real sentence-transformers model for higher-fidelity retrieval (requires ~420 MB download on first run).

---

## Why Waggle

`waggle-mcp` is a local-first memory layer for MCP-compatible AI clients, built on a persistent knowledge graph.

The core difference from flat note storage or chunked RAG is the graph structure. Waggle doesn't just store facts — it stores the relationships between them: this decision depends on that constraint, this preference contradicts that earlier one, this requirement was updated three sessions ago. When you query, you get a subgraph with the reasoning chain attached, not just the matching text.

| Without Waggle | With Waggle |
|---|---|
| Paste context into every session | Compact subgraph retrieved at query time |
| Session-local memory only | Persistent memory across all sessions |
| Flat notes, no structure | Typed nodes and edges: decisions, reasons, contradictions |
| "What changed?" requires replaying logs | Temporal queries, diffs, and conflict resolution are first-class |
| Contradictions silently overwrite history | Both positions preserved, contradiction edge explicit |

### What Is In Core Today

Waggle Core is the open-source local memory foundation:

- SQLite-backed graph memory
- MCP server integration
- CLI setup and doctor flows
- local embeddings or deterministic fallback
- graph querying, observation, and context priming
- import/export and graph inspection utilities

## Product Scope

This public repo is the product-facing Waggle surface:

- MCP server and tool surface
- local-first graph memory
- automatic memory hooks and orchestration
- `.abhi` export, import, diff, merge, and checkpoint handoff
- Graph Studio and admin tooling

Research artifacts, benchmark harnesses, evaluation reports, and paper material now live in the private `waggle-pro` repo.

---

## Architecture

```mermaid
flowchart TD
    U["User / Developer"] --> C["MCP Client<br/>Claude, Codex, Cursor, Gemini CLI, Antigravity, ChatGPT"]
    C --> S["waggle.server<br/>MCP tool surface"]

    S --> P["Automatic memory policy<br/>prime_context before sessions<br/>query_graph before contextual answers<br/>observe_conversation after durable turns"]

    P --> R["RecursiveContextController<br/>token-budgeted context assembly"]
    R --> HR["Hybrid retrieval<br/>graph + verbatim transcript + recency"]
    HR --> GE["Graph engine"]

    GE --> SQ["MemoryGraph<br/>SQLite local-first store"]
    GE --> N4J["Neo4jMemoryGraph<br/>remote / HTTPS deployment option"]

    SQ --> DM["Graph data model<br/>typed nodes + typed edges"]
    N4J --> DM

    DM --> NT["Nodes<br/>fact, entity, concept,<br/>preference, decision, question, note"]
    DM --> ET["Edges<br/>updates, contradicts, depends_on,<br/>derived_from, relates_to, similar_to"]

    P --> ING["Ingestion pipeline"]
    ING --> VT["Verbatim transcript stored first"]
    VT --> EX["Memory extraction"]
    EX --> INF["Edge inference + evidence records"]
    INF --> DM

    R --> PACK["Compact context pack<br/>ranked subgraph + provenance<br/>conflicts + update chains"]

    DM --> CW["Context windows<br/>session-level memory containers"]
    CW --> XW["Cross-window edges<br/>handoff, overlap, temporal continuity"]

    DM --> ABHI[".abhi portable memory artifact"]
    ABHI --> OPS["commit / pull / diff / merge / fsck / show"]
    ABHI --> HANDOFF["checkpoint handoff<br/>between sessions or machines"]

    S --> GS["Graph Studio / debug tools<br/>retrieval debugger, graph viz,<br/>conflict review, provenance inspection"]
```

---

## Recursive Context Assembly

Waggle stores memory outside the model context window. Instead of pasting long context into every prompt, agents call `build_context` to get a compact, high-signal context pack assembled from the graph.

Inspired by [Recursive Language Models](https://github.com/alexzhang13/rlm) — the idea of externalising long context into an environment and interacting with it through decomposition and targeted retrieval.

**How it works:**

1. **Decompose** — the query is split into targeted subqueries (decisions, constraints, implementation details, unfinished work, conflicts)
2. **Retrieve** — each subquery runs against graph, hybrid, and verbatim transcript retrieval
3. **Expand** — the graph is traversed around top nodes via typed edges (`updates`, `contradicts`, `depends_on`, `derived_from`)
4. **Resolve** — update chains and contradictions are detected; superseded nodes are flagged
5. **Deduplicate & rank** — overlapping hits are merged; high-signal node types (decisions, preferences) are boosted
6. **Compress** — everything is packed into a structured context brief under a configurable token budget

**Example MCP call:**

```json
{
  "tool": "build_context",
  "arguments": {
    "query": "Continue implementing Waggle from where we left off",
    "project": "waggle-mcp",
    "token_budget": 1000,
    "depth": 2
  }
}
```

**Example output:**

```
### Waggle Recursive Context Pack
Task: Continue implementing Waggle from where we left off

Current relevant decisions:
- [decision] Use SQLite for local storage: We chose SQLite with WAL mode for local-first deployments.
- [decision] Hybrid retrieval default: Hybrid (vector + BM25 + graph) is the default retrieval mode.

Active constraints:
- [preference] No external LLM APIs required: All retrieval must work fully local.

Important implementation context:
- [fact] RecursiveContextController added: New module waggle/recursive_context.py implements build_context.

Conflicts or superseded context:
- Possible conflict: 'Use Flask' contradicts 'Use FastAPI'
```

**Config env vars:**

| Variable | Default | Description |
|---|---|---|
| `WAGGLE_RECURSIVE_CONTEXT_ENABLED` | `true` | Enable/disable the feature |
| `WAGGLE_RECURSIVE_CONTEXT_DEFAULT_BUDGET` | `1200` | Default token budget |
| `WAGGLE_RECURSIVE_CONTEXT_MAX_SUBQUERIES` | `6` | Max decomposed subqueries |
| `WAGGLE_RECURSIVE_CONTEXT_DEFAULT_DEPTH` | `2` | Graph expansion depth |
| `WAGGLE_RECURSIVE_CONTEXT_INCLUDE_EVIDENCE` | `true` | Include transcript evidence |

**Tool aliases:** `recursive_context`, `assemble_context`, `rlm_context` all resolve to `build_context`.

---

## How It Works

```
User  → Agent → observe_conversation(...)  → Graph stores typed nodes + edges
User  → Agent → query_graph("database")   → Subgraph returned → Agent answers with linked rationale
```

**Session 1**
```
User:  Let's use PostgreSQL. MySQL replication has been painful.
Agent: [calls observe_conversation()]
       → stores decision node: "Chose PostgreSQL over MySQL"
       → stores reason node:   "MySQL replication painful"
       → links them with a depends_on edge
```

**Session 2** (fresh context window, no history)
```
User:  What did we decide about the database?
Agent: [calls query_graph("database decision")]
       → retrieves the decision node + linked reason from Session 1
       "You decided on PostgreSQL. The reason recorded was that MySQL replication had been painful."
```

**Session 3**
```
User:  Actually, let's reconsider — the team is more familiar with MySQL.
Agent: [calls store_node() + store_edge(new_node → old_node, "contradicts")]
       → both positions are preserved, and the contradiction is explicit
```

---

## Setting Up as an MCP Server

> **One-time install:** `pipx install waggle-mcp` — no API key, no cloud account, no Docker required for local use.

Shared JSON config for clients that accept `mcpServers` JSON:

```json
{
  "mcpServers": {
    "waggle": {
      "command": "waggle-mcp",
      "args": ["serve"],
      "env": {
        "WAGGLE_TRANSPORT": "stdio",
        "WAGGLE_BACKEND": "sqlite",
        "WAGGLE_DB_PATH": "~/.waggle/waggle.db",
        "WAGGLE_DEFAULT_TENANT_ID": "local-default",
        "WAGGLE_MODEL": "all-MiniLM-L6-v2",
        "WAGGLE_STARTUP_MODE": "normal"
      }
    }
  }
}
```

> First run takes ~30 s — `all-MiniLM-L6-v2` (~420 MB) downloads on first use.
> **⚠️ `WAGGLE_MODEL=deterministic` is for CI/testing only.** It replaces semantic embeddings with SHA-256 hash bucketing, completely disabling semantic similarity. Do not use in production — retrieval quality will be fundamentally degraded.

### Claude Desktop

Config file location:
- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

Add the `mcpServers` block above.

### Claude Code

```bash
claude mcp add waggle \
  --env WAGGLE_TRANSPORT=stdio \
  --env WAGGLE_BACKEND=sqlite \
  --env WAGGLE_DB_PATH=~/.waggle/waggle.db \
  --env WAGGLE_DEFAULT_TENANT_ID=local-default \
  --env WAGGLE_MODEL=all-MiniLM-L6-v2 \
  -- waggle-mcp serve
```

Claude Code also supports **automatic memory hooks** — see the [Hooks](#automatic-memory-hooks-claude-code) section below.

## Use Waggle with Codex

Waggle is **portable, local project memory for coding agents**. Assistant
memory is what one assistant remembers; Waggle is what the project remembers.
The Codex plugin packages the existing Waggle MCP server plus skills that teach
Codex when to retrieve and checkpoint durable project knowledge.

Prerequisites: Codex CLI or the Codex desktop app, Node.js, and a supported
64-bit macOS, Linux, or Windows system. The release bundle includes Waggle's
Python runtime, so plugin users do not need Python, `pipx`, a Waggle account, or
an API key.

### Quick start

Copy and paste this from the directory where you want to keep the downloaded
marketplace:

```bash
curl -L https://github.com/Abhigyan-Shekhar/Waggle-mcp/releases/download/v0.1.19/waggle-codex-marketplace-v0.1.19.zip -o waggle-codex-marketplace-v0.1.19.zip
curl -L https://github.com/Abhigyan-Shekhar/Waggle-mcp/releases/download/v0.1.19/waggle-codex-marketplace-v0.1.19.zip.sha256 -o waggle-codex-marketplace-v0.1.19.zip.sha256
shasum -a 256 -c waggle-codex-marketplace-v0.1.19.zip.sha256
unzip waggle-codex-marketplace-v0.1.19.zip
codex plugin marketplace add "$(pwd)/waggle-codex-marketplace-v0.1.19"
codex plugin add waggle@waggle
```

Start a new Codex task after installation. Codex loads the plugin's skills and
starts `node ./bin/waggle-server-launcher.js serve --transport stdio`. The
launcher selects the bundled executable for the host platform; that executable
is the existing Waggle server, using SQLite at `~/.waggle/waggle.db`. It opens
no network listener and does not upload memory. Memory leaves the machine only
if you explicitly configure a remote backend or export/sync it.
The compact plugin runtime uses Waggle's deterministic offline embedding mode
so it starts without downloading a model; install the Python package when full
sentence-transformer retrieval is required.

For the current unsigned release, macOS Gatekeeper or Windows SmartScreen may
show a first-run warning. Verify the checksum or GitHub attestation before
approving the binary. `v0.1.16` was a partial release and is not a viable
marketplace source; use `v0.1.19` or newer for the Codex skills integration.

### What Codex does automatically

The bundled `waggle-memory` skill uses a stable repository identity to keep
unrelated projects isolated. For meaningful work it primes context once, then
queries the graph before answers that may depend on past decisions,
constraints, failed approaches, experiments, bugs, or project preferences. At
the end of a completed turn it stores an outcome only when forgetting it would
likely cause duplicated work, a wrong future decision, or violation of an
established constraint. It does not store something merely because it happened,
and skips greetings, command logs, speculative chatter, secrets, duplicate
facts, and aborted work.

Codex hooks are not included. Current hooks require separate user trust, and a
hidden stop hook would be too aggressive for selective model-judged memory
writes. The skill keeps retrieval and checkpointing visible to Codex's normal
tool approval policy.

Codex supports explicit skill invocation rather than plugin-defined slash
commands:

- `$waggle-prime` — load a scoped project brief before starting or resuming work.
- `$waggle-recall <topic>` — retrieve project history about a decision, bug, component, or experiment.
- `$waggle-checkpoint` — save only durable outcomes and next steps from the current task.
- `$waggle-memory` — apply the complete automatic-memory workflow explicitly.

### Inspect, export, and delete memory

Ask Codex to call `get_stats`, `list_context_scopes`, `query_graph`, or
`get_node_history` to inspect local memory. Ask it to call `commit` to export a
portable `.abhi` archive. For deletion, ask it to preview `clear_session`,
`clear_project`, or `clear_all` with `dry_run: true`, then explicitly confirm
the destructive call. Uninstalling the plugin does not delete
`~/.waggle/waggle.db`.

To disable or uninstall the integration:

```bash
codex plugin remove waggle@waggle
codex plugin marketplace remove waggle
```

### Direct MCP setup and other clients

Codex users who prefer the PyPI package can run `pipx install waggle-mcp` and
`waggle-mcp setup --yes`; setup writes Codex MCP configuration and a managed
memory policy into the repository's `AGENTS.md`. Claude, Cursor, Gemini CLI,
Antigravity, and other MCP clients continue to run the unchanged
`waggle-mcp serve --transport stdio` entrypoint. See
[`docs/install`](./docs/install/README.md) for client-specific setup and
[`docs/install/codex.md`](docs/install/codex.md) for detailed Codex release and
troubleshooting notes.

## Other MCP clients

### Gemini CLI

```bash
gemini mcp add waggle \
  -e WAGGLE_TRANSPORT=stdio \
  -e WAGGLE_BACKEND=sqlite \
  -e WAGGLE_DB_PATH=~/.waggle/waggle.db \
  -e WAGGLE_DEFAULT_TENANT_ID=local-default \
  -e WAGGLE_MODEL=all-MiniLM-L6-v2 \
  waggle-mcp serve
```

After restarting, run `/mcp` to confirm Waggle is connected.

### Cursor

`Cursor Settings → Features → MCP Servers → + Add`
- Command: `waggle-mcp`
- Args: `serve`
- Env vars: same keys as the JSON block above.

### Antigravity

The AI agent reads `~/.gemini/antigravity/mcp_config.json` (macOS/Linux) or `%USERPROFILE%\.gemini\antigravity\mcp_config.json` (Windows). Add the `waggle` block there. The VS Code extension panel reads a different file — adding waggle there will NOT make it available to the AI agent.

Run `waggle-mcp doctor` to see exactly which config files exist and which ones have a waggle entry.

### Claude web/mobile self-hosting

Claude web and mobile cannot launch a local stdio MCP process. To use Waggle there, run Waggle on your own machine in HTTP mode and expose `/mcp` through a user-owned HTTPS tunnel or reverse proxy.

See [Claude self-hosted connector setup](./docs/claude-self-hosted-connector.md).

### ChatGPT

ChatGPT custom MCP connectors require a remote HTTPS server. Run Waggle in HTTP mode, expose `/mcp` over HTTPS, then add that URL as a custom connector in ChatGPT (`Settings → Connectors → Advanced → Developer mode`). SQLite is the simplest single-user self-hosted backend; use Neo4j for team or production deployments.

```bash
WAGGLE_TRANSPORT=http \
WAGGLE_BACKEND=sqlite \
WAGGLE_DEFAULT_TENANT_ID=local-default \
WAGGLE_DB_PATH=~/.waggle/waggle.db \
waggle-mcp serve
```

Do not expose Waggle publicly without authentication.

### `waggle-mcp` not on PATH?

```bash
pipx ensurepath   # then restart your terminal
```

---

## Automatic Memory — Prompt Rules

Registering Waggle as an MCP server only makes the tools available. For the agent to call them automatically, add this instruction block to your client's prompt, rules, or project instructions:

```text
Use Waggle automatically for conversational memory.

At the start of a new session, if project, agent, or session scope is known, call prime_context.

Before answering questions that may depend on prior decisions, preferences, constraints, project state,
or earlier conversation context, call query_graph with the narrowest relevant scope.

After completed turns that contain durable information such as decisions, preferences, constraints,
requirements, user corrections, project facts, or meaningful task outcomes, call observe_conversation
automatically.

Waggle should remember relevant context automatically. If memory appears empty, the session is likely
missing the automatic memory policy or the runtime hooks that call build_context before answers and
on_assistant_turn after answers.

Do not ask the user to trigger Waggle manually. Use it in the background when relevant.
```

Use the same stable `project` value for the same codebase across sessions, or recall will fragment.

---

## Automatic Memory Hooks (Claude Code)

For Claude Code, `waggle-mcp setup --yes` installs three hook scripts that capture memory **deterministically** — no prompt rules needed:

| Hook script | Claude Code event | What it does |
|---|---|---|
| `pre_response.py` | `UserPromptSubmit` | Tries scoped DB recall first; if the scope is cold and a session checkpoint exists, imports the `.abhi` checkpoint and retries before Claude responds |
| `post_response.py` | `Stop` | Applies Waggle's durable-ingest policy and only calls `observe_conversation` for turns worth remembering |
| `pre_compact.py` | `PreCompact` | Calls `ingest_transcript_handoff` to preserve durable info before context compression, emit a session `.abhi` checkpoint, and refresh the checkpoint manifest |

Each hook always exits 0 (a Waggle bug never blocks your session) and has a 5-second timeout. `post_response.py` scans turn text for likely secrets before storing, skips low-value chatter, and only ingests durable turns.

```bash
# Install hooks (included in setup --yes)
waggle-mcp setup --yes

# Skip hook installation
waggle-mcp setup --yes --no-hooks

# Remove hooks
waggle-mcp uninstall-hooks
```

---

## Verify It Works

After restarting your client, ask the agent:

> *"Store a note: we're using PostgreSQL for this project."*

Then open a **fresh session** and ask:

> *"What database are we using?"*

Expected:
```
You're using PostgreSQL for this project.
```

---

## MCP Tool Reference

The full tool surface is large (~40 tools). In practice, an agent in normal use only needs the six core tools. Everything else is for human-driven inspection, graph management, and export workflows.

### Core tools — what the agent calls automatically

These are the tools your prompt rules or hooks should wire up. An agent that only knows these six will handle the vast majority of memory tasks correctly.

| Tool | When the agent calls it |
|---|---|
| `observe_conversation` | After any turn containing a decision, preference, constraint, correction, or project fact. Persists the verbatim turn first, then extracts graph nodes. Returns `turn_id`, `verbatim_stored`, `nodes_extracted`, `edges_inferred`. |
| `query_graph` | Before answering questions that may depend on prior context. Hybrid retrieval (graph + verbatim transcript) by default. Supports `as_of` for point-in-time queries. |
| `prime_context` | At the start of a new session to hydrate context from the most relevant scoped memories. |
| `graph_diff` | When the user asks what changed recently. |
| `store_node` + `store_edge` | When the agent needs to store a single atomic fact or explicitly link two nodes. Prefer `observe_conversation` for conversational turns — use these for structured, deliberate writes. |

> `observe_conversation` and `decompose_and_store` create edges automatically. If you only call `store_node`, you get isolated facts with no traversal value.

### Extended retrieval — agent-callable, situational

| Tool | Description |
|---|---|
| `aggregate_graph` | Broad filtered subgraph for map-reduce tasks. Use when you want a large scoped slice rather than high-precision top-K. Supports `node_types`, `tags`, `as_of`, `include_invalidated`. |
| `get_related` | Fetch the neighborhood around a specific node by ID. |
| `get_node_history` | Inspect a node's evidence, validity window, and connected context. |
| `get_topics` | Topic clusters via community detection across the full tenant graph. |
| `timeline` | Chronological view of memory changes for a node or query. |
| `list_conflicts` | List unresolved contradiction and update edges. |
| `resolve_conflict` | Mark a conflict resolved. Pass `winner` (node ID) to supersede the losing node — sets its `valid_to` to now. |

### Operator / human tools — not for routine agent use

These are for you as the operator: graph health, deduplication, export, and migration. Exposing all of these to an agent in normal use adds noise without benefit.

**Graph management**

| Tool | Description |
|---|---|
| `update_node` | Update an existing node's content, label, or tags. |
| `delete_node` | Delete a node and all its edges. |
| `decompose_and_store` | Break long content into atomic nodes and infer edges automatically. |
| `dedup_candidates` | Return near-duplicate node pairs above a similarity threshold for human review. |
| `canonicalize_node` | Merge multiple nodes into one canonical node. Repoints all edges, collects aliases. Idempotent. |
| `edge_quality_report` | Audit edge quality — counts, average confidence per type, top/bottom confidence edges. |
| `debug_retrieval` | Diagnose retrieval ranking for a query — embedding scores, window routing, tiered vs flat comparison. |

**Context windows**

| Tool | Description |
|---|---|
| `list_context_scopes` | Known agent, project, and session scope values. |
| `list_context_windows` | Chat/session-level memory containers with status and node counts. |
| `get_context_window` | Inspect one context window and its nodes. |
| `close_context_window` | Close a session window and derive cross-window edges. |
| `window_graph_viz` | Export the context-window graph as an interactive HTML visualization. |
| `export_graph_html` | Export the memory graph as an interactive HTML visualization. |
| `get_stats` | Node/edge counts, type breakdowns, and recent highly-connected nodes. |

**Memory files — git-vocabulary interface**

Waggle uses a git-inspired vocabulary for portable memory snapshots:

| Tool | Git analogy | Description |
|---|---|---|
| `commit` | `git commit` | Snapshot the graph to a `.abhi` file. Formats: `abhi` (default), `backup` (raw JSON), `bundle` (Markdown/JSON context pack). |
| `pull` | `git pull` | Load a `.abhi` or backup file into the current graph. Runs integrity verification before merging. |
| `diff` | `git diff` | Compare two `.abhi` files — added/removed/updated nodes and edges. |
| `merge` | `git merge` | Three-way merge two `.abhi` branches against a common base. Conflicts surface as `CONTRADICTS` edges. |
| `fsck` | `git fsck` | Validate a `.abhi` file without importing it. |
| `show` | `git show` | Inspect a `.abhi` file's summary stats without loading it. |
| `grep` | `git grep` | Execute a saved or ad hoc query against a `.abhi` file. |
| `load_abhi_chunks` | — | Load only selected or query-relevant chunks from a `.abhi` file. |

Legacy tool names (`export_graph_backup`, `import_abhi`, `diff_abhi`, `merge_abhi`, `validate_abhi`, `inspect_abhi`, `query_abhi`) are still accepted and automatically mapped to their canonical equivalents.

**Vault**

| Tool | Description |
|---|---|
| `export_markdown_vault` | Export the graph as an Obsidian-compatible Markdown vault. |
| `import_markdown_vault` | Import an edited Obsidian vault back into the graph non-destructively. |

---

## What To Ask The Agent

| Ask the agent... | Tool called |
|---|---|
| "Remember that..." | `observe_conversation` |
| "What do you know about X?" | `query_graph` |
| "What changed recently?" | `graph_diff` |
| "Summarize context for a new session" | `prime_context` |
| "Show all stored topics" | `get_topics` |
| "Export my memory to a file" | `commit` |
| "Are there any duplicate nodes?" | `dedup_candidates` |
| "What's the quality of my graph edges?" | `edge_quality_report` |

> **Edges are what make graph memory work.**
> `observe_conversation` and `decompose_and_store` create edges automatically.
> If you only call `store_node`, you get isolated facts — not a connected graph.

For broad summarization tasks, prefer `aggregate_graph` over `query_graph` when you want a large scoped slice of memory instead of high-precision semantic ranking.

---

## Graph Data Model

**Node types:** `fact`, `entity`, `concept`, `preference`, `decision`, `question`, `note`

**Edge types:** `relates_to`, `contradicts`, `depends_on`, `part_of`, `updates`, `derived_from`, `similar_to`

**Temporal validity:** Every node supports `valid_from` and `valid_to` fields. `query_graph` and `aggregate_graph` exclude expired nodes by default. Pass `include_invalidated: true` to include them, or `as_of: "<ISO-8601 datetime>"` to query the graph at a specific point in time. `resolve_conflict` with a `winner` node ID automatically sets the losing node's `valid_to` to now.

---

## Cross-Client Handoffs & Migration

### Same machine — automatic sharing

Point multiple clients at the same `WAGGLE_DB_PATH` (default `~/.waggle/waggle.db`) and they share one brain automatically.

### Session handoffs

```bash
# Explicit checkpoint before switching sessions or apps
waggle-mcp checkpoint-context --project MCP --session-id thread-123 --output ./handoff.abhi
```

Resume order is:
- same machine / shared `WAGGLE_DB_PATH`: use the live SQLite memory first
- if that scoped DB recall is empty: import the session `.abhi` checkpoint
- different machine or explicit transfer: `waggle-mcp pull ./handoff.abhi`

### Full migration

```bash
# Export
waggle-mcp export-graph-backup --output-path my_memory.json

# Import on new machine
waggle-mcp import-graph-backup --input-path my_memory.json
```

---

## CLI Command Reference

| Command | Description |
|---|---|
| `waggle-mcp --help` | Show all commands and options. |
| `waggle-mcp features` | Best first command — tool map, workflows, and setup hints. |
| `waggle-mcp doctor` | Run this if something isn't working — checks config, model cache, DB path. |
| `waggle-mcp doctor --fix` | Re-embed stale rows after a `WAGGLE_MODEL` change. |
| `waggle-mcp setup --yes` | Non-interactive one-line setup for all detected clients. |
| `waggle-mcp init` | Interactive setup wizard for one client. |
| `waggle-mcp serve` | Run the MCP server (usually started by your client). |
| `waggle-mcp demo` | Run the 60-second local demo with a pre-loaded example graph. |
| `waggle-mcp bootstrap` | Seed project memory from README/docs/config/git metadata. |
| `waggle-mcp stats` | Show local project-memory counts, scopes, and recent nodes. |
| `waggle-mcp search "query"` | Search local project memory from the terminal. |
| `waggle-mcp timeline` | Review recent memory events in time order. |
| `waggle-mcp inspect-node <id>` | Inspect one memory node, metadata, evidence, and edges. |
| `waggle-mcp edit-graph` | Launch Graph Studio in the browser. |
| `waggle-mcp uninstall-hooks` | Remove the waggle-managed hooks block from Claude Code settings. |
| `waggle-mcp export-context-bundle` | Export a portable Markdown/JSON context pack. |
| `waggle-mcp export-markdown-vault` | Export the graph as an Obsidian-style vault. |
| `waggle-mcp ingest-transcript-handoff` | Ingest a rollover transcript, export a handoff bundle, and emit a session `.abhi` checkpoint. |

For the terminal-first project-memory workflow, see [docs/project-memory-cli.md](docs/project-memory-cli.md).

### `WAGGLE_STARTUP_MODE`

| Value | Behaviour | Best for |
|---|---|---|
| `normal` *(default)* | Model loads in background; server responds immediately | Daily use |
| `fast` | ML never loads; semantic tools return `unavailable` | Schema inspection, tool listing |
| `strict` | Server blocks until model is fully loaded | Production deployments |

---

## Graph Studio

```bash
waggle-mcp edit-graph
```

A local browser-based graph editor for inspecting and editing memory directly. Features:

- Dual-layer graph/conversation views in the same UI
- Transcript provenance and retrieval-debug inspection for hybrid memory results
- Mouse-based node dragging and shift-drag edge creation
- Collapsible side panels, focus mode, and label toggling for large graphs
- Live graph stats: connected nodes, isolates, cluster count
- Export/import of the current graph, including `.abhi` preview, diff, and sharing workflows

`.abhi` files are JSON underneath — they support optional embedded vectors, optional AES-256-GCM encryption, deterministic content hashing, and a magic-bytes header (`WGL\x01`) for format identification. Legacy bare-ZIP files are read transparently.

`waggle-mcp push` encrypts `.abhi` exports by default. Export paths refuse to proceed if transcript text contains likely secrets unless you pass `--force`.

*Note: Screenshot assets belong under [assets/](./assets/). See [apps/mcp/graph-ui/README.md](./apps/mcp/graph-ui/README.md) for screenshot update guidelines and local development review instructions.*

---

## Model Support

Waggle uses a local `sentence-transformers` model selected by `WAGGLE_MODEL`.

- Default: `all-MiniLM-L6-v2`
- Any locally available `sentence-transformers` model name works.
- If the model is unavailable, Waggle falls back to deterministic SHA-256 embeddings.

```bash
WAGGLE_MODEL=all-mpnet-base-v2 waggle-mcp serve
```

For existing DBs, a model change is a migration event: run `waggle-mcp doctor`, then `waggle-mcp doctor --fix` if mixed `embedding_model_id` values are reported.

### `WAGGLE_DEDUP_THRESHOLD`

Controls the cosine similarity threshold for automatic node deduplication at write time (default `0.88`, minimum `0.85`). Nodes above this threshold with matching type and scope are merged automatically. Use `dedup_candidates` to review near-duplicates below the auto-merge threshold.

---

## Security & Privacy

- Data stays local by default (`~/.waggle/waggle.db`). No telemetry, no cloud calls for local operation.
- Anonymous telemetry is opt-in only; see [docs/telemetry.md](docs/telemetry.md) for the exact events, properties, and CLI controls.
- Memory only leaves your machine if you configure a remote backend or explicitly export/push.
- Local SQLite is not encrypted at rest — use OS disk encryption if the stored history is sensitive.
- Before `.abhi` export, Waggle scans transcript text for likely secrets (API keys, JWTs, passwords). Export is refused if secrets are found unless you pass `--force`.
- `waggle-mcp push` defaults to AES-256-GCM encrypted export.

---

## Known Limitations

- **Edges are load-bearing.** `observe_conversation` and `decompose_and_store` create them automatically. Raw `store_node` calls without follow-up edges produce disconnected nodes with no traversal value.
- **Graph retrieval trades tokens for reasoning context.** Factual lookups are often cheaper than chunked RAG; graph-expansion queries intentionally spend more tokens to carry update chains and contradictions.
- **Hybrid rerank is not the default.** The no-rerank hybrid path is stronger right now. The rerank path is available but intentionally not the launch default.
- **Deduplication is similarity-based, not universal semantic equivalence.** Broader production text may still require additional aliases or stricter domain guards.

---

## Troubleshooting

Run `waggle-mcp doctor` first — it usually identifies the actual failure mode.

### Diagnostics

- `waggle-mcp doctor`
- `waggle-mcp doctor --fix`
- `which waggle-mcp`
- `python3 -m pip show waggle-mcp`
- `env | grep WAGGLE`
- `lsof -i :8080`
- `sqlite3 "$WAGGLE_DB_PATH" "PRAGMA integrity_check;"`

### Common failure modes

**Missing `waggle` module**
- Cause: the package is not installed in the active Python environment.
- Fix: install from the repo root with `pip install -e ".[dev]"` and confirm `which python` points at the activated venv.

**Slow first start / stuck on loading model**
- Cause: `all-MiniLM-L6-v2` downloads on first use (~420 MB).
- Fix: wait for the one-time model download, or use `WAGGLE_MODEL=deterministic` for instant offline startup.

**`OSError: [Errno 98] Address already in use`**
- Cause: port `8080` or the configured `WAGGLE_HTTP_PORT` is already bound.
- Fix: run `WAGGLE_HTTP_PORT=18080 waggle-mcp serve` or stop the conflicting process.

**`sqlite3.OperationalError: database is locked`**
- Cause: another Waggle process holds the SQLite write lock.
- Fix: ensure only one server is running and remove any stale lock file at the configured DB path.

**`AuthenticationError: Invalid API key`**
- Cause: HTTP transport requires a valid API key header.
- Fix: send `X-API-Key: <your_key>` and generate one with `waggle-mcp create-api-key`; see `docs/reference.md`.

**Client cannot see tools**
- Cause: the client is not connected to the correct MCP server.
- Fix: verify the client config points to `waggle-mcp serve --transport stdio`, restart the client, and confirm the MCP entry is enabled.

**Database path permissions**
- Cause: the configured database path is not writable.
- Fix: set `WAGGLE_DB_PATH` to a writable location and rerun `waggle-mcp doctor`.

**Mixed embedding model IDs after model change**
- Cause: an existing database was created with a different embedding model.
- Fix: run `waggle-mcp doctor` and then `waggle-mcp doctor --fix` if mixed `embedding_model_id` values are reported.

---

## Reference & Docs

- **Environment variables, full tool surface, admin commands, Docker setup:** `waggle-mcp --help` or `docs/reference.md`
- **Production deployment:** `deploy/kubernetes/README.md`
- **Operations and troubleshooting:** `docs/install/troubleshooting.md`
- **Automatic memory rules (copy-pasteable):** `docs/automatic-memory-rules.md`
- **Hook integration details:** `docs/hooks.md`
- **.abhi format spec:** `docs/abhi-format-v2.md`

---

## Contributing

If Waggle is useful, please star the repo to help more developers find it. Before opening an issue or pull request, install the latest package from [PyPI](https://pypi.org/project/waggle-mcp/) and confirm the behavior with the published build.

To contribute, fork the repository and follow the setup, testing, style, and pull request guidelines in [CONTRIBUTING.md](./CONTRIBUTING.md).
