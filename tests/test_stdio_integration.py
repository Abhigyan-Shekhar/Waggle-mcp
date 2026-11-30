from __future__ import annotations

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


@pytest.mark.asyncio
async def test_server_stdio_initialize_and_basic_calls(tmp_path: Path) -> None:
    await asyncio.wait_for(_run_stdio_initialize_and_basic_calls(tmp_path), timeout=30.0)


async def _run_stdio_initialize_and_basic_calls(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env["WAGGLE_DB_PATH"] = str(tmp_path / "integration-memory.db")
    env["WAGGLE_MODEL"] = "deterministic"
    env["WAGGLE_STARTUP_MODE"] = "fast"
    env["WAGGLE_BUNDLED_RUNTIME"] = "1"
    env["WAGGLE_TRANSPORT"] = "http"
    env["WAGGLE_BACKEND"] = "sqlite"
    env["WAGGLE_DEMO_MODE"] = "false"

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "waggle.entrypoints.server_only", "serve", "--transport", "stdio"],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
    )

    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        init_result = await session.initialize()
        assert init_result.server_info.name == "waggle"

        tools_result = await session.list_tools()
        assert len(tools_result.tools) == 41
        assert {tool.name for tool in tools_result.tools} >= {
            "store_node",
            "query_graph",
            "debug_retrieval",
            "clear_session",
            "clear_project",
            "clear_all",
            "list_context_scopes",
            "list_context_windows",
            "get_context_window",
            "close_context_window",
            "get_node_history",
            "timeline",
            "list_conflicts",
            "resolve_conflict",
            "observe_conversation",
            "graph_diff",
            "prime_context",
            "get_topics",
            "get_stats",
            "export_graph_html",
            "window_graph_viz",
            # git-vocabulary canonical names (legacy aliases resolve via _TOOL_ALIASES)
            "commit",
            "pull",
            "diff",
            "merge",
            "grep",
            "fsck",
            "show",
            "load_abhi_chunks",
            "export_markdown_vault",
            "import_markdown_vault",
            # recursive context assembly
            "build_context",
        }

        resources_result = await session.list_resources()
        assert len(resources_result.resources) == 4
        assert {str(resource.uri) for resource in resources_result.resources} == {
            "graph://stats",
            "graph://recent",
            "graph://windows",
            "graph://memory-policy",
        }

        prompts_result = await session.list_prompts()
        assert {prompt.name for prompt in prompts_result.prompts} == {"waggle_memory_policy"}

        stats_result = await session.call_tool("get_stats", {})
        assert "Memory Graph Stats" in stats_result.content[0].text

        resource_result = await session.read_resource("graph://stats")
        assert "Memory Graph Stats" in resource_result.contents[0].text

        policy_resource = await session.read_resource("graph://memory-policy")
        assert "The user should not manually manage memory" in policy_resource.contents[0].text
        assert "If memory looks empty" in policy_resource.contents[0].text


@pytest.mark.asyncio
async def test_observation_survives_restart_and_primes_a_new_chat(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "waggle.server", "serve", "--transport", "stdio"],
        cwd=str(tmp_path),
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
            "WAGGLE_DB_PATH": str(tmp_path / "memory.db"),
            "WAGGLE_STARTUP_MODE": "normal",
            "WAGGLE_MODEL": "deterministic",
            "WAGGLE_TRANSPORT": "http",
            "WAGGLE_BACKEND": "sqlite",
            "WAGGLE_DEMO_MODE": "false",
        },
    )

    @asynccontextmanager
    async def connect():
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            yield client

    scope = {"project": "copper", "agent_id": "codex"}
    async with asyncio.timeout(60):
        async with connect() as client:
            observed = await client.call_tool(
                "observe_conversation",
                {
                    **scope,
                    "session_id": "chat-1",
                    "user_message": "We decided to use SQLite for the Copper project.",
                    "assistant_response": "I will keep the SQLite decision for Copper.",
                },
            )
            assert not observed.is_error
            assert observed.structured_content["verbatim_stored"]
            transcript = await client.call_tool(
                "observe_conversation",
                {
                    "project": "moth",
                    "agent_id": "codex",
                    "session_id": "field-notes",
                    "user_message": "The moth tracker uses SQLite since field stations work offline.",
                    "assistant_response": "Okay.",
                },
            )
            assert transcript.structured_content["verbatim_stored"]
            assert transcript.structured_content["nodes_extracted"] == 0
        async with connect() as client:
            brief = await client.call_tool("prime_context", scope)
            assert not brief.is_error
            nodes = brief.structured_content["nodes"]
            assert nodes and all(node["project"] == "copper" for node in nodes)
            assert any("SQLite" in node["content"] for node in nodes)
            result = await client.call_tool("query_graph", {**scope, "query": "Which database did we choose?"})
            assert not result.is_error
            assert "SQLite" in result.content[0].text
            fresh = await client.call_tool("prime_context", {**scope, "session_id": "chat-2"})
            assert not fresh.is_error
            assert fresh.structured_content["nodes"] == []
            assert fresh.structured_content["replay_hits"] == []
            notes = await client.call_tool("prime_context", {"project": "moth", "agent_id": "codex"})
            assert not notes.is_error
            assert "field stations work offline" in notes.content[0].text
            excerpts = notes.structured_content["replay_hits"]
            assert excerpts and all(hit["session_id"] == "field-notes" for hit in excerpts)
