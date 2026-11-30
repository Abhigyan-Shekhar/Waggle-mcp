"""Start the configured transport without loading unrelated CLI commands."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from waggle import __version__, telemetry
from waggle.config import AppConfig
from waggle.logging_utils import configure_logging


def print_startup_banner(config: AppConfig, args: argparse.Namespace | None = None) -> None:
    if os.environ.get("WAGGLE_BANNER", "").lower() == "false":
        return
    if args is not None and getattr(args, "quiet", False):
        return
    if not sys.stdout.isatty():
        return

    banner = (
        f"Waggle MCP {__version__}\n"
        f"  Backend:    {config.backend}\n"
        f"  Model:      {config.model_name} ({config.embedding_backend})\n"
        f"  DB path:    {config.db_path}\n"
        f"  Transport:  {config.transport}\n"
        f"  Tenant:     {config.default_tenant_id}"
    )
    print(banner)


def configure_startup_logging(config: AppConfig) -> None:
    stream = sys.stderr if config.transport == "stdio" else sys.stdout
    configure_logging(config.log_level, stream=stream)
    logging.getLogger(__name__).info("waggle_startup")


async def run_stdio(config: AppConfig) -> None:
    from waggle.protocol.mcp.stdio import run_waggle_stdio

    await run_waggle_stdio(config)


def serve(args: argparse.Namespace) -> None:
    from waggle.server.utils import _assert_runtime_feature_parity

    _assert_runtime_feature_parity()
    config = AppConfig.from_env()
    if getattr(args, "transport", None):
        config.transport = args.transport
        config.validate()
    print_startup_banner(config, args)
    configure_startup_logging(config)
    telemetry.capture(
        "server_started",
        waggle_version=__version__,
        properties={
            "success": True,
            "transport": config.transport,
            "backend": config.backend,
            "embedding_mode": "deterministic" if config.model_name == "deterministic" else "local",
        },
    )
    if config.backend == "sqlite":
        Path(config.db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    if config.transport == "http":
        from waggle.server.cli import run_http

        run_http(config)
        return
    asyncio.run(run_stdio(config))
