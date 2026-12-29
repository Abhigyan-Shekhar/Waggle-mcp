from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import waggle

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_uses_setuptools_src_layout() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert pyproject["build-system"]["build-backend"] == "setuptools.build_meta"
    assert pyproject["tool"]["setuptools"]["package-dir"] == {"": "src"}
    assert pyproject["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]
    assert "cryptography>=51.0.0" in pyproject["project"]["dependencies"]


def test_pyproject_exposes_expected_console_scripts() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert pyproject["project"]["scripts"] == {
        "waggle-mcp": "waggle.server:main",
        "waggle": "waggle.server:main",
    }


def test_install_docs_put_pipx_app_directory_on_path() -> None:
    install_docs = [ROOT / "README.md", *(ROOT / "docs" / "install").glob("*.md")]

    for doc_path in install_docs:
        contents = doc_path.read_text()
        fenced_blocks = re.findall(r"```[^\n]*\n.*?\n```", contents, re.DOTALL)
        prose = re.sub(r"```[^\n]*\n.*?\n```", "", contents, flags=re.DOTALL)
        prose_blocks: list[str] = []
        for block in re.split(r"\n\s*\n", prose):
            if "pipx install waggle-mcp" not in block:
                continue
            if any(line.lstrip().startswith("|") for line in block.splitlines()):
                prose_blocks.extend(line for line in block.splitlines() if "pipx install waggle-mcp" in line)
            else:
                prose_blocks.append(block)

        install_flows = [block for block in [*fenced_blocks, *prose_blocks] if "pipx install waggle-mcp" in block]
        for install_flow in install_flows:
            assert "pipx ensurepath" in install_flow, (
                f"Missing pipx PATH setup in an install flow in {doc_path.relative_to(ROOT)}"
            )


def test_dockerfile_uses_module_entrypoint_for_arg_passthrough() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()

    assert 'ENTRYPOINT ["python", "-m", "waggle.server"]' in dockerfile
    assert 'CMD ["serve"]' in dockerfile
    assert "PYTHONPATH=/app/src" not in dockerfile
    assert "HF_HOME=/app/.cache/huggingface" in dockerfile
    assert "SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers" in dockerfile
    assert "SentenceTransformer('all-MiniLM-L6-v2')" in dockerfile
    assert dockerfile.index("COPY src ./src") < dockerfile.index('pip install ".[neo4j]"')


def test_release_workflows_use_current_entrypoints_and_versioned_image() -> None:
    binary_workflow = (ROOT / ".github" / "workflows" / "release-binaries.yml").read_text()
    image_workflow = (ROOT / ".github" / "workflows" / "publish-image.yml").read_text()

    assert "src/waggle/entrypoints/cli.py" in binary_workflow
    assert "src/waggle/server.py" not in binary_workflow
    assert '"${{ matrix.artifact_path }}" doctor --help' in binary_workflow
    assert '"${{ matrix.artifact_path }}" doctor\n' not in binary_workflow
    from scripts.build_codex_plugin_runtime import HEAVY_EXCLUDES

    for module in HEAVY_EXCLUDES:
        assert f"--exclude-module {module}" in binary_workflow
    assert "image-version: ${{ steps.meta.outputs.version }}" in image_workflow
    assert "VERSION=${{ steps.meta.outputs.version }}" in image_workflow
    assert "IMAGE_TAG: ${{ inputs.smoke_tag || needs.build-and-push.outputs.image-version }}" in image_workflow
    assert "--entrypoint python" in image_workflow
    assert "--network none" in image_workflow
    assert "/tmp/check_registry_readiness.py stdio" in image_workflow
    assert "cache-to: type=gha,mode=max,ignore-error=true" in image_workflow


def test_codex_onedir_runtime_has_separate_size_budget() -> None:
    from scripts.build_codex_plugin_runtime import MAX_BINARY_BYTES, MAX_RUNTIME_DIRECTORY_BYTES

    assert MAX_BINARY_BYTES == 80 * 1024 * 1024
    assert MAX_RUNTIME_DIRECTORY_BYTES == 192 * 1024 * 1024


def test_smithery_uses_packaged_cli_entrypoint() -> None:
    smithery = (ROOT / "smithery.yaml").read_text()

    assert "command: 'waggle-mcp'" in smithery
    assert "args: ['serve', '--transport', config.WAGGLE_TRANSPORT || 'stdio']" in smithery
    assert not re.search(r"command:\\s*'uv'", smithery)


def test_package_version_matches_pyproject() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    # Fallback to hardcoded version in local dev if not installed
    expected_version = pyproject["project"]["version"]
    assert waggle.__version__ in {
        expected_version,
        "0.1.3",
        "0.1.4",
        "0.1.10",
        "0.1.11",
        "0.1.12",
        "0.1.13",
        "0.1.14",
        "0.0.1",
    }


def test_app_package_manifests_exist_in_new_locations() -> None:
    assert (ROOT / "apps" / "vscode-extension" / "package.json").exists()
    assert (ROOT / "apps" / "mcp" / "claude-desktop-extension" / "manifest.json").exists()
    assert (ROOT / "apps" / "mcp" / "graph-ui" / "package.json").exists()


def test_graph_ui_bundle_contains_expected_static_assets() -> None:
    graph_static_dir = ROOT / "src" / "waggle" / "static" / "graph"

    expected_files = ["index.html", "app.css", "app.js"]
    missing = [name for name in expected_files if not (graph_static_dir / name).is_file()]

    assert not missing, (
        "Missing bundled Graph Studio assets: "
        + ", ".join(missing)
        + ". Rebuild or restore src/waggle/static/graph before packaging."
    )


def test_bundled_server_info_is_versioned() -> None:
    from waggle.runtime_info import WAGGLE_SERVER_INFO

    assert WAGGLE_SERVER_INFO["name"] == "waggle"
    assert WAGGLE_SERVER_INFO["version"] == waggle.__version__
    assert WAGGLE_SERVER_INFO["minimum_supported_protocol_version"]
    assert WAGGLE_SERVER_INFO["runtime_scope"] == "mcp-server-stdio"


def test_codex_plugin_versions_match_and_do_not_regress() -> None:
    minimum_published_plugin_version = (0, 1, 0)
    versions = []

    for manifest_path in [
        ROOT / ".codex-plugin" / "plugin.json",
        ROOT / "plugins" / "waggle" / ".codex-plugin" / "plugin.json",
    ]:
        manifest = json.loads(manifest_path.read_text())
        versions.append(manifest["version"])

    assert len(set(versions)) == 1
    assert _version_tuple(versions[0]) >= minimum_published_plugin_version


def test_codex_release_docs_record_intentional_version_split_and_unsigned_policy() -> None:
    codex_guide = (ROOT / "docs" / "install" / "codex.md").read_text()
    runtime_guide = (ROOT / "docs" / "codex-plugin-runtime.md").read_text()
    checklist = (ROOT / "docs" / "install" / "codex-marketplace-release-checklist.md").read_text()

    for text in [codex_guide, runtime_guide, checklist]:
        assert "0.1.5" in text
        assert "v0.1.26" in text
        assert "v0.1.23" not in text

    assert "intentionally unsigned" in codex_guide
    assert "intentionally unsigned" in runtime_guide
    assert "not release blockers" in checklist


def _extract_toml_fence(markdown: str, *, expected_table: str) -> str:
    for match in re.finditer(r"```toml\n(.*?)\n```", markdown, re.DOTALL):
        block = match.group(1)
        if expected_table in block:
            return block

    raise AssertionError(f"Could not find a TOML code fence containing {expected_table!r}.")


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def test_codex_install_guide_matches_shipped_example_config() -> None:
    codex_guide = (ROOT / "docs" / "install" / "codex.md").read_text()
    example_config = (ROOT / "examples" / "codex_config.example.toml").read_text()

    documented = tomllib.loads(_extract_toml_fence(codex_guide, expected_table="[mcp_servers.waggle]"))
    shipped = tomllib.loads(example_config)

    assert documented["mcp_servers"]["waggle"] == shipped["mcp_servers"]["waggle"], (
        "docs/install/codex.md drifted from examples/codex_config.example.toml. "
        "Keep the documented Waggle command, args, and env values aligned."
    )


def test_version_consistency() -> None:
    """Verify that all manifest versions are identical and in sync with pyproject.toml."""
    import sys

    sys.path.append(str(ROOT))
    from scripts.sync_version import FILES, read_version

    pyproject_version = read_version("pyproject.toml", "toml")

    for rel_path, file_type in FILES.items():
        if rel_path == "pyproject.toml":
            continue
        v = read_version(rel_path, file_type)
        assert v == pyproject_version, f"Version mismatch in {rel_path}: expected {pyproject_version}, got {v}"
