"""Run with python -m scripts.api_key_lint from the repository root."""

import os
import subprocess
import sys
from pathlib import Path

from .containers import check_container
from .node_calls import check_node
from .python_calls import check_python
from .shell import check_shell
from .windows import check_windows

_SHELL = {".bash", ".sh", ".zsh", ".ksh"}
_NODE = {".cjs", ".mjs", ".js", ".jsx", ".ts", ".tsx", ".mts", ".cts"}
_WINDOWS = {".bat", ".cmd", ".ps1", ".psm1"}


def check_file(path: Path) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if path.is_symlink() or not path.is_file():
        return []
    known = suffix in _SHELL | _NODE | _WINDOWS | {".py", ".yml", ".yaml"} or path.name == "package.json"
    with path.open("rb") as stream:
        first = stream.readline(512)
        if not known and not first.startswith(b"#!"):
            return []
        data = first + stream.read()
    if b"create-api-key" not in data:
        return []
    source = data.decode("utf-8-sig")
    if suffix in {".yaml", ".yml"} or path.name == "package.json":
        return check_container(source, npm=path.name == "package.json")
    if suffix == ".py" or (not known and b"python" in first):
        return check_python(source)
    if suffix in _NODE or (not known and b"node" in first):
        return check_node(source, typescript=suffix in {".ts", ".tsx", ".mts", ".cts"})
    if suffix in _WINDOWS or (not known and b"pwsh" in first):
        return check_windows(source)
    return check_shell(source)


def main() -> int:
    if sys.argv[1:]:
        paths = map(Path, sys.argv[1:])
    else:
        files = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
        paths = (Path(os.fsdecode(name)) for name in files.split(b"\0") if name)
    count = 0
    for path in paths:
        for line, message in check_file(path):
            print(f"{path}:{line}: {message}")
            count += 1
    if count:
        print(f"Found {count} create-api-key caller violation(s).", file=sys.stderr)
    return int(bool(count))


if __name__ == "__main__":
    sys.exit(main())
