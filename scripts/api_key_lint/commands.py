"""The command-line contract shared by the static caller checks."""

import re


def _name(word: str | None) -> str:
    return (word or "").replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".exe")


def is_issuance(argv: list[str | None]) -> bool:
    """Recognize the CLI aliases, including common launchers and --quiet."""
    words = list(argv)
    while words and _name(words[0]) in {"command", "exec", "env", "sudo", "uvx", "pipx", "uv"}:
        wrapper = _name(words.pop(0))
        if wrapper in {"pipx", "uv"}:
            if words[:1] != ["run"]:
                return False
            words.pop(0)
        while words and (words[0] == "--" or (wrapper == "env" and "=" in (words[0] or ""))):
            words.pop(0)
    if not words:
        return False
    executable = _name(words.pop(0))
    if re.fullmatch(r"python(?:\d+(?:\.\d+)*)?|py", executable):
        if words[:2] != ["-m", "waggle.server"]:
            return False
        words = words[2:]
    elif executable not in {"waggle", "waggle-mcp"}:
        return False
    if words[:1] == ["--quiet"]:
        words.pop(0)
    return words[:1] == ["create-api-key"] and not any(word in {"-h", "--help"} for word in words)


def check_argv(argv: list[str | None]) -> str | None:
    if not is_issuance(argv):
        return None
    args = argv[argv.index("create-api-key") + 1 :]
    destination = ""
    for index, word in enumerate(args):
        if word == "--key-file":
            destination = args[index + 1] if index + 1 < len(args) else ""
            if destination and destination.startswith("-"):
                destination = ""
        elif word and word.startswith("--key-file="):
            destination = word.removeprefix("--key-file=")
    if destination == "":
        return "Pass --key-file PATH to create-api-key and read the credential from that file."
    if destination in {"/dev/stdout", "/dev/fd/1", "/proc/self/fd/1"}:
        return "Use a private file for --key-file instead of a stdout device."
    return None
