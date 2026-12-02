"""Check literal Bash commands and follow issuance metadata through common shell operations."""

from __future__ import annotations

import re
import shlex
from pathlib import PurePosixPath

import tree_sitter_bash
from tree_sitter import Language, Node, Parser

from .commands import check_argv, is_issuance

_LANGUAGE = Language(tree_sitter_bash.language())
WORKFLOW_METADATA = "WAGGLE_CI_ISSUANCE_METADATA"
_GITHUB_EXPORTS = {
    "$GITHUB_OUTPUT": "outputs",
    "${GITHUB_OUTPUT}": "outputs",
    "$GITHUB_ENV": "env",
    "${GITHUB_ENV}": "env",
}
_STDOUT_ERROR = "Read the credential from --key-file. create-api-key stdout contains only public metadata."
_SECRET_FIELD = re.compile(
    r"""(?:\.\s*["']?|\[\s*["']|\bget\(\s*["'])(?:raw_api_key|api_key|key|token|secret)\b""", re.I
)
_SECRET_NAME = re.compile(r"(?:^|[_.-])(?:key|token|secret|credential)(?:[_.-](?:file|path|txt))?$", re.I)


def _word(node: Node) -> str:
    text = node.text.decode()
    try:
        words = shlex.split(text)
    except ValueError:
        return text
    return words[0] if len(words) == 1 else text


def _secret_name(word: str) -> bool:
    return bool(_SECRET_NAME.search(PurePosixPath(word.strip("${}")).name))


def check_shell(
    source: str,
    *,
    files: set[str] | None = None,
    variables: set[str] | None = None,
    exports: dict[str, set[str]] | None = None,
) -> list[tuple[int, str]]:
    """Follow a step's local variables and update shared files and GitHub exports in place."""
    if "create-api-key" not in source and not (files or variables or exports):
        return []
    findings: set[tuple[int, str]] = set()
    variables = set(variables or ())
    files = files if files is not None else set()
    has_interpolation = WORKFLOW_METADATA in variables

    def track(names: set[str], name: str, carries_metadata: bool) -> None:
        if carries_metadata:
            names.add(name)
        else:
            names.discard(name)

    def inspect(node: Node, stdin: bool = False) -> bool:
        """Return whether this expression carries the JSON emitted by issuance."""
        line = node.start_point.row + 1
        if node.type == "pipeline":
            for part in node.named_children:
                stdin = inspect(part, stdin)
            return stdin
        if node.type == "redirected_statement":
            body = node.child_by_field_name("body")
            outputs = []
            for redirect in node.children_by_field_name("redirect"):
                target = redirect.child_by_field_name("destination")
                if target is None:
                    stdin |= inspect(redirect)
                    continue
                filename = _word(target)
                operator = redirect.text[: target.start_byte - redirect.start_byte].strip()
                if operator in {b"<", b"0<"}:
                    stdin = filename in files
                elif operator in {b">", b">>", b"1>", b"1>>", b">|", b"&>"}:
                    outputs.append((filename, operator, target))
            metadata = inspect(body, stdin) if body else False
            for filename, operator, target in outputs:
                if (
                    exports is not None
                    and filename in _GITHUB_EXPORTS
                    and target.type in {"simple_expansion", "expansion", "string"}
                    and body is not None
                    and body.type == "command"
                ):
                    name = body.child_by_field_name("name")
                    args = list(map(_word, body.children_by_field_name("argument")))
                    if name and _word(name) == "echo" and args[:1] == ["-n"]:
                        args = args[1:]
                    if name and _word(name) in {"echo", "printf"} and args:
                        match = re.match(r"([A-Za-z_][\w.-]*)=", args[0])
                        if match:
                            track(exports.setdefault(_GITHUB_EXPORTS[filename], set()), match[1], metadata)
                    continue
                track(files, filename, metadata or (operator in {b">>", b"1>>"} and filename in files))
                if metadata and _secret_name(filename):
                    findings.add((line, _STDOUT_ERROR))
            return metadata and not outputs
        if node.type == "variable_assignment":
            name = node.child_by_field_name("name")
            value = node.child_by_field_name("value")
            if name is not None:
                metadata = inspect(value) if value else False
                track(variables, _word(name), metadata)
                if metadata and _secret_name(_word(name)):
                    findings.add((line, _STDOUT_ERROR))
            return False
        if node.type in {"simple_expansion", "expansion"}:
            return any(part.type == "variable_name" and _word(part) in variables for part in node.named_children)
        if has_interpolation and node.type in {"word", "raw_string", "string_content", "heredoc_content"}:
            if WORKFLOW_METADATA in node.text.decode():
                return True
        if node.type != "command":
            # Visit every child even after finding a metadata source.
            child_outputs = [inspect(part) for part in node.named_children]
            return any(child_outputs)

        name = node.child_by_field_name("name")
        if name is None:
            return False
        args = node.children_by_field_name("argument")
        argv = [_word(name), *map(_word, args)]
        # Arguments may contain command substitutions. A here-string can supply JSON too.
        inputs = [inspect(part) for part in node.named_children]
        uses_metadata = stdin or any(inputs) or any(word in files for word in argv[1:])
        if is_issuance(argv):
            message = check_argv(argv)
            if message:
                findings.add((line, message))
            return True

        tool = PurePosixPath(argv[0]).name
        if tool in {"sh", "bash", "zsh"} and "-c" in argv[1:-1]:
            script_at = argv.index("-c") + 1
            offset = args[script_at - 1].start_point.row
            nested = check_shell(argv[script_at], files=files, variables=variables, exports=exports)
            findings.update((offset + n, msg) for n, msg in nested)
        if not uses_metadata:
            return False
        if tool in {"jq", "yq", "python", "python3", "node", "sed", "awk", "grep"}:
            if any(
                _SECRET_FIELD.search(word) or (tool in {"grep", "sed", "awk"} and "raw_api_key" in word)
                for word in argv[1:]
                if word not in files
            ):
                findings.add((line, _STDOUT_ERROR))
            return tool == "jq" and "." in argv[1:]
        if tool == "read" and any(_secret_name(word) for word in argv[1:]):
            findings.add((line, _STDOUT_ERROR))
        if tool in {"echo", "printf"}:
            for word in argv[1:]:
                name, sep, _value = word.partition("=")
                if sep and _secret_name(name):
                    findings.add((line, _STDOUT_ERROR))
        if tool == "tee":
            for word in argv[1:]:
                if not word.startswith("-"):
                    files.add(word)
                    if _secret_name(word):
                        findings.add((line, _STDOUT_ERROR))
        return tool in {"cat", "echo", "printf", "tee"}

    tree = Parser(_LANGUAGE).parse(source.encode())
    inspect(tree.root_node)
    return sorted(findings)
