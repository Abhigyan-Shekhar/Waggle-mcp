"""Check literal native-command calls and JSON property reads in PowerShell and cmd."""

import re

from .commands import check_argv, is_issuance

_CLI = re.compile(
    r"""(?:^\s*|[=(&|;@]\s*)(?:&\s*)?["'`]?((?:[\w.\\/: -]+[/\\])?waggle(?:-mcp)?(?:\.exe)?)["']?\s+"""
    r"""(?=(?:--quiet\s+)?["']?create-api-key\b)""",
    re.I,
)
_WORD = re.compile(r"""\s*((?:"[^"]*"|'[^']*'|[^"'\s|);>&`])+)""")
# Keep delimiters in quoted arguments and cmd FOR /F command strings intact.
_DELIMITERS = re.compile(r""""(?:`.|[^"`])*"|'(?:''|[^'])*'|(?P<sep>;|&&)|(?P<comment>(?<!\S)\#.*)""")
_SECRET = re.compile(r"""(?:\.\s*|\[\s*["']|\bExpandProperty\s+|\bselect(?:-object)?\s+)raw_api_key\b""", re.I)
_CREDENTIAL = re.compile(r"(?:^|[_.-])(?:key|token|secret|credential)(?:[_.-](?:file|path|txt))?$", re.I)
_ASSIGN = re.compile(r"\s*\$(?:\w+:)?(\w+)\s*=", re.I)
_METADATA = re.compile(r"^[\s)]*(?:\|\s*ConvertFrom-Json\b[\s)]*)?$", re.I)
_CMD_CAPTURE = re.compile(r"""^\s*for\s+/f\s+.*?%{1,2}(\w)\s+in\s*\(""", re.I)
_STDOUT_ERROR = "Read the credential from --key-file. The command's stdout contains only public metadata."


def _statements(line: str):
    start = 0
    for match in _DELIMITERS.finditer(line):
        if match.lastgroup == "comment":
            break
        if match.lastgroup == "sep":
            yield line[start : match.start()]
            start = match.end()
    else:
        yield line[start:]
        return
    yield line[start : match.start()]


def _arguments(text: str) -> tuple[list[str], str]:
    words = []
    offset = 0
    while match := _WORD.match(text, offset):
        words.append(re.sub(r"""(["'])(.*?)\1""", r"\2", match[1]))
        offset = match.end()
    return words, text[offset:]


def check_windows(source: str) -> list[tuple[int, str]]:
    findings = set()
    captures: set[str] = set()
    lines = iter(enumerate(source.splitlines(), 1))
    for number, line in lines:
        # PowerShell and cmd use different physical line-continuation characters.
        while line.rstrip().endswith(("`", "^")):
            line = line.rstrip()[:-1] + " " + next(lines, (number, ""))[1].lstrip()
        for statement in _statements(line):
            if statement.lstrip().lower().startswith(("rem ", "::")):
                continue
            assigned = _ASSIGN.match(statement)
            target = assigned[1].lower() if assigned else ""
            rhs = statement[assigned.end() :] if assigned else statement
            inputs = re.findall(r"\$(?:\w+:)?(\w+)\s*(?=\.|\[|\||\)|$)", rhs)
            reads_capture = any(name.lower() in captures for name in inputs)
            if reads_capture and _SECRET.search(rhs):
                findings.add((number, _STDOUT_ERROR))
            captures.discard(target)
            for match in _CLI.finditer(statement):
                args, tail = _arguments(statement[match.end() :])
                argv = [match[1], *args]
                if not is_issuance(argv):
                    continue
                if message := check_argv(argv):
                    findings.add((number, message))
                if _SECRET.search(tail):
                    findings.add((number, _STDOUT_ERROR))
                if target and _METADATA.fullmatch(tail):
                    captures.add(target)
                    if _CREDENTIAL.search(target):
                        findings.add((number, _STDOUT_ERROR))
                redirect = re.match(r"""\s*>>?\s*["']?([^"';|>]+)""", tail)
                if redirect and _CREDENTIAL.search(re.split(r"[/\\$]", redirect[1].strip())[-1]):
                    findings.add((number, _STDOUT_ERROR))
                loop = _CMD_CAPTURE.match(statement)
                if loop:
                    bind = re.match(r"""\s*['`]\)\s+do\s+@?set\s+"?([\w.-]+)=%{1,2}""" + loop[1] + r"\b", tail, re.I)
                    if bind and _CREDENTIAL.search(bind[1]):
                        findings.add((number, _STDOUT_ERROR))
    return sorted(findings)
