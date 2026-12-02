"""Inspect executable steps in GitHub Actions and scripts in npm manifests."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import yaml

from .node_calls import check_node
from .python_calls import check_python
from .shell import WORKFLOW_METADATA, check_shell
from .windows import check_windows

_EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}", re.S)
_OUTPUT = re.compile(r"steps\.([\w-]+)\.outputs\.([\w-]+)", re.I)
_RAW_FIELD = re.compile(r"""fromJSON\(\s*(.*?)\s*\)\s*(?:\.raw_api_key|\[['"]raw_api_key['"]\])""", re.I)


def _fields(node: yaml.Node | None) -> dict[str, yaml.Node]:
    if not isinstance(node, yaml.MappingNode):
        return {}
    return {key.value: value for key, value in node.value if isinstance(key, yaml.ScalarNode)}


def _scalar(node: yaml.Node | None) -> str:
    return node.value if isinstance(node, yaml.ScalarNode) else ""


def _offset(node: yaml.ScalarNode) -> int:
    return node.start_mark.line + (node.style in {"|", ">"})


def _steps(container: dict[str, yaml.Node]) -> Iterator[dict[str, yaml.Node]]:
    steps = container.get("steps")
    if isinstance(steps, yaml.SequenceNode):
        for step in steps.value:
            yield _fields(step)


def _shell_default(container: dict[str, yaml.Node]) -> str:
    return _scalar(_fields(_fields(container.get("defaults")).get("run")).get("shell"))


@dataclass
class _Job:
    # Only files, GITHUB_ENV and explicitly declared step outputs survive a run step.
    files: set[str] = field(default_factory=set)
    env: set[str] = field(default_factory=set)
    outputs: dict[str, set[str]] = field(default_factory=dict)
    findings: list[tuple[int, str]] = field(default_factory=list)

    def is_metadata(self, expr: str) -> bool:
        output = _OUTPUT.fullmatch(expr)
        if output:
            return output[2] in self.outputs.get(output[1], set())
        return expr.startswith("env.") and expr[4:] in self.env

    def expand(self, node: yaml.ScalarNode) -> str:
        def replace(match: re.Match) -> str:
            expr = match[1]
            if (raw := _RAW_FIELD.fullmatch(expr)) and self.is_metadata(raw[1]):
                line = _offset(node) + node.value.count("\n", 0, match.start()) + 1
                self.findings.append((line, "Read the credential from --key-file instead of the step's stdout."))
            placeholder = WORKFLOW_METADATA if self.is_metadata(expr) else "GITHUB_EXPRESSION"
            return placeholder + "\n" * match[0].count("\n")

        return _EXPRESSION.sub(replace, node.value)

    def step(self, step: dict[str, yaml.Node], default: str) -> None:
        variables = self.env.copy()
        for key, node in _fields(step.get("env")).items():
            if isinstance(node, yaml.ScalarNode):
                variables.discard(key)
                if self.expand(node) == WORKFLOW_METADATA:
                    variables.add(key)
        node = step.get("run")
        shell = _scalar(step.get("shell")) or default or "bash"
        if _scalar(step.get("uses")).lower().startswith("actions/github-script@"):
            node = _fields(step.get("with")).get("script")
            shell = "javascript"
        if not isinstance(node, yaml.ScalarNode):
            return
        body = self.expand(node)
        language = shell.split()[0].lower()
        if language.startswith("python"):
            findings = check_python(body)
        elif language in {"node", "javascript"}:
            findings = check_node(body)
        elif language in {"pwsh", "powershell", "cmd"}:
            findings = check_windows(body)
        else:
            if WORKFLOW_METADATA in body:
                variables.add(WORKFLOW_METADATA)
            outputs: set[str] = set()
            findings = check_shell(
                body, files=self.files, variables=variables, exports={"env": self.env, "outputs": outputs}
            )
            if step_id := _scalar(step.get("id")):
                self.outputs[step_id] = outputs
        self.findings.extend((_offset(node) + line, message) for line, message in findings)


def check_container(source: str, *, npm: bool = False) -> list[tuple[int, str]]:
    # Compose preserves line numbers and does not execute YAML tags or Actions expressions.
    root = _fields(yaml.compose(source, Loader=yaml.SafeLoader))
    findings = []
    if npm:
        for command in _fields(root.get("scripts")).values():
            if isinstance(command, yaml.ScalarNode):
                findings.extend((_offset(command) + n, message) for n, message in check_shell(command.value))
        return findings

    jobs = [_fields(job) for job in _fields(root.get("jobs")).values()]
    for job in [*jobs, _fields(root.get("runs"))]:
        state = _Job()
        default = _shell_default(job) or _shell_default(root)
        if not default and "windows" in _scalar(job.get("runs-on")).lower():
            default = "pwsh"
        for step in _steps(job):
            state.step(step, default)
        findings.extend(state.findings)
    return findings
