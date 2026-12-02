"""Check Python subprocess invocations and local reads of their output."""

import ast
import shlex
from enum import Enum, auto

from .commands import check_argv, is_issuance
from .shell import check_shell


class Output(Enum):
    PROCESS = auto()
    STDOUT = auto()
    JSON = auto()
    STREAMS = auto()
    STATUS_OUTPUT = auto()


Value = str | list[str | None] | Output | None
PROCESS_CALLS = {
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.check_output",
    "subprocess.check_call",
    "subprocess.call",
    "subprocess.getoutput",
    "subprocess.getstatusoutput",
    "asyncio.create_subprocess_exec",
    "asyncio.create_subprocess_shell",
    "os.system",
    "os.popen",
}
STDOUT_METHODS = {"strip", "rstrip", "lstrip", "decode", "read", "readline"}
CREDENTIAL_NAMES = {"key", "api_key", "raw_key", "raw_api_key", "credential", "token", "secret"}
READ_FILE = "Read the issued credential from --key-file PATH. create-api-key stdout contains only metadata."


class _Visitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.bindings: dict[str, Value] = {}
        self.imports: dict[str, str] = {}
        self.findings: set[tuple[int, str]] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            self.imports[item.asname or item.name] = item.name

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for item in node.names:
            self.imports[item.asname or item.name] = f"{node.module}.{item.name}"

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        outer, outer_imports = self.bindings, self.imports
        self.bindings = {name: value.copy() if isinstance(value, list) else value for name, value in outer.items()}
        self.imports = outer_imports.copy()
        for arg in ast.walk(node.args):
            if isinstance(arg, ast.arg):
                self.bindings.pop(arg.arg, None)
                self.imports.pop(arg.arg, None)
        self.generic_visit(node)
        self.bindings, self.imports = outer, outer_imports

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node: ast.Assign | ast.AnnAssign) -> None:
        value = self.visit(node.value) if node.value is not None else None
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                self.bindings[target.id] = value
                name = target.id.lower()
                if value is Output.STDOUT and (name in CREDENTIAL_NAMES or name.endswith("_api_key")):
                    self.findings.add((target.lineno, READ_FILE))
            elif isinstance(target, (ast.Tuple, ast.List)) and value in (Output.STREAMS, Output.STATUS_OUTPUT):
                index = 0 if value is Output.STREAMS else 1
                if len(target.elts) > index and isinstance(item := target.elts[index], ast.Name):
                    self.bindings[item.id] = Output.STDOUT

    visit_AnnAssign = visit_Assign

    def visit_Constant(self, node: ast.Constant) -> Value:
        return node.value if isinstance(node.value, str) else None

    def visit_Name(self, node: ast.Name) -> Value:
        return self.bindings.get(node.id)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> str:
        return "".join(part.value if isinstance(part, ast.Constant) else "DYNAMIC" for part in node.values)

    def visit_List(self, node: ast.List | ast.Tuple) -> list[str | None]:
        words = []
        for arg in node.elts:
            value = self.visit(arg.value if isinstance(arg, ast.Starred) else arg)
            if isinstance(arg, ast.Starred) and isinstance(value, list):
                words.extend(value)
            else:
                words.append(value if isinstance(value, str) else None)
        return words

    visit_Tuple = visit_List

    def visit_BinOp(self, node: ast.BinOp) -> Value:
        left, right = self.visit(node.left), self.visit(node.right)
        if isinstance(node.op, ast.Add) and isinstance(left, list) and isinstance(right, list):
            return left + right
        return None

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        value = self.visit(node.value)
        if isinstance(node.target, ast.Name):
            previous = self.bindings.get(node.target.id)
            self.bindings[node.target.id] = (
                previous + value
                if isinstance(node.op, ast.Add) and isinstance(previous, list) and isinstance(value, list)
                else None
            )

    def visit_Attribute(self, node: ast.Attribute) -> Value:
        if (
            isinstance(node.value, ast.Name)
            and self.imports.get(node.value.id, node.value.id) == "sys"
            and node.attr == "executable"
        ):
            return "python"
        if self.visit(node.value) is Output.PROCESS and node.attr == "stdout":
            return Output.STDOUT
        return None

    def visit_Subscript(self, node: ast.Subscript) -> Value:
        parent, field = self.visit(node.value), self.visit(node.slice)
        if parent is Output.JSON and isinstance(field, str) and field in CREDENTIAL_NAMES:
            self.findings.add((node.lineno, READ_FILE))
        if isinstance(node.slice, ast.Constant) and (
            (parent is Output.STREAMS and node.slice.value == 0)
            or (parent is Output.STATUS_OUTPUT and node.slice.value == 1)
        ):
            return Output.STDOUT
        return None

    def visit_Await(self, node: ast.Await) -> Value:
        return self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> Value:
        function = ""
        receiver = None
        if isinstance(node.func, ast.Attribute):
            receiver = self.visit(node.func.value)
            if isinstance(node.func.value, ast.Name):
                module = node.func.value.id
                function = f"{self.imports.get(module, module)}.{node.func.attr}"
        elif isinstance(node.func, ast.Name):
            function = self.imports.get(node.func.id, node.func.id)
        args = [self.visit(arg) for arg in node.args]
        keywords = {kw.arg: self.visit(kw.value) for kw in node.keywords}
        first = args[0] if args else keywords.get("args")
        if function == "shlex.split" and isinstance(first, str):
            try:
                return shlex.split(first)
            except ValueError:
                return None
        if function in PROCESS_CALLS:
            if function == "asyncio.create_subprocess_exec":
                first = [a if isinstance(a, str) else None for a in args]
            return self.check_command(node, function, first)
        if (
            function in {"json.load", "json.loads"}
            and (first or keywords.get("s") or keywords.get("fp")) is Output.STDOUT
        ):
            return Output.JSON
        if isinstance(node.func, ast.Attribute):
            if isinstance(receiver, list):
                if node.func.attr == "append":
                    receiver.append(first if isinstance(first, str) else None)
                elif node.func.attr == "extend" and isinstance(first, list):
                    receiver.extend(first)
            if (
                receiver is Output.JSON
                and node.func.attr in {"get", "pop", "__getitem__"}
                and isinstance(first, str)
                and first in CREDENTIAL_NAMES
            ):
                self.findings.add((node.lineno, READ_FILE))
            if receiver is Output.PROCESS and node.func.attr == "communicate":
                return Output.STREAMS
            if receiver is Output.STDOUT and node.func.attr in STDOUT_METHODS:
                return Output.STDOUT
        return None

    def check_command(self, node: ast.Call, function: str, command: Value) -> Value:
        if (
            isinstance(command, list)
            and len(command) >= 3
            and command[0] in {"sh", "bash", "zsh"}
            and command[1] in {"-c", "-lc"}
        ):
            command = command[2]
        if isinstance(command, str) and "create-api-key" in command:
            self.findings.update((node.lineno + line - 1, msg) for line, msg in check_shell(command))
            try:
                argv = shlex.split(command)
            except ValueError:
                return None
            if any(op in command for op in ("|", ";", "\n", ">", "&&")):
                return None  # Composite shell commands have their own output handling.
        elif isinstance(command, list):
            argv = command
        else:
            return None
        if isinstance(command, list) and (message := check_argv(argv)):
            self.findings.add((node.lineno, message))
        if not is_issuance(argv):
            return None
        if function in {"subprocess.check_output", "subprocess.getoutput", "os.popen"}:
            return Output.STDOUT
        if function == "subprocess.getstatusoutput":
            return Output.STATUS_OUTPUT
        if function in {
            "subprocess.run",
            "subprocess.Popen",
            "asyncio.create_subprocess_exec",
            "asyncio.create_subprocess_shell",
        }:
            return Output.PROCESS
        return None


def check_python(source: str) -> list[tuple[int, str]]:
    if "create-api-key" not in source:
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [(exc.lineno or 1, f"Cannot inspect Python API-key caller: {exc.msg}.")]
    visitor = _Visitor()
    visitor.visit(tree)
    return sorted(visitor.findings)
