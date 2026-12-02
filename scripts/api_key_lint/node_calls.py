"""Check statically visible Node child_process callers in JavaScript and TypeScript."""

import re
import shlex
from contextlib import suppress

import tree_sitter_javascript
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from .commands import check_argv, is_issuance
from .shell import check_shell

_METHODS = {"exec", "execSync", "execFile", "execFileSync", "spawn", "spawnSync"}
_MODULES = {"child_process", "node:child_process"}
_FUNCTIONS = {"arrow_function", "function_expression", "function_declaration", "method_definition"}
_PROPERTIES = {"member_expression", "subscript_expression"}
_KEY_VAR = re.compile(r"(?:waggle_?)?(?:(?:raw_?)?(?:api_?)?key|credential|token)$", re.IGNORECASE)
_READ_FILE = "Read the issued credential from --key-file; create-api-key stdout contains only metadata."


def _text(node: Node) -> str:
    return node.text.decode("utf-8")


def _literal(value) -> str | None:
    if isinstance(value, Node) and value.type in {"string", "template_string"}:
        # Preserve static command structure; a template expression is one unknown value.
        return "".join(
            "__dynamic__" if part.type == "template_substitution" else _text(part) for part in value.named_children
        )
    return None


def check_node(source: str, *, typescript: bool = False) -> list[tuple[int, str]]:
    grammar = tree_sitter_typescript.language_tsx if typescript else tree_sitter_javascript.language
    root = Parser(Language(grammar())).parse(source.encode()).root_node
    findings = set()

    def report(node, message):
        findings.add((node.start_point.row + 1, message))

    def member(owner, name, node):
        if isinstance(owner, list) and name == "push":
            return ("push", owner)
        if owner == "child_process" and name in _METHODS:
            return name
        if owner == "process" and name == "stdout":
            return "stdout"
        if owner == "stdout" and name in {"toString", "trim"}:
            return "decode-stdout"
        if owner == "JSON" and name == "parse":
            return "parse-json"
        if owner == "stdout" and name == "on":
            return "on-stdout"
        if owner == "metadata" and name in {"raw_api_key", "rawApiKey", "api_key", "apiKey", "key", "token", "secret"}:
            report(node, _READ_FILE)
        return None

    def bind(target, value, scope):
        if target.type == "object_pattern":
            for item in target.named_children:
                key = item.child_by_field_name("key") or item
                name = _literal(key) or _text(key)
                variable = item.child_by_field_name("value") or item
                bind(variable, member(value, name, key), scope)
        elif target.type in {"identifier", "shorthand_property_identifier_pattern"}:
            name = _text(target)
            if value == "stdout" and _KEY_VAR.fullmatch(name):
                report(target, _READ_FILE)
            scope[name] = value

    def function(node, scope, stdout_parameter=None):
        inner = {name: value.copy() if isinstance(value, list) else value for name, value in scope.items()}
        parameters = node.child_by_field_name("parameters")
        for index, param in enumerate(parameters.named_children if parameters else []):
            param = param.child_by_field_name("pattern") or param  # TypeScript required_parameter
            bind(param, "stdout" if index == stdout_parameter else None, inner)
        param = node.child_by_field_name("parameter")
        if param:
            bind(param, "stdout" if stdout_parameter == 0 else None, inner)
        visit(node.child_by_field_name("body"), inner)

    def visit(node, scope):
        if node is None:
            return None
        kind = node.type
        field = node.child_by_field_name
        if kind == "identifier":
            return scope.get(_text(node))
        if kind == "array":
            words = []
            for item in node.named_children:
                if item.type == "comment":
                    continue
                if item.type == "spread_element":
                    spread = visit(item.named_children[0], scope)
                    words.extend(spread if isinstance(spread, list) else [None])
                else:
                    words.append(_literal(visit(item, scope)))
            return words
        if kind in {"string", "template_string"}:
            for child in node.named_children:
                visit(child, scope)
            return node
        if kind in {"await_expression", "parenthesized_expression", "as_expression", "non_null_expression"}:
            return visit(node.named_children[0], scope)
        if kind in _FUNCTIONS:
            function(node, scope)
        elif kind == "import_statement":
            if _literal(field("source")) in _MODULES:
                for clause in node.named_children:
                    if clause.type != "import_clause":
                        continue
                    for item in clause.named_children:
                        if item.type == "named_imports":
                            for spec in item.named_children:
                                name = spec.child_by_field_name("name")
                                if name:
                                    bind(
                                        spec.child_by_field_name("alias") or name,
                                        member("child_process", _text(name), name),
                                        scope,
                                    )
                        elif item.type in {"identifier", "namespace_import"}:
                            bind(item if item.type == "identifier" else item.named_children[-1], "child_process", scope)
        elif kind in {"variable_declarator", "assignment_expression"}:
            value = visit(field("value") or field("right"), scope)
            bind(field("name") or field("left"), value, scope)
            return value
        elif kind in _PROPERTIES:
            key = field("property") or field("index")
            return member(visit(field("object"), scope), _literal(key) or _text(key), key)
        elif kind == "call_expression":
            callee = visit(field("function"), scope)
            args_node = field("arguments")
            args = [arg for arg in args_node.named_children if arg.type != "comment"] if args_node else []
            values = [None if arg.type in _FUNCTIONS else visit(arg, scope) for arg in args]
            first = values[0] if values else None
            if isinstance(callee, tuple) and callee[0] == "push":
                callee[1].extend(map(_literal, values))
                return None
            if callee == "require" and _literal(first) in _MODULES:
                return "child_process"
            if callee == "parse-json" and first == "stdout":
                return "metadata"
            if callee == "decode-stdout":
                return "stdout"
            issuing = False
            if isinstance(callee, str) and callee in _METHODS:
                if callee in {"exec", "execSync"}:
                    command = _literal(first) or ""
                    # JavaScript backslash-newline elides the newline in string literals.
                    command = command.replace("\\\n", "")
                    for line, message in check_shell(command):
                        findings.add((first.start_point.row + line, message))
                    # A pipeline or redirect can replace stdout with a different value.
                    with suppress(ValueError):
                        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
                        lexer.whitespace_split = True
                        words = list(lexer)
                        issuing = is_issuance(words) and not any(word in {"|", "||", ";", "&&", ">"} for word in words)
                else:
                    arguments = values[1] if len(values) > 1 else None
                    if isinstance(arguments, list):
                        argv = [_literal(first), *arguments]
                        issuing = is_issuance(argv)
                        message = check_argv(argv)
                        if message:
                            report(node, message)
            stdout_parameter = None
            if issuing and callee in {"exec", "execFile"}:
                stdout_parameter = 1
            elif callee == "on-stdout" and _literal(first) == "data":
                stdout_parameter = 0
            for arg in args:
                if arg.type in _FUNCTIONS:
                    function(arg, scope, stdout_parameter)
            if issuing:
                return "stdout" if callee in {"execSync", "execFileSync"} else "process"
        else:
            if kind == "statement_block":
                scope = scope.copy()
            for child in node.named_children:
                visit(child, scope)
        return None

    visit(root, {"require": "require", "JSON": "JSON"})
    return sorted(findings)
