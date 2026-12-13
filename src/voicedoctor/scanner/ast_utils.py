"""Safe Python AST extraction helpers for static Voice AI config analysis."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

from voicedoctor.schema import SourceLocation


class UnknownValue:
    """Sentinel indicating a dynamic AST expression whose value cannot be statically resolved."""


UNKNOWN = UnknownValue()


@dataclass
class ExtractedCall:
    """Represents a resolved function/class instantiation call in source code."""

    name: str
    resolved_name: str
    kwargs: dict[str, Any]
    positional_args: list[Any]
    raw_arg_names: list[str]
    scope_key: str
    assigned_var: str | None
    location: SourceLocation
    node: ast.Call


@dataclass
class ParsedFile:
    """Parsed Python file along with its import symbol map and source lines."""

    path: str
    source: str
    lines: list[str]
    tree: ast.Module
    imports: dict[str, str]  # local alias -> fully qualified symbol


def parse_python_file(path: str, source: str) -> ParsedFile | None:
    """Parse a Python file safely; return None on syntax errors."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return None
    lines = source.splitlines()
    imports = collect_imports(tree)
    return ParsedFile(path=path, source=source, lines=lines, tree=tree, imports=imports)


def collect_imports(tree: ast.Module) -> dict[str, str]:
    """Map local imported names/aliases to their qualified module/symbol names."""
    imports: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                imports[local] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                imports[local] = f"{node.module}.{alias.name}"
    return imports


def dotted_name(node: ast.AST) -> str | None:
    """Convert Name/Attribute (including chained calls) AST node to dotted string like `a.b.C`."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    if isinstance(node, ast.Call):
        return dotted_name(node.func)
    return None


def resolve_symbol(raw_name: str | None, imports: dict[str, str]) -> str:
    """Resolve a dotted symbol name using the file's import table."""
    if not raw_name:
        return ""
    parts = raw_name.split(".")
    head = parts[0]
    if head in imports:
        if len(parts) == 1:
            return imports[head]
        return f"{imports[head]}.{'.'.join(parts[1:])}"
    return raw_name


def snippet_at(lines: list[str], lineno: int) -> str:
    """Return a clean trimmed source line for display."""
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def eval_ast_value(node: ast.AST, env_vars: dict[str, Any] | None = None) -> Any:
    """Safely evaluate literal/dict/list/simple-call AST expressions without executing code."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = eval_ast_value(node.operand, env_vars)
        if isinstance(operand, (int, float)):
            return -operand
        return UNKNOWN
    if isinstance(node, ast.List | ast.Tuple | ast.Set):
        return [
            v
            for elt in node.elts
            if not isinstance((v := eval_ast_value(elt, env_vars)), UnknownValue)
        ]
    if isinstance(node, ast.Dict):
        out: dict[str, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                continue
            key = eval_ast_value(k_node, env_vars)
            val = eval_ast_value(v_node, env_vars)
            if isinstance(key, str) and not isinstance(val, UnknownValue):
                out[key] = val
        return out
    if isinstance(node, ast.Name):
        if env_vars and node.id in env_vars:
            return env_vars[node.id]
        return UNKNOWN
    if isinstance(node, ast.Call):
        raw = dotted_name(node.func)
        if raw:
            kwargs: dict[str, Any] = {}
            for kw in node.keywords:
                if kw.arg is not None:
                    val = eval_ast_value(kw.value, env_vars)
                    if not isinstance(val, UnknownValue):
                        kwargs[kw.arg] = val
            return {"__call__": raw, **kwargs}
    return UNKNOWN


def collect_local_assignments(tree: ast.AST) -> dict[str, Any]:
    """Collect simple variable assignments in module/function bodies for shallow variable resolution."""
    env: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                val = eval_ast_value(node.value, env)
                if not isinstance(val, UnknownValue):
                    env[target.id] = val
    return env


def _collect_var_names_in_expr(node: ast.AST) -> list[str]:
    """Collect variable identifiers referenced inside list/call arguments (e.g. Pipeline([stt, tts]))."""
    names: list[str] = []
    if isinstance(node, ast.Name):
        names.append(node.id)
    elif isinstance(node, ast.List | ast.Tuple | ast.Set):
        for elt in node.elts:
            names.extend(_collect_var_names_in_expr(elt))
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            names.append(node.func.value.id)
    return names


def extract_calls(parsed: ParsedFile) -> list[ExtractedCall]:
    """Extract all calls in a parsed file with scope, variable binding, and evaluated kwargs."""
    local_env = collect_local_assignments(parsed.tree)
    calls: list[ExtractedCall] = []

    def _visit(node: ast.AST, scope_name: str, assigned_var: str | None = None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            next_scope = f"{parsed.path}::{node.name}"
            for child in ast.iter_child_nodes(node):
                _visit(child, next_scope, None)
            return

        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var_name = node.targets[0].id
            if isinstance(node.value, ast.Call):
                _visit(node.value, scope_name, var_name)
                return

        if isinstance(node, ast.Call):
            raw = dotted_name(node.func)
            if raw:
                resolved = resolve_symbol(raw, parsed.imports)
                kwargs: dict[str, Any] = {}
                for kw in node.keywords:
                    if kw.arg is not None:
                        val = eval_ast_value(kw.value, local_env)
                        if not isinstance(val, UnknownValue):
                            kwargs[kw.arg] = val

                pos_args: list[Any] = []
                raw_arg_names: list[str] = []
                for arg in node.args:
                    val = eval_ast_value(arg, local_env)
                    pos_args.append(None if isinstance(val, UnknownValue) else val)
                    raw_arg_names.extend(_collect_var_names_in_expr(arg))
                for kw in node.keywords:
                    raw_arg_names.extend(_collect_var_names_in_expr(kw.value))

                loc = SourceLocation(
                    file=parsed.path,
                    line=node.lineno,
                    snippet=snippet_at(parsed.lines, node.lineno),
                )
                calls.append(
                    ExtractedCall(
                        name=raw,
                        resolved_name=resolved,
                        kwargs=kwargs,
                        positional_args=pos_args,
                        raw_arg_names=list(dict.fromkeys(raw_arg_names)),
                        scope_key=scope_name,
                        assigned_var=assigned_var,
                        location=loc,
                        node=node,
                    )
                )

        for child in ast.iter_child_nodes(node):
            _visit(child, scope_name, None)

    _visit(parsed.tree, f"{parsed.path}::<module>")
    return calls


def _iter_same_scope_calls(node: ast.AST) -> list[ast.Call]:
    """Collect Call nodes inside an async body without descending into nested def/async def/class."""
    calls: list[ast.Call] = []

    def _visit(current: ast.AST) -> None:
        for child in ast.iter_child_nodes(current):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(child, ast.Call):
                calls.append(child)
            _visit(child)

    _visit(node)
    return calls


def find_blocking_calls_in_async(parsed: ParsedFile) -> list[tuple[str, str, str, SourceLocation]]:
    """Detect synchronous blocking calls inside `async def` functions."""
    findings: list[tuple[str, str, str, SourceLocation]] = []
    sync_http_calls = (
        "requests.get",
        "requests.post",
        "requests.put",
        "requests.delete",
        "requests.patch",
        "requests.head",
        "requests.options",
        "requests.request",
        "urllib.request.urlopen",
        "httpx.get",
        "httpx.post",
        "httpx.put",
        "httpx.delete",
        "httpx.request",
    )

    for node in ast.walk(parsed.tree):
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        for child in _iter_same_scope_calls(node):
            raw = dotted_name(child.func)
            if not raw:
                continue
            resolved = resolve_symbol(raw, parsed.imports)
            loc = SourceLocation(
                file=parsed.path,
                line=child.lineno,
                snippet=snippet_at(parsed.lines, child.lineno),
            )
            if resolved == "time.sleep" or raw == "time.sleep":
                findings.append(("time_sleep_in_async", resolved, node.name, loc))
            elif resolved in sync_http_calls or raw in sync_http_calls:
                findings.append(("sync_http_in_async", resolved, node.name, loc))
            elif resolved in ("subprocess.run", "subprocess.check_output", "os.system"):
                findings.append(("sync_subprocess_in_async", resolved, node.name, loc))
    return findings
