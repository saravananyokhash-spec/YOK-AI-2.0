"""Language-aware static evidence analyzers for verification."""

from __future__ import annotations

import ast
import re


def strip_js_comments_and_strings(source: str) -> str:
    """Remove JS/TS comments and replace string/template literal contents with placeholders."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Block comment
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            out.append(" ")
            continue
        # String or template literals
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == quote:
                    i += 1
                    break
                i += 1
            out.append('""')
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_matching_paren(text: str, open_idx: int) -> int:
    """Return index of matching ')' for '(' at open_idx, or -1."""
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Return index of matching '}' for '{' at open_idx, or -1."""
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _is_simple_js_ref(expr: str) -> bool:
    """Return True if expr is a simple JS identifier or dotted property reference."""
    return bool(re.fullmatch(r"[a-zA-Z_$][a-zA-Z0-9_$.]*", expr))


def _is_zero_guard_expr(cond: str, divisor_expr: str) -> bool:
    """Return True if condition unconditionally checks that divisor_expr is zero."""
    if not _is_simple_js_ref(divisor_expr) or "&&" in cond:
        return False
    tgt = re.escape(divisor_expr)
    lb = r"(?<![\w.$])"
    rb = r"(?![\w.$])"
    patterns = [
        rf"{lb}{tgt}{rb}\s*===?\s*0(?:\.0+)?\b",
        rf"\b0(?:\.0+)?\s*===?\s*{lb}{tgt}{rb}",
        rf"(?<![!=])!\s*{lb}{tgt}{rb}",
        rf"\b(?:Number|parseFloat|parseInt)\s*\(\s*{lb}{tgt}{rb}(?:\s*,\s*\d+)?\s*\)\s*===?\s*0(?:\.0+)?\b",
        rf"\b0(?:\.0+)?\s*===?\s*(?:Number|parseFloat|parseInt)\s*\(\s*{lb}{tgt}{rb}(?:\s*,\s*\d+)?\s*\)",
    ]
    return any(re.search(pat, cond) for pat in patterns)


def _is_nonzero_guard_expr(cond: str, divisor_expr: str) -> bool:
    """Return True if condition unconditionally checks that divisor_expr is non-zero."""
    if not _is_simple_js_ref(divisor_expr) or "||" in cond:
        return False
    tgt = re.escape(divisor_expr)
    lb = r"(?<![\w.$])"
    rb = r"(?![\w.$])"
    patterns = [
        rf"{lb}{tgt}{rb}\s*!==?\s*0(?:\.0+)?\b",
        rf"\b0(?:\.0+)?\s*!==?\s*{lb}{tgt}{rb}",
        rf"{lb}{tgt}{rb}\s*[><]\s*0(?:\.0+)?\b",
        rf"\bBoolean\s*\(\s*{lb}{tgt}{rb}\s*\)",
        rf"^\s*{lb}{tgt}{rb}\s*$",
    ]
    return any(re.search(pat, cond) for pat in patterns)


def _js_block_guarantees_abort(body_text: str) -> bool:
    """Return True if JS block contains a top-level return, throw, or break."""
    top_level: list[str] = []
    brace_depth = 0
    paren_depth = 0
    i = 0
    n = len(body_text)
    while i < n:
        ch = body_text[i]
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif brace_depth == 0 and paren_depth == 0:
            # Skip single-statement nested `if (...) stmt;` without braces
            if body_text[i:].startswith("if") and (i == 0 or not body_text[i - 1].isalnum()):
                m = re.match(r"if\s*\(", body_text[i:])
                if m:
                    close_p = _find_matching_paren(body_text, i + m.end() - 1)
                    if close_p != -1:
                        rest = body_text[close_p + 1 :].lstrip()
                        if not rest.startswith("{"):
                            semi = body_text.find(";", close_p + 1)
                            if semi != -1:
                                i = semi + 1
                                continue
            top_level.append(ch)
        i += 1
    return bool(re.search(r"\b(?:return|throw|break)\b", "".join(top_level)))


def _js_divisor_reassigned(between: str, divisor_expr: str) -> bool:
    """Return True if divisor_expr or its base object is reassigned between guard and division."""
    if not _is_simple_js_ref(divisor_expr):
        return False
    targets = [divisor_expr]
    base = divisor_expr.split(".")[0]
    if base != divisor_expr:
        targets.append(base)
    for raw_tgt in targets:
        tgt = re.escape(raw_tgt)
        lb = r"(?<![\w.$])"
        rb = r"(?![\w.$])"
        if re.search(
            rf"{lb}{tgt}{rb}\s*(?:[+\-*/%]?=)(?!=)|"
            rf"{lb}{tgt}{rb}\s*(?:\+\+|--)|"
            rf"(?:\+\+|--)\s*{lb}{tgt}{rb}",
            between,
        ):
            return True
    return False


def _is_js_division_guarded(cleaned: str, div_start: int, divisor_expr: str) -> bool:
    """Check whether a JS division at div_start is protected by a zero guard."""
    if not _is_simple_js_ref(divisor_expr):
        return False

    # Check ternary guard in the enclosing statement (do NOT split on ':' or '===')
    assign_matches = list(re.finditer(r"(?<![=!<>+\-*/%])=(?!=)", cleaned[:div_start]))
    last_assign = assign_matches[-1].end() if assign_matches else 0
    last_ret = cleaned.rfind("return", 0, div_start)
    last_ret = last_ret + 6 if last_ret != -1 else 0
    stmt_start = max(
        cleaned.rfind(";", 0, div_start) + 1,
        cleaned.rfind("{", 0, div_start) + 1,
        last_assign,
        last_ret,
    )
    stmt_prefix = cleaned[max(0, stmt_start) : div_start]
    q_idx = stmt_prefix.rfind("?")
    if q_idx != -1:
        cond_part = stmt_prefix[:q_idx]
        after_q = stmt_prefix[q_idx + 1 :]
        if ":" in after_q and _is_zero_guard_expr(cond_part, divisor_expr):
            return True
        if ":" not in after_q and _is_nonzero_guard_expr(cond_part, divisor_expr):
            return True

    # Scan all `if (...)` statements before div_start
    for match in re.finditer(r"\bif\s*\(", cleaned[:div_start]):
        open_paren = match.end() - 1
        close_paren = _find_matching_paren(cleaned, open_paren)
        if close_paren == -1 or close_paren >= div_start:
            continue
        cond = cleaned[open_paren + 1 : close_paren]
        rest = cleaned[close_paren + 1 :]
        ws_len = len(rest) - len(rest.lstrip())
        body_start = close_paren + 1 + ws_len
        if body_start >= len(cleaned):
            continue

        if cleaned[body_start] == "{":
            body_end = _find_matching_brace(cleaned, body_start)
            if body_end == -1:
                continue
            body_text = cleaned[body_start + 1 : body_end]
            after_body = cleaned[body_end + 1 :]
        else:
            semi = cleaned.find(";", body_start)
            if semi == -1:
                continue
            body_end = semi
            body_text = cleaned[body_start : semi + 1]
            after_body = cleaned[semi + 1 :]

        # Pattern 1: Early exit `if (divisor === 0) { ... return/throw/break ... }` before div
        if body_end < div_start and _is_zero_guard_expr(cond, divisor_expr):
            between = cleaned[body_end + 1 : div_start]
            if (
                between.count("}") <= between.count("{")
                and _js_block_guarantees_abort(body_text)
                and not _js_divisor_reassigned(between, divisor_expr)
            ):
                return True

        # Pattern 2: `if (divisor === 0) { ... } else { ... div ... }`
        else_match = re.match(r"\s*else\b", after_body)
        if else_match and _is_zero_guard_expr(cond, divisor_expr):
            else_pos = body_end + 1 + else_match.end()
            ws_else = len(cleaned[else_pos:]) - len(cleaned[else_pos:].lstrip())
            else_body_start = else_pos + ws_else
            if else_body_start < len(cleaned) and cleaned[else_body_start] == "{":
                else_end = _find_matching_brace(cleaned, else_body_start)
                if else_body_start < div_start < else_end:
                    between_else = cleaned[else_body_start + 1 : div_start]
                    if not _js_divisor_reassigned(between_else, divisor_expr):
                        return True

        # Pattern 3: `if (divisor !== 0) { ... div ... }`
        if body_start < div_start < body_end and _is_nonzero_guard_expr(cond, divisor_expr):
            between_body = cleaned[body_start + 1 : div_start]
            if not _js_divisor_reassigned(between_body, divisor_expr):
                return True

    return False


def has_js_division_by_zero_guard(source: str) -> tuple[bool, str]:
    """Verify that JS/TS division operations are protected by explicit zero guards."""
    cleaned = strip_js_comments_and_strings(source)
    # Match binary division `<lhs> / <rhs>` or `<lhs> /= <rhs>`, including parenthesized divisors
    div_pattern = re.compile(
        r"(?:[a-zA-Z_$][a-zA-Z0-9_$.]*|\)|\])\s*/=?\s*"
        r"(\([^)]*\)|[a-zA-Z_$][a-zA-Z0-9_$.]*(?:\([^)]*\))?|\d+(?:\.\d+)?)"
    )
    matches = list(div_pattern.finditer(cleaned))
    if not matches:
        if re.search(r"\b(?:eval|Function)\s*\(", cleaned):
            return (
                False,
                "Static verification cannot establish division-by-zero protection through "
                "dynamic expression evaluation. Use explicit arithmetic operations with a "
                "numerical divisor check.",
            )
        return False, "No JavaScript division operation found"

    checked_any = False
    for match in matches:
        divisor = match.group(1)
        # Constant non-zero literal division (e.g. `x / 2`) cannot divide by zero
        if re.fullmatch(r"\d+(?:\.\d+)?", divisor):
            if float(divisor) == 0.0:
                return False, "JavaScript code divides by literal zero"
            continue
        checked_any = True
        if not _is_js_division_guarded(cleaned, match.start(), divisor):
            return (
                False,
                f"JavaScript division by '{divisor}' lacks an explicit zero guard "
                "preventing division",
            )

    if not checked_any:
        return False, "No variable JavaScript division operation found"
    return True, "JavaScript division-by-zero guard verified"


def _ast_divisor_names(node: ast.AST) -> list[str]:
    """Extract identifier names from a Python AST divisor expression."""
    return [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]


def _py_test_checks_zero(test: ast.AST, divisor_names: list[str]) -> bool:
    """Return True if Python `if` condition checks divisor == 0 or not divisor."""
    if len(divisor_names) != 1:
        return False
    if (
        isinstance(test, ast.UnaryOp)
        and isinstance(test.op, ast.Not)
        and isinstance(test.operand, ast.Name)
        and test.operand.id in divisor_names
    ):
        return True
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and len(test.comparators) == 1
        and isinstance(test.ops[0], ast.Eq)
    ):
        left, right = test.left, test.comparators[0]
        if (
            isinstance(left, ast.Name)
            and left.id in divisor_names
            and isinstance(right, ast.Constant)
            and right.value == 0
        ):
            return True
        if (
            isinstance(right, ast.Name)
            and right.id in divisor_names
            and isinstance(left, ast.Constant)
            and left.value == 0
        ):
            return True
    return False


def _py_test_checks_nonzero(test: ast.AST, divisor_names: list[str]) -> bool:
    """Return True if Python `if` condition checks divisor != 0 or truthiness."""
    if len(divisor_names) != 1:
        return False
    if isinstance(test, ast.Name) and test.id in divisor_names:
        return True
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and len(test.comparators) == 1
        and isinstance(test.ops[0], (ast.NotEq, ast.Gt, ast.Lt))
    ):
        left, right = test.left, test.comparators[0]
        if (
            isinstance(left, ast.Name)
            and left.id in divisor_names
            and isinstance(right, ast.Constant)
            and right.value == 0
        ):
            return True
        if (
            isinstance(right, ast.Name)
            and right.id in divisor_names
            and isinstance(left, ast.Constant)
            and left.value == 0
        ):
            return True
    return False


def _py_stmt_aborts(stmts: list[ast.stmt]) -> bool:
    """Return True if statements guarantee an unconditional Raise or Return."""
    for stmt in stmts:
        if isinstance(stmt, (ast.Raise, ast.Return)):
            return True
        if (
            isinstance(stmt, ast.If)
            and stmt.orelse
            and _py_stmt_aborts(stmt.body)
            and _py_stmt_aborts(stmt.orelse)
        ):
            return True
    return False


def _py_stmts_assign_names(stmts: list[ast.stmt], names: list[str]) -> bool:
    """Return True if any statement assigns to any variable in names."""
    target_set = set(names)
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id in target_set:
                        return True
            elif (
                isinstance(node, (ast.AugAssign, ast.AnnAssign))
                and isinstance(node.target, ast.Name)
                and node.target.id in target_set
            ):
                return True
    return False


def _py_div_is_guarded(
    div_node: ast.AST,
    tree: ast.Module,
) -> bool:
    """Check if a Python division AST node is protected by a zero guard or try/except."""
    if isinstance(div_node, ast.BinOp):
        rhs = div_node.right
    elif isinstance(div_node, ast.AugAssign):
        rhs = div_node.value
    else:
        return False

    if isinstance(rhs, ast.Constant) and isinstance(rhs.value, (int, float)):
        return rhs.value != 0

    if not isinstance(rhs, ast.Name):
        return False

    divisor_names = [rhs.id]

    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    curr: ast.AST | None = div_node
    while curr is not None:
        parent = parents.get(id(curr))
        if isinstance(parent, ast.Try) and curr in parent.body:
            for handler in parent.handlers:
                if handler.type is None:
                    return True
                if isinstance(handler.type, ast.Name) and handler.type.id in (
                    "ZeroDivisionError",
                    "ArithmeticError",
                    "Exception",
                ):
                    return True
                if isinstance(handler.type, ast.Tuple) and any(
                    isinstance(e, ast.Name)
                    and e.id in ("ZeroDivisionError", "ArithmeticError", "Exception")
                    for e in handler.type.elts
                ):
                    return True
        if isinstance(parent, ast.If):
            if (
                curr in parent.body
                and _py_test_checks_nonzero(parent.test, divisor_names)
                and not _py_stmts_assign_names(
                    parent.body[: parent.body.index(curr)], divisor_names
                )
            ):
                return True
            if (
                curr in parent.orelse
                and _py_test_checks_zero(parent.test, divisor_names)
                and not _py_stmts_assign_names(
                    parent.orelse[: parent.orelse.index(curr)], divisor_names
                )
            ):
                return True
        if (
            isinstance(parent, ast.IfExp)
            and curr is parent.orelse
            and _py_test_checks_zero(parent.test, divisor_names)
        ):
            return True
        if (
            isinstance(parent, ast.IfExp)
            and curr is parent.body
            and _py_test_checks_nonzero(parent.test, divisor_names)
        ):
            return True
        if parent is not None:
            for field_name in ("body", "orelse"):
                seq = getattr(parent, field_name, None)
                if isinstance(seq, list) and curr in seq:
                    idx = seq.index(curr)
                    for prev_idx in range(idx):
                        prev_stmt = seq[prev_idx]
                        if (
                            isinstance(prev_stmt, ast.If)
                            and _py_test_checks_zero(prev_stmt.test, divisor_names)
                            and _py_stmt_aborts(prev_stmt.body)
                            and not _py_stmts_assign_names(seq[prev_idx + 1 : idx], divisor_names)
                        ):
                            return True
        curr = parent
    return False


def has_python_division_by_zero_guard(source: str) -> tuple[bool, str]:
    """Verify that Python division operations are protected by zero guards or exception handling."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False, "Python source failed AST parsing"

    div_nodes = [
        node
        for node in ast.walk(tree)
        if (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)))
        or (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod))
        )
    ]
    if not div_nodes:
        return False, "No Python division operation found"

    checked_any = False
    for node in div_nodes:
        rhs = node.right if isinstance(node, ast.BinOp) else node.value
        if isinstance(rhs, ast.Constant) and isinstance(rhs.value, (int, float)):
            if rhs.value == 0:
                return False, "Python code divides by literal zero"
            continue
        checked_any = True
        if not _py_div_is_guarded(node, tree):
            return (
                False,
                "Python division lacks an explicit zero guard or ZeroDivisionError handler",
            )

    if not checked_any:
        return False, "No variable Python division operation found"
    return True, "Python division-by-zero guard verified"


def python_source_inconsistencies(source: str, tree: ast.Module) -> list[str]:
    """Find unbound standard module references and literal dict/list API conflicts."""
    import builtins
    import symtable
    import sys

    if any(
        isinstance(n, ast.ImportFrom)
        and any(a.name == "*" for a in n.names)
        or isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in {"exec", "globals", "locals"}
        for n in ast.walk(tree)
    ):
        return []
    try:
        symbols = symtable.symtable(source, "<source>", "exec")
    except SyntaxError as exc:
        return [f"invalid Python scope at line {exc.lineno}: {exc.msg}"]
    bound = {s.get_name() for s in symbols.get_symbols() if s.is_assigned() or s.is_imported()}
    tables = [symbols]
    issues = []
    while tables:
        table = tables.pop()
        tables.extend(table.get_children())
        for sym in table.get_symbols():
            name = sym.get_name()
            if (
                sym.is_global()
                and sym.is_referenced()
                and name in sys.stdlib_module_names
                and name not in bound
                and not hasattr(builtins, name)
            ):
                issues.append(f"unbound standard-library name {name!r} in {table.get_name()}")
    funcs = {
        f.name: f for f in tree.body if isinstance(f, ast.FunctionDef) and not f.decorator_list
    }
    fn_tables = {t.get_name(): t for t in symbols.get_children()}
    scope_breaks = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Lambda,
    )
    comp_types = (ast.ListComp, ast.SetComp, ast.DictComp)

    def _comp_targets(comp: ast.AST) -> set[str]:
        targets: set[str] = set()
        for gen in getattr(comp, "generators", ()):
            for n in ast.walk(gen.target):
                if isinstance(n, ast.Name):
                    targets.add(n.id)
        return targets

    def _walk_local_scope(
        node: ast.AST,
        loads: dict[str, int],
        stores: dict[str, int],
        seq: list[int],
        ignored: frozenset[str] = frozenset(),
    ) -> None:
        if isinstance(node, scope_breaks):
            return
        if isinstance(node, ast.GeneratorExp):
            gens = node.generators
            if gens:
                _walk_local_scope(gens[0].iter, loads, stores, seq, ignored)
            return
        if isinstance(node, comp_types):
            inner_ignored = ignored | _comp_targets(node)
            for gen in node.generators:
                _walk_local_scope(gen.iter, loads, stores, seq, inner_ignored)
                for cond in gen.ifs:
                    _walk_local_scope(cond, loads, stores, seq, inner_ignored)
            for field_name in ("elt", "key", "value"):
                sub = getattr(node, field_name, None)
                if sub is not None:
                    _walk_local_scope(sub, loads, stores, seq, inner_ignored)
            return
        if isinstance(node, ast.Assign):
            _walk_local_scope(node.value, loads, stores, seq, ignored)
            for target in node.targets:
                _walk_local_scope(target, loads, stores, seq, ignored)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                _walk_local_scope(node.value, loads, stores, seq, ignored)
            _walk_local_scope(node.target, loads, stores, seq, ignored)
            return
        if isinstance(node, ast.AugAssign):
            _walk_local_scope(node.value, loads, stores, seq, ignored)
            if isinstance(node.target, ast.Name) and node.target.id not in ignored:
                seq[0] += 1
                loads.setdefault(node.target.id, seq[0])
                seq[0] += 1
                stores.setdefault(node.target.id, seq[0])
            else:
                _walk_local_scope(node.target, loads, stores, seq, ignored)
            return
        if isinstance(node, ast.Name):
            if node.id not in ignored:
                seq[0] += 1
                if isinstance(node.ctx, ast.Load):
                    loads.setdefault(node.id, seq[0])
                elif isinstance(node.ctx, (ast.Store, ast.Del)):
                    stores.setdefault(node.id, seq[0])
            return
        if isinstance(node, ast.ExceptHandler) and node.name and node.name not in ignored:
            seq[0] += 1
            stores.setdefault(node.name, seq[0])
        for child in ast.iter_child_nodes(node):
            _walk_local_scope(child, loads, stores, seq, ignored)

    for fn_name, fn_node in funcs.items():
        fn_tab = fn_tables.get(fn_name)
        if fn_tab is None:
            continue
        params = {
            *(a.arg for a in fn_node.args.posonlyargs),
            *(a.arg for a in fn_node.args.args),
            *(a.arg for a in fn_node.args.kwonlyargs),
        }
        if fn_node.args.vararg:
            params.add(fn_node.args.vararg.arg)
        if fn_node.args.kwarg:
            params.add(fn_node.args.kwarg.arg)
        loads: dict[str, int] = {}
        stores: dict[str, int] = {}
        seq = [0]
        for stmt in fn_node.body:
            _walk_local_scope(stmt, loads, stores, seq)
        for sym in fn_tab.get_symbols():
            name = sym.get_name()
            if (
                sym.is_local()
                and not sym.is_parameter()
                and not sym.is_global()
                and name not in params
                and name in loads
                and name in stores
                and loads[name] < stores[name]
            ):
                issues.append(
                    f"unbound local variable {name!r} referenced before assignment in {fn_name}"
                )
    for caller in funcs.values():
        for branch in ast.walk(caller):
            body = getattr(branch, "body", None)
            if not isinstance(body, list):
                continue
            for init, use in zip(body, body[1:], strict=False):
                if not (
                    isinstance(init, ast.Assign)
                    and len(init.targets) == 1
                    and isinstance(init.targets[0], ast.Name)
                    and isinstance(init.value, ast.Call)
                    and isinstance(init.value.func, ast.Name)
                    and isinstance(use, ast.Expr)
                    and isinstance(use.value, ast.Call)
                    and isinstance(use.value.func, ast.Attribute)
                    and use.value.func.attr == "append"
                    and isinstance(use.value.func.value, ast.Name)
                    and use.value.func.value.id == init.targets[0].id
                ):
                    continue
                producer = funcs.get(init.value.func.id)
                if not producer or any(
                    isinstance(n, (ast.FunctionDef, ast.ClassDef))
                    for stmt in producer.body
                    for n in ast.walk(stmt)
                ):
                    continue
                if any(
                    isinstance(n, ast.Return) and isinstance(n.value, ast.Dict)
                    for n in ast.walk(producer)
                ):
                    issues.append(
                        f"{producer.name} can return a dict; {caller.name} expects append"
                    )
    return sorted(set(issues))


def storage_requirement_conflicts(task: str, source: str) -> list[str]:
    """Identify direct current-directory file opens that contradict explicit portability."""
    if not re.search(
        r"(?:independent\w* of|regardless of|not depend on) "
        r"(?:the )?(?:current )?working directory",
        task,
        re.I,
    ):
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"invalid source at line {exc.lineno}: {exc.msg}"]
    conflicts = []
    for call in ast.walk(tree):
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "open"
            and call.args
        ):
            continue
        if any(
            isinstance(n, ast.Call)
            and ast.unparse(n.func) in {"os.getcwd", "Path.cwd", "pathlib.Path.cwd"}
            for n in ast.walk(call.args[0])
        ):
            conflicts.append(
                f"line {call.lineno}: file location explicitly uses the working directory"
            )
    if re.search(r"\bempty\b", task, re.I):
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or len(fn.body) != 1:
                continue
            guard = fn.body[0]
            if not isinstance(guard, ast.Try) or len(guard.body) != 1:
                continue
            if not all(
                isinstance(h.type, ast.Name) and h.type.id == "FileNotFoundError"
                for h in guard.handlers
            ):
                continue
            block = guard.body[0]
            if not isinstance(block, ast.With) or len(block.body) != 1:
                continue
            ret = block.body[0]
            if (
                isinstance(ret, ast.Return)
                and isinstance(ret.value, ast.Call)
                and ast.unparse(ret.value.func) == "json.load"
            ):
                conflicts.append(f"line {ret.lineno}: empty JSON raises an uncaught decoding error")
    return conflicts


def _strip_js_literals_and_comments(source: str) -> str:
    """Replace JS comments, strings, and regex literals with spaces while preserving lines."""
    out: list[str] = []
    n = len(source)
    i = 0
    prev_sig = ";"
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            if i < n - 1:
                out.extend((" ", " "))
                i += 2
            prev_sig = " "
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = source[i]
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == "\\" and i < n:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
                    continue
                if c == quote:
                    break
            prev_sig = ")"
            continue
        if ch == "`":
            out.append(" ")
            i += 1
            tmpl_expr_depth = 0
            while i < n:
                c = source[i]
                if tmpl_expr_depth == 0:
                    if c == "\\" and i + 1 < n:
                        out.append("\n" if source[i] == "\n" else " ")
                        i += 1
                        out.append("\n" if source[i] == "\n" else " ")
                        i += 1
                        continue
                    if c == "$" and i + 1 < n and source[i + 1] == "{":
                        out.extend(("(", " "))
                        i += 2
                        tmpl_expr_depth = 1
                        continue
                    out.append("\n" if c == "\n" else " ")
                    i += 1
                    if c == "`":
                        break
                else:
                    if c == "{":
                        tmpl_expr_depth += 1
                    elif c == "}":
                        tmpl_expr_depth -= 1
                        if tmpl_expr_depth == 0:
                            out.append(")")
                            i += 1
                            continue
                    out.append(c)
                    i += 1
            prev_sig = ")"
            continue
        if ch == "/" and prev_sig in "=([,:;!&|?{};\n":
            out.append(" ")
            i += 1
            in_class = False
            while i < n:
                c = source[i]
                if c == "\n":
                    out.append("\n")
                    i += 1
                    break
                out.append(" ")
                i += 1
                if c == "\\" and i < n:
                    out.append(" ")
                    i += 1
                    continue
                if c == "[":
                    in_class = True
                elif c == "]":
                    in_class = False
                elif c == "/" and not in_class:
                    break
            while i < n and source[i].isalpha():
                out.append(" ")
                i += 1
            prev_sig = ")"
            continue
        out.append(ch)
        if not ch.isspace():
            prev_sig = ch
        i += 1
    return "".join(out)


def js_const_reassignments(source: str) -> list[str]:
    """Detect provable reassignments of lexical JavaScript `const` bindings."""
    cleaned = _strip_js_literals_and_comments(source)
    scopes: list[dict[str, set[str]]] = [{"const": set(), "other": set()}]
    pending_params: set[str] = set()
    issues: list[str] = []

    token_re = re.compile(
        r"(?:\+\+|--|[+\-*/%&|^]=|===|!==|==|=>|!=|<=|>=|\?\.|\.\.\.|"
        r"[{}()\[\];,.:=<>]|"
        r"[A-Za-z_$][\w$]*)"
    )
    tokens = list(token_re.finditer(cleaned))
    decl_mode: str | None = None
    in_decl_lhs = False
    init_depth = 0
    i = 0

    def _lookup_is_const(ident: str) -> bool:
        for frame in reversed(scopes):
            if ident in frame["other"]:
                return False
            if ident in frame["const"]:
                return True
        return False

    def _line_of(pos: int) -> int:
        return cleaned.count("\n", 0, pos) + 1

    while i < len(tokens):
        tok = tokens[i].group(0)
        pos = tokens[i].start()
        prev_tok = tokens[i - 1].group(0) if i > 0 else ""
        next_tok = tokens[i + 1].group(0) if i + 1 < len(tokens) else ""

        if tok == "{":
            scopes.append({"const": set(), "other": set(pending_params)})
            pending_params.clear()
            if decl_mode and not in_decl_lhs:
                init_depth += 1
            elif in_decl_lhs:
                pass
            else:
                decl_mode = None
                in_decl_lhs = False
                init_depth = 0
            i += 1
            continue
        if tok == "}":
            if len(scopes) > 1:
                scopes.pop()
            if decl_mode and not in_decl_lhs and init_depth > 0:
                init_depth -= 1
            elif not in_decl_lhs:
                decl_mode = None
                init_depth = 0
            i += 1
            continue
        if tok == ";":
            decl_mode = None
            in_decl_lhs = False
            init_depth = 0
            i += 1
            continue

        if tok in {"const", "let", "var"} and prev_tok not in {".", "?."}:
            decl_mode = tok
            in_decl_lhs = True
            init_depth = 0
            i += 1
            continue

        if tok in {"(", "["}:
            if decl_mode and not in_decl_lhs:
                init_depth += 1
            i += 1
            continue
        if tok in {")", "]"}:
            if decl_mode and not in_decl_lhs and init_depth > 0:
                init_depth -= 1
            i += 1
            continue

        if tok == "function" and prev_tok not in {".", "?."}:
            j = i + 1
            if j < len(tokens) and re.fullmatch(r"[A-Za-z_$][\w$]*", tokens[j].group(0)):
                scopes[-1]["other"].add(tokens[j].group(0))
                j += 1
            if j < len(tokens) and tokens[j].group(0) == "(":
                depth = 1
                j += 1
                while j < len(tokens) and depth > 0:
                    t = tokens[j].group(0)
                    if t == "(":
                        depth += 1
                    elif t == ")":
                        depth -= 1
                    elif depth == 1 and re.fullmatch(r"[A-Za-z_$][\w$]*", t):
                        pt = tokens[j - 1].group(0) if j > 0 else ""
                        if pt in {"(", ",", "..."}:
                            pending_params.add(t)
                    j += 1
            i += 1
            continue

        if decl_mode and in_decl_lhs:
            if tok == "=":
                in_decl_lhs = False
            elif tok in {"in", "of"}:
                in_decl_lhs = False
                decl_mode = None
            elif re.fullmatch(r"[A-Za-z_$][\w$]*", tok) and tok not in {"in", "of"}:
                bucket = "const" if decl_mode == "const" else "other"
                scopes[-1][bucket].add(tok)
                if next_tok in {"in", "of"}:
                    pending_params.add(tok)
            i += 1
            continue

        if decl_mode and tok == "," and init_depth == 0:
            in_decl_lhs = True
            i += 1
            continue

        if tok in {"++", "--"} and re.fullmatch(r"[A-Za-z_$][\w$]*", next_tok):
            if _lookup_is_const(next_tok):
                issues.append(
                    f"line {_line_of(pos)}: reassignment of const variable {next_tok!r}"
                )
            i += 2
            continue

        if (
            re.fullmatch(r"[A-Za-z_$][\w$]*", tok)
            and tok not in {"const", "let", "var", "return", "typeof", "delete", "void", "new"}
            and prev_tok not in {".", "?."}
            and next_tok
            in {
                "=",
                "+=",
                "-=",
                "*=",
                "/=",
                "%=",
                "**=",
                "&&=",
                "||=",
                "??=",
                "++",
                "--",
            }
            and _lookup_is_const(tok)
        ):
            issues.append(f"line {_line_of(pos)}: reassignment of const variable {tok!r}")
        i += 1
    return sorted(set(issues))


def js_unsafe_innerhtml_interpolations(source: str) -> list[str]:
    """Detect template/concatenated dynamic interpolation directly into .innerHTML."""
    if re.search(
        r"\b(?:escapeHtml|escapeHTML|sanitizeHtml|DOMPurify|textToHtml)\b",
        source,
    ):
        return []
    no_comments = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    for m in re.finditer(
        r"\.innerHTML\s*(?:\+?=)\s*`([^`]*)`",
        no_comments,
        re.S,
    ):
        tmpl = m.group(1)
        if "${" in tmpl and "<" in tmpl:
            return [
                "unsafe innerHTML template interpolation with dynamic values "
                "(use createElement/textContent or escape user fields)"
            ]
    return []


def js_unbound_event_handlers(source: str) -> list[str]:
    """Conservatively detect addEventListener(..., handler) where handler is undefined."""
    cleaned = _strip_js_literals_and_comments(source)
    declared = set(re.findall(r"\bfunction\s+([A-Za-z_$][\w$]*)", cleaned))
    declared.update(re.findall(r"\bclass\s+([A-Za-z_$][\w$]*)", cleaned))
    declared.update(re.findall(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)", cleaned))
    for imp in re.finditer(r"\bimport\s+([^;=\n]+?)\s+from\b", cleaned):
        for sym in re.findall(r"[A-Za-z_$][\w$]*", imp.group(1)):
            if sym != "as":
                declared.add(sym)
    params: set[str] = set()
    for pm in re.finditer(
        r"(?:\bfunction\s*(?:[A-Za-z_$][\w$]*)?\s*\(([^)]*)\)|\(([^)]*)\)\s*=>)",
        cleaned,
    ):
        raw_params = pm.group(1) or pm.group(2) or ""
        params.update(re.findall(r"[A-Za-z_$][\w$]*", raw_params))
    declared.update(params)
    issues: list[str] = []
    for m in re.finditer(
        r"\.addEventListener\s*\(\s*['\"][A-Za-z_:-]+['\"]\s*,\s*([A-Za-z_$][\w$]*)\s*[,)]",
        source,
    ):
        fn = m.group(1)
        if fn in {"function", "async"} or fn in declared:
            continue
        issues.append(f"unresolved event listener handler {fn!r}")
    return sorted(set(issues))


def js_function_bodies(source: str) -> dict[str, bool]:
    """Map uniquely named block-bodied JS functions to whether they contain code."""
    cleaned = _strip_js_literals_and_comments(source)
    bodies = {}
    duplicates = set()
    for match in re.finditer(
        r"\b(?:function\s+([\w$]+)\s*\([^()]*\)|(?:const|let|var)\s+([\w$]+)"
        r"\s*=\s*(?:async\s+)?(?:\([^()]*\)|[\w$]+)\s*=>)\s*\{", cleaned
    ):
        name = match[1] or match[2]
        if name in bodies:
            duplicates.add(name)
        bodies[name] = not bool(re.match(r"[\s;]*\}", cleaned[match.end():]))
    return {name: active for name, active in bodies.items() if name not in duplicates}


def js_behavior_regressions(original: str, candidate: str) -> list[str]:
    previous = js_function_bodies(original)
    return [f"implemented function {name!r} replaced with an empty body"
            for name, active in js_function_bodies(candidate).items()
            if not active and previous.get(name)]
