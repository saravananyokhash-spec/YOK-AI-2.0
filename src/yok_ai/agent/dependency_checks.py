"""Conservative dependency inspection; never imports workspace code."""

import ast
import re
import sys
import tomllib
from html.parser import HTMLParser
from urllib.parse import urlsplit

from yok_ai.agent.static_analysis import (
    _strip_js_literals_and_comments,
    js_const_reassignments,
    js_function_bodies,
    js_unbound_event_handlers,
    js_unsafe_innerhtml_interpolations,
    python_source_inconsistencies,
)
from yok_ai.tools.mvp import entries, safe_path


class AssetParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []
        self.unknown_script_environment = False
        self.html_attributes: set[str] = set()
        self.script_tags: list[tuple[str, bool]] = []
        self.style_tags: list[str] = []
        self.element_ids: set[str] = set()
        self.element_classes: set[str] = set()
        self.inline_handlers: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        self.html_attributes.update(attr_map)
        if tag == "script" and (not attr_map.get("src") or
                urlsplit(attr_map["src"]).netloc or "async" in attr_map or "defer" in attr_map):
            self.unknown_script_environment = True
        if attr_map.get("id"):
            self.element_ids.add(str(attr_map["id"]).strip())
        if attr_map.get("class"):
            self.element_classes.update(str(attr_map["class"]).split())
        for attr_name, attr_val in attrs:
            if attr_name.lower().startswith("on") and attr_val:
                m = re.match(
                    r"^\s*(?:(?:window|globalThis)\.)?([A-Za-z_$][\w$]*)\s*\(", str(attr_val)
                )
                if m:
                    self.inline_handlers.append((attr_name.lower(), m.group(1)))
        key = {"script": "src", "img": "src", "link": "href"}.get(tag)
        value = attr_map.get(key, "")
        parsed = urlsplit(value)
        if value and not parsed.scheme and not parsed.netloc and parsed.path:
            self.paths.append(parsed.path)
            if tag == "script":
                is_module = str(attr_map.get("type", "")).strip().lower() == "module"
                self.script_tags.append((parsed.path, is_module))
            elif tag == "link" and (
                "stylesheet" in str(attr_map.get("rel", "")).lower()
                or parsed.path.lower().endswith(".css")
            ):
                self.style_tags.append(parsed.path)


def dependency_issues(root):
    issues = []
    files = [p for p in entries(root) if p.is_file()]
    external = set()
    requirements = safe_path(root, "requirements.txt")
    if requirements.is_file():
        for line in requirements.read_text(encoding="utf-8-sig").splitlines():
            match = re.match(r"^([A-Za-z0-9_][A-Za-z0-9_.-]*)", line.strip())
            if match:
                external.add(match[1].lower().replace("-", "_"))
    manifest = safe_path(root, "pyproject.toml")
    if manifest.is_file():
        try:
            declarations = (
                tomllib.loads(manifest.read_text(encoding="utf-8-sig"))
                .get("project", {})
                .get("dependencies", [])
            )
        except (ValueError, UnicodeError):
            declarations = []
        for item in declarations:
            match = re.match(r"^[A-Za-z0-9_.-]+", str(item))
            if match:
                external.add(match[0].lower().replace("-", "_"))
    trees = {}
    for path in files:
        if path.suffix == ".py":
            try:
                trees[path] = ast.parse(path.read_text(encoding="utf-8-sig"))
            except (SyntaxError, UnicodeError) as exc:
                issues.append(f"Invalid Python syntax: {path.relative_to(root)}: {exc}")
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            modules = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for module in modules:
                first = module.split(".")[0]
                if first == "pytest" and (
                    path.name.startswith("test_") or path.name == "conftest.py"
                ):
                    continue
                relative = isinstance(node, ast.ImportFrom) and node.level
                if not relative and (first in sys.stdlib_module_names or first.lower() in external):
                    continue
                base = path.parent if relative else root
                if relative:
                    for _ in range(node.level - 1):
                        base = base.parent
                stem = base.joinpath(*module.split(".")) if module else base
                candidates = [stem.with_suffix(".py"), stem / "__init__.py"]
                if not relative:
                    src_stem = root.joinpath("src", *module.split("."))
                    candidates += [src_stem.with_suffix(".py"), src_stem / "__init__.py"]
                    candidates += [path.parent.joinpath(*module.split(".")).with_suffix(".py")]
                candidates = [safe_path(root, str(p)) for p in candidates]
                target = next((p for p in candidates if p in trees), None)
                if target is None:
                    issues.append(
                        f"{path.relative_to(root)}: unresolved module {module!r}; "
                        "provide the local module or declare the external dependency"
                    )
                    continue
                if isinstance(node, ast.ImportFrom):
                    exported = {
                        n.id
                        for stmt in trees[target].body
                        if isinstance(stmt, (ast.Assign, ast.AnnAssign))
                        for n in ast.walk(stmt)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                    }
                    exported.update(
                        n.name
                        for n in trees[target].body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    )
                    for n in trees[target].body:
                        if isinstance(n, (ast.Import, ast.ImportFrom)):
                            exported.update(a.asname or a.name.split(".")[0] for a in n.names)
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in exported:
                            child = safe_path(root, str(target.parent / (alias.name + ".py")))
                            if not child.is_file():
                                issues.append(
                                    f"{path.relative_to(root)}: unresolved interface "
                                    f"{module}.{alias.name}"
                                )
    for path in files:
        if path.suffix.lower() in {".html", ".htm"}:
            parser = AssetParser()
            parser.feed(path.read_text(encoding="utf-8-sig"))
            for asset in parser.paths:
                target = safe_path(
                    root, str((root if asset.startswith("/") else path.parent) / asset.lstrip("/"))
                )
                if not target.is_file():
                    issues.append(
                        f"{path.relative_to(root)}: missing frontend asset "
                        f"{target.relative_to(root).as_posix()}"
                    )
    return sorted(set(issues))


_JS_EXTS = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")
_PLACEHOLDER_COMMENT_RE = re.compile(
    r"(?://|#|/\*)\s*(?:TODO|FIXME|placeholder|stub|not\s+implemented|"
    r"(?:add|implement|wire)\s+(?:event\s+listeners?|handlers?|logic|code)\s+here)\b",
    re.IGNORECASE,
)


def _js_exports(text: str) -> set[str]:
    """Extract exported symbol names from JS/TS source."""
    exported: set[str] = set()
    for m in re.finditer(
        r"\bexport\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|let|var)\s+([A-Za-z_$][\w$]*)",
        text,
    ):
        exported.add(m.group(1))
    for m in re.finditer(r"\bexport\s*\{([^}]+)\}", text):
        for part in m.group(1).split(","):
            name = part.strip().split(" as ")[-1].strip()
            if name:
                exported.add(name)
    return exported


def workspace_interfaces(root, *, max_modules=16):
    """Bounded current-source interface evidence; no imports, defaults, or code execution."""
    interfaces = {}
    for path in entries(root):
        if not path.is_file() or path.suffix not in {".py", ".js", ".mjs", ".ts", ".tsx"}:
            continue
        if path.stat().st_size > 100_000:
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if path.suffix != ".py":
            interfaces[rel] = {"exports": sorted(_js_exports(text))[:40]}
        else:
            try:
                tree = ast.parse(text)
            except SyntaxError:
                interfaces[rel] = {"syntax": "invalid"}
                continue
            symbols = {}
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = node.args
                    symbols[node.name] = {
                        "parameters": [a.arg for a in [*args.posonlyargs, *args.args]],
                        "keyword_only": [a.arg for a in args.kwonlyargs],
                        "required_positional": len(args.posonlyargs)
                        + len(args.args)
                        - len(args.defaults),
                    }
                elif isinstance(node, ast.ClassDef):
                    symbols[node.name] = {
                        "methods": [
                            n.name
                            for n in node.body
                            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                        ]
                    }
            interfaces[rel] = symbols
        if len(interfaces) >= max_modules:
            break
    return interfaces


def _resolve_js_import(root, src_file, spec: str):
    """Resolve a relative JS/TS import specifier within workspace root."""
    base = (src_file.parent / spec).resolve()
    candidates = [base] if base.suffix else [base.with_suffix(ext) for ext in _JS_EXTS]
    if not base.suffix:
        candidates.extend(base / f"index{ext}" for ext in _JS_EXTS)
    for cand in candidates:
        safe = safe_path(root, str(cand))
        if safe.is_file():
            return safe
    return None


def _classic_script_findings(page, scripts, attributes):
    """Check blocking classic scripts in document order without loading external code."""
    issues = []
    seen = set()
    sources = [(asset, text, _strip_js_literals_and_comments(text)) for asset, text in scripts]
    declarations = [set(re.findall(r"\b(?:class|function|const|let|var)\s+([\w$]+)", code))
                    for _, _, code in sources]
    for i, (asset, text, code) in enumerate(sources):
        later = set().union(*declarations[i+1:])
        available = seen | declarations[i]
        for match in re.finditer(r"\bnew\s+([A-Z][\w$]*)\s*\(", code):
            name = match[1]
            if name in available:
                continue
            # Only a direct, unconditional script-level initializer proves an order failure.
            prefix = code[:match.start()]
            direct = re.fullmatch(r"\s*(?:(?:var|let|const)\s+[\w$]+\s*=\s*)?",
                                  prefix.split(";")[-1])
            if name in later and direct:
                issues.append(f"{page}: {asset} constructs {name!r} before its provider script loads")
            elif name not in later and f"window.{name}" not in code:
                # Browser-provided constructors cannot be ruled out from source alone.
                issues.append(f"{asset}: verify the provider for constructor {name!r}")
        seen.update(declarations[i])
        for match in re.finditer(
            r"""\b(?:const|let)\s+(\w+)\s*=\s*event\.target\.getAttribute\(['"](data-[\w-]+)['"]\);\s*if\s*\(\s*\1\s*\)""", text
        ):
            if match[2] not in attributes and code[match.start():].startswith(("const", "let")):
                issues.append(f"{asset}: event binding requires {match[2]!r}, absent in {page}; "
                              "verify dynamically supplied attributes")
    return issues


def mandatory_web_issue(issue: str) -> bool:
    return any(marker in issue for marker in (
        'requires type="module"', "unresolved relative JS import", "is not exported by",
        "before its provider script loads", "has an empty placeholder body",
        "cannot access ES module-scoped function", "JavaScript candidate rejected:",
        "dereferences missing HTML id",
    ))


def integration_issues(
    root,
    *,
    entry_point: str | None = None,
    technology_stack: list[str] | None = None,
) -> list[str]:
    """Detect disconnected modules, incompatible JS/Py interfaces, and placeholder code."""
    issues = list(dependency_issues(root))
    files = [p for p in entries(root) if p.is_file()]
    has_package_json = any(p.name == "package.json" for p in files)
    stack_lower = {s.strip().lower() for s in (technology_stack or ())}
    for fpath in files:
        ext = fpath.suffix.lower()
        if ext in {".vue", ".jsx", ".tsx", ".svelte"}:
            rel = fpath.relative_to(root).as_posix()
            if not has_package_json:
                issues.append(
                    f"{rel}: unsupported framework component without bundler/package.json"
                )
            elif stack_lower and not (stack_lower & {"vue", "react", "next", "nextjs", "svelte"}):
                issues.append(f"{rel}: framework component violates validated technology stack")
    js_files = [
        p
        for p in files
        if p.suffix.lower() in _JS_EXTS
        and not (p.name.startswith("test_") or p.name.endswith((".test.js", ".spec.js")))
    ]
    py_files = [
        p
        for p in files
        if p.suffix == ".py"
        and not (
            p.name.startswith("test_") or p.name.endswith("_test.py") or p.name == "conftest.py"
        )
    ]
    html_files = [p for p in files if p.suffix.lower() in {".html", ".htm"}]
    css_files = [p for p in files if p.suffix.lower() == ".css"]

    referenced_files: set = set()
    html_scripts: set = set()
    html_styles: set = set()
    all_html_ids: set[str] = set()
    all_html_classes: set[str] = set()
    for hfile in html_files:
        hrel = hfile.relative_to(root).as_posix()
        parser = AssetParser()
        parser.feed(hfile.read_text(encoding="utf-8-sig", errors="replace"))
        all_html_ids.update(parser.element_ids)
        all_html_classes.update(parser.element_classes)
        for asset in parser.paths:
            target = safe_path(
                root, str((root if asset.startswith("/") else hfile.parent) / asset.lstrip("/"))
            )
            if target.is_file():
                referenced_files.add(target)
                if target.suffix.lower() in _JS_EXTS:
                    html_scripts.add(target)
                elif target.suffix.lower() == ".css":
                    html_styles.add(target)
        for style_asset in parser.style_tags:
            target = safe_path(
                root,
                str(
                    (root if style_asset.startswith("/") else hfile.parent)
                    / style_asset.lstrip("/")
                ),
            )
            if target.is_file():
                html_styles.add(target)
        loaded_module_scripts: list[tuple[str, str]] = []
        loaded_classic_scripts: list[str] = []
        classic_sources = []
        for asset, is_module in parser.script_tags:
            target = safe_path(
                root, str((root if asset.startswith("/") else hfile.parent) / asset.lstrip("/"))
            )
            if target.is_file() and target.suffix.lower() in _JS_EXTS:
                js_text = target.read_text(encoding="utf-8-sig", errors="replace")
                if not is_module:
                    loaded_classic_scripts.append(js_text)
                    classic_sources.append((asset, js_text))
                    cleaned = _strip_js_literals_and_comments(js_text)
                    if re.search(r"(?:^|[;}]\s*)\s*(?:export\b|import\b(?!\s*\())", cleaned, re.M):
                        issues.append(
                            f"{hrel}: <script> loading ES module '{asset}' requires type=\"module\""
                        )
                else:
                    loaded_module_scripts.append((asset, js_text))

        if not parser.unknown_script_environment:
            issues.extend(_classic_script_findings(hrel, classic_sources, parser.html_attributes))

        def _fn_def_pat(fn: str) -> str:
            return rf"\b(?:function\s+{re.escape(fn)}|(?:const|let|var)\s+{re.escape(fn)}\s*=)"

        for attr_name, fn_name in parser.inline_handlers:
            in_classic = any(re.search(_fn_def_pat(fn_name), txt) for txt in loaded_classic_scripts)
            on_window = any(
                re.search(rf"\b(?:window|globalThis)\.{re.escape(fn_name)}\s*=", txt)
                for _, txt in loaded_module_scripts
            )
            in_module = any(
                re.search(_fn_def_pat(fn_name), txt) for _, txt in loaded_module_scripts
            )
            if loaded_module_scripts and not in_classic and not on_window:
                if in_module:
                    issues.append(
                        f"{hrel}: inline {attr_name} handler '{fn_name}()' cannot access "
                        "ES module-scoped function (use addEventListener or attach to window)"
                    )
                else:
                    issues.append(
                        f"{hrel}: inline {attr_name} handler references undefined '{fn_name}()'"
                    )
            elif loaded_classic_scripts and not in_classic and not on_window:
                issues.append(
                    f"{hrel}: inline {attr_name} handler references undefined '{fn_name}()'"
                )

    if html_files and js_files and not html_scripts:
        issues.append(
            f"{html_files[0].relative_to(root).as_posix()}: "
            "HTML entry point does not load any workspace JavaScript module"
        )

    if html_files and css_files and not html_styles and all_html_classes:
        hrel_entry = html_files[0].relative_to(root).as_posix()
        for cfile in css_files:
            css_text = cfile.read_text(encoding="utf-8-sig", errors="replace")
            css_classes = set(re.findall(r"\.([A-Za-z_-][\w-]*)", css_text))
            if css_classes & all_html_classes:
                issues.append(
                    f"{hrel_entry}: workspace stylesheet "
                    f"'{cfile.relative_to(root).as_posix()}' is not linked by HTML entry point"
                )

    # Check static literal getElementById / querySelector('#id') references against HTML and
    # statically created JS element IDs without disabling checks globally on .innerHTML.
    if html_files and js_files:
        all_js_text = "\n".join(
            j.read_text(encoding="utf-8-sig", errors="replace") for j in js_files
        )
        js_created_ids: set[str] = set()
        js_created_ids.update(
            re.findall(
                r"""\b(?:setAttribute\s*\(\s*['"]id['"]\s*,|\.id\s*=)\s*['"]([A-Za-z_][\w:-]*)['"]""",
                all_js_text,
            )
        )
        js_created_ids.update(re.findall(r"""\bid\s*=\s*['"]([A-Za-z_][\w:-]*)['"]""", all_js_text))
        known_ids = all_html_ids | js_created_ids
        for jfile in js_files:
            jrel = jfile.relative_to(root).as_posix()
            jtxt = jfile.read_text(encoding="utf-8-sig", errors="replace")
            checked_refs: set[tuple[str, str]] = set()
            for pat, kind in (
                (
                    r"""document\.getElementById\s*\(\s*['"]([A-Za-z_][\w:-]*)['"]\s*\)""",
                    "getElementById",
                ),
                (
                    r"""document\.querySelector\s*\(\s*['"]#([A-Za-z_][\w:-]*)['"]\s*\)""",
                    "querySelector",
                ),
            ):
                for m in re.finditer(pat, jtxt):
                    dom_id = m.group(1)
                    if dom_id not in known_ids and (kind, dom_id) not in checked_refs:
                        checked_refs.add((kind, dom_id))
                        arg = dom_id if kind == "getElementById" else f"#{dom_id}"
                        issues.append(f"{jrel}: {kind}('{arg}') references missing HTML id")
                        if re.match(r"\s*\.", jtxt[m.end():]) and not re.match(r"\s*\?\.", jtxt[m.end():]):
                            issues.append(f"{jrel}: {kind}('{arg}') dereferences missing HTML id")

    # Check JS/TS imports, exported interfaces, empty/placeholder functions, and TODO comments
    for jfile in js_files:
        rel = jfile.relative_to(root).as_posix()
        text = jfile.read_text(encoding="utf-8-sig", errors="replace")
        from yok_ai.tools.filesystem import _javascript_error

        syntax_error = _javascript_error(jfile, text)
        if syntax_error:
            issues.append(f"{rel}: {syntax_error}")
        for js_issue in (
            js_const_reassignments(text)
            + js_unsafe_innerhtml_interpolations(text)
            + js_unbound_event_handlers(text)
        ):
            issues.append(f"{rel}: {js_issue}")
        if _PLACEHOLDER_COMMENT_RE.search(text):
            issues.append(f"{rel}: contains placeholder/TODO implementation comment")
        for name, implemented in js_function_bodies(text).items():
            if not implemented:
                issues.append(f"{rel}: function '{name}' has an empty placeholder body")
        code = _strip_js_literals_and_comments(text)
        for m in re.finditer(
            r"""\b(?:import\s*(?:(?:(?:[\w$]+\s*,?\s*)?(?:\{(?P<named>[^}]+)\}|\*\s+as\s+[\w$]+)?)\s*from\s*|\(\s*)?|export\s+(?:\*|\{[^}]*\})\s+from\s*)['"](?P<spec>\.[^'"]+)['"]""",
            text,
        ):
            if not code[m.start():].startswith(("import", "export")):
                continue
            spec = m.group("spec")
            target = _resolve_js_import(root, jfile, spec)
            if target is None:
                issues.append(f"{rel}: unresolved relative JS import {spec!r}")
                continue
            referenced_files.add(target)
            named = m.group("named")
            if named:
                target_exports = _js_exports(
                    target.read_text(encoding="utf-8-sig", errors="replace")
                )
                for item in named.split(","):
                    sym = item.strip().split(" as ")[0].strip()
                    if sym and sym not in target_exports:
                        issues.append(
                            f"{rel}: imported symbol '{sym}' is not exported by "
                            f"{target.relative_to(root).as_posix()}"
                        )

    # Check Python non-test placeholder bodies / TODOs and track internal module references
    standalone = set()
    for pfile in py_files:
        rel = pfile.relative_to(root).as_posix()
        text = pfile.read_text(encoding="utf-8-sig", errors="replace")
        if _PLACEHOLDER_COMMENT_RE.search(text):
            issues.append(f"{rel}: contains placeholder/TODO implementation comment")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        if any(
            isinstance(n, ast.If)
            and isinstance(n.test, ast.Compare)
            and ast.unparse(n.test) in {"__name__ == '__main__'", "'__main__' == __name__"}
            for n in tree.body
        ):
            standalone.add(pfile)
        issues.extend(f"{rel}: {issue}" for issue in python_source_inconsistencies(text, tree))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stmts = [
                    s
                    for s in node.body
                    if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
                ]
                abstract = any(
                    ast.unparse(d)
                    in {"abstractmethod", "abc.abstractmethod", "overload", "typing.overload"}
                    for d in node.decorator_list
                )
                if abstract:
                    continue
                if not stmts or all(
                    isinstance(s, ast.Pass)
                    or (
                        isinstance(s, ast.Raise)
                        and isinstance(s.exc, ast.Call)
                        and isinstance(s.exc.func, ast.Name)
                        and s.exc.func.id == "NotImplementedError"
                    )
                    for s in stmts
                ):
                    issues.append(f"{rel}: function '{node.name}' has a placeholder body")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = (
                    [a.name for a in node.names]
                    if isinstance(node, ast.Import)
                    else ([node.module] if node.module else [])
                )
                for mod in mods:
                    stems = [
                        base.joinpath(*mod.split("."))
                        for base in (root, root / "src", pfile.parent)
                    ]
                    for cand in [
                        p for stem in stems for p in (stem.with_suffix(".py"), stem / "__init__.py")
                    ]:
                        safe = safe_path(root, str(cand))
                        if safe in py_files:
                            referenced_files.add(safe)

    # Check for disconnected code modules when multiple modules exist
    code_files = js_files + py_files
    if len(code_files) > 1:
        entry_candidates = {
            entry_point,
            "main.py",
            "app.py",
            "app.js",
            "main.js",
            "index.js",
            "js/app.js",
            "js/main.js",
            "src/main.py",
            "src/app.js",
        }
        has_explicit_entry = bool(html_files) or any(
            cfile.relative_to(root).as_posix() in entry_candidates or cfile.name in entry_candidates
            for cfile in code_files
        )
        if has_explicit_entry or not referenced_files:
            for cfile in code_files:
                rel = cfile.relative_to(root).as_posix()
                if (
                    rel in entry_candidates
                    or cfile.name in entry_candidates
                    or cfile in standalone
                    or cfile.name in {"__init__.py", "__main__.py"}
                ):
                    continue
                if cfile not in referenced_files:
                    issues.append(
                        f"{rel}: module is disconnected (not imported or loaded by entry point)"
                    )

    for cfile in files:
        if cfile.suffix.lower() == ".css":
            issues.extend(_css_syntax_issues(root, cfile))

    return sorted(set(issues))


def _css_syntax_issues(root, css_file) -> list[str]:
    """Conservatively detect unmatched CSS braces and stray top-level declarations."""
    rel = css_file.relative_to(root).as_posix()
    text = css_file.read_text(encoding="utf-8-sig", errors="replace")
    cleaned = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    cleaned = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', cleaned)
    depth = 0
    buf: list[str] = []
    found: list[str] = []
    for ch in cleaned:
        if ch == "{":
            depth += 1
            buf.clear()
        elif ch == "}":
            depth -= 1
            buf.clear()
            if depth < 0:
                found.append(f"{rel}: CSS syntax error (unmatched closing brace '}}')")
                return found
        elif ch == ";" and depth == 0:
            stmt = "".join(buf).strip()
            buf.clear()
            if stmt and not stmt.startswith("@"):
                found.append(
                    f"{rel}: CSS syntax error (declaration outside rule block: {stmt[:40]})"
                )
                return found
        else:
            buf.append(ch)
    if depth != 0:
        found.append(f"{rel}: CSS syntax error (unclosed '{{' block)")
    return found
