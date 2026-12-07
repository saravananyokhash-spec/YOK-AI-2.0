"""Conservative dependency inspection; never imports workspace code."""

import ast
import re
import sys
import tomllib
from html.parser import HTMLParser
from urllib.parse import urlsplit

from yok_ai.agent.static_analysis import (
    _strip_js_literals_and_comments,
    inspect_workspace_json_schemas,
    js_const_reassignments,
    js_delimiter_split_key_collisions,
    js_event_listener_issues,
    js_function_bodies,
    js_swap_recalculation_warnings,
    js_top_level_dom_lookup_ids,
    js_unbound_event_handlers,
    js_unsafe_innerhtml_interpolations,
    json_persistence_issues,
    python_source_inconsistencies,
)
from yok_ai.tools.mvp import entries, safe_path

_CONTAINER_TAGS = frozenset(
    {"div", "main", "section", "header", "footer", "aside", "article", "nav", "span"}
)


class AssetParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []
        self.body_tags: list[str] = []
        self.body_text = False
        self.has_interactive_or_content = False
        self.in_body = False
        self.in_script = False
        self.unknown_script_environment = False
        self.html_attributes: set[str] = set()
        self.script_tags: list[tuple[str, bool]] = []
        self.script_tags_meta: list[tuple[str, bool, bool, bool, int]] = []
        self.style_tags: list[str] = []
        self.element_ids: set[str] = set()
        self.id_positions: dict[str, int] = {}
        self.buttons: list[tuple[str | None, str, str | None, bool]] = []
        self._form_stack: list[str | None] = []
        self._node_seq: int = 0
        self.container_ids: set[str] = set()
        self.element_classes: set[str] = set()
        self.inline_handlers: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        self._node_seq += 1
        tag_low = tag.lower()
        if tag_low == "body":
            self.in_body = True
        elif tag_low in {"script", "style"}:
            self.in_script = True
        elif self.in_body:
            self.body_tags.append(tag)
            if tag_low not in _CONTAINER_TAGS:
                self.has_interactive_or_content = True
        attr_map = dict(attrs)
        self.html_attributes.update(attr_map)
        if tag_low == "form":
            fid = str(attr_map.get("id", "")).strip() or None
            self._form_stack.append(fid)
        if tag_low == "button":
            btn_id = str(attr_map.get("id", "")).strip() or None
            default_btn = "submit" if self._form_stack else "button"
            btn_type = str(attr_map.get("type", default_btn)).strip().lower()
            has_inline = any(
                k.lower().startswith("on") and bool(v and v.strip()) for k, v in attrs
            )
            parent_form = self._form_stack[-1] if self._form_stack else None
            self.buttons.append((btn_id, btn_type, parent_form, has_inline))
        if tag_low == "script" and (
            not attr_map.get("src")
            or urlsplit(attr_map["src"]).netloc
            or "async" in attr_map
            or "defer" in attr_map
        ):
            self.unknown_script_environment = True
        if attr_map.get("id"):
            cid = str(attr_map["id"]).strip()
            self.element_ids.add(cid)
            self.id_positions.setdefault(cid, self._node_seq)
            if tag_low in _CONTAINER_TAGS:
                self.container_ids.add(cid)
        if attr_map.get("class"):
            self.element_classes.update(str(attr_map["class"]).split())
        for attr_name, attr_val in attrs:
            if attr_name.lower().startswith("on") and attr_val:
                m = re.match(
                    r"^\s*(?:(?:window|globalThis)\.)?([A-Za-z_$][\w$]*)\s*\(", str(attr_val)
                )
                if m:
                    self.inline_handlers.append((attr_name.lower(), m.group(1)))
        key = {"script": "src", "img": "src", "link": "href"}.get(tag_low)
        value = attr_map.get(key, "")
        parsed = urlsplit(value)
        if value and not parsed.scheme and not parsed.netloc and parsed.path:
            self.paths.append(parsed.path)
            if tag_low == "script":
                is_module = str(attr_map.get("type", "")).strip().lower() == "module"
                has_defer = "defer" in attr_map
                has_async = "async" in attr_map
                self.script_tags.append((parsed.path, is_module))
                self.script_tags_meta.append(
                    (parsed.path, is_module, has_defer, has_async, self._node_seq)
                )
            elif tag_low == "link" and (
                "stylesheet" in str(attr_map.get("rel", "")).lower()
                or parsed.path.lower().endswith(".css")
            ):
                self.style_tags.append(parsed.path)

    def handle_endtag(self, tag):
        tag_low = tag.lower()
        if tag_low == "body":
            self.in_body = False
        elif tag_low in {"script", "style"}:
            self.in_script = False
        elif tag_low == "form" and self._form_stack:
            self._form_stack.pop()

    def handle_data(self, text):
        if self.in_body and not self.in_script and text.strip():
            self.body_text = True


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
                    if base == root or not base.is_relative_to(root):
                        issues.append(
                            f"{path.relative_to(root)}: relative import beyond package root"
                        )
                        continue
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
                if target == path and node in tree.body and isinstance(node, ast.ImportFrom):
                    # A later top-level definition cannot be imported during module initialization.
                    for alias in node.names:
                        definitions = [
                            stmt.lineno
                            for stmt in tree.body
                            if isinstance(
                                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                            )
                            and stmt.name == alias.name
                        ]
                        if definitions and min(definitions) > node.lineno:
                            issues.append(
                                f"{path.relative_to(root)}: circular self-import of {alias.name!r} "
                                "before its definition"
                            )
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
                    if "__getattr__" in exported:
                        continue
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in exported:
                            child = safe_path(root, str(target.parent / (alias.name + ".py")))
                            package = child.with_suffix("") / "__init__.py"
                            if not child.is_file() and not package.is_file():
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
    declarations = [
        set(re.findall(r"\b(?:class|function|const|let|var)\s+([\w$]+)", code))
        for _, _, code in sources
    ]
    for i, (asset, text, code) in enumerate(sources):
        later = set().union(*declarations[i + 1 :])
        available = seen | declarations[i]
        for match in re.finditer(r"\bnew\s+([A-Z][\w$]*)\s*\(", code):
            name = match[1]
            if name in available:
                continue
            # Only a direct, unconditional script-level initializer proves an order failure.
            prefix = code[: match.start()]
            direct = re.fullmatch(
                r"\s*(?:(?:var|let|const)\s+[\w$]+\s*=\s*)?", prefix.split(";")[-1]
            )
            if name in later and direct and prefix.count("{") == prefix.count("}"):
                issues.append(
                    f"{page}: {asset} constructs {name!r} before its provider script loads"
                )
            elif name not in later and f"window.{name}" not in code:
                # Browser-provided constructors cannot be ruled out from source alone.
                issues.append(f"{asset}: verify the provider for constructor {name!r}")
        seen.update(declarations[i])
        for match in re.finditer(
            r"""\b(?:const|let)\s+(\w+)\s*=\s*event\.target\.getAttribute\(['"](data-[\w-]+)['"]\);\s*if\s*\(\s*\1\s*\)""",
            text,
        ):
            if match[2] not in attributes and code[match.start() :].startswith(("const", "let")):
                issues.append(
                    f"{asset}: event binding requires {match[2]!r}, absent in {page}; "
                    "verify dynamically supplied attributes"
                )
    return issues


def mandatory_web_issue(issue: str) -> bool:
    return any(
        marker in issue
        for marker in (
            'requires type="module"',
            "unresolved relative JS import",
            "is not exported by",
            "before its provider script loads",
            "before element is parsed in HTML",
            "has an empty placeholder body",
            "invalid DOM event name",
            "empty inline event listener",
            "invokes handler",
            "unresolved event listener handler",
            "has no wired event listener",
            "cannot access ES module-scoped function",
            "JavaScript candidate rejected:",
            "missing frontend asset",
            "invalid native Document access",
            "requires absent DOM target",
            "dereferences missing HTML id",
            "missing explicitly required DOM id",
            "empty interface shell with unavailable controls",
            "empty interface shell with unrendered root container",
            "empty shell and no renderer",
            "resolves to a literal color",
            "resolves to a length value",
            "CSS syntax error",
            "delimiter-split key collision",
        )
    )


def _var_has_unguarded_deref(masked_js: str, start_idx: int, var_name: str) -> bool:
    """Return True if a bound DOM lookup variable is dereferenced without a null guard."""
    rest = masked_js[start_idx:]
    redecl = re.search(rf"\b(?:const|let|var)\s+{re.escape(var_name)}\b", rest)
    scope = rest[: redecl.start()] if redecl else rest
    for use in re.finditer(rf"(?<![\w$.]){re.escape(var_name)}\s*\.(?!\?)\s*[A-Za-z_$]", scope):
        pos = use.start()
        line_start = scope.rfind("\n", 0, pos) + 1
        same_line_before = scope[line_start:pos]
        if re.search(
            rf"(?:if|while)\s*\([^)]*\b{re.escape(var_name)}\b|"
            rf"\b{re.escape(var_name)}\s*(?:&&|\?|\|\||!=|===?)|"
            rf"typeof\s+{re.escape(var_name)}\b",
            same_line_before,
        ):
            continue
        window = scope[max(0, pos - 220) : pos]
        if re.search(
            rf"if\s*\(\s*!?\s*{re.escape(var_name)}\b[^)]*\)\s*(?:\{{[^}}]*\breturn\b|return\b|\{{)",
            window,
            re.S,
        ):
            continue
        return True
    return False


def _has_js_ui_renderer(all_js_text: str, known_ids: set[str], page: AssetParser) -> bool:
    """Return True when JS genuinely populates or mounts UI controls into the document."""
    no_comments = re.sub(r"//[^\n]*|/\*.*?\*/", "", all_js_text, flags=re.S)
    # Strip pure clearing clears like el.innerHTML = '' / "" / ``
    non_clear = re.sub(r"""\.innerHTML\s*=\s*(?:''|""|``)\s*;?""", "", no_comments)
    if re.search(
        r"\b(?:createRoot|hydrateRoot|customElements|attachShadow|DOMParser|importNode)\b",
        non_clear,
    ):
        return True
    if re.search(r"\.(?:innerHTML|outerHTML|insertAdjacentHTML)\b", non_clear):
        return True
    # Check createElement calls for real UI tags not immediately removed (e.g. copy helper).
    for ce in re.finditer(
        r"""\bconst\s+([\w$]+)\s*=\s*(?:[\w$.]+\.)?createElement\s*\(\s*['"]([A-Za-z][\w-]*)['"]\s*\)""",
        no_comments,
    ):
        var_name, tag = ce.group(1), ce.group(2).lower()
        if tag in {"option", "script", "link", "meta"}:
            continue
        if re.search(rf"\bremoveChild\s*\(\s*{re.escape(var_name)}\s*\)", no_comments):
            continue
        if re.search(
            rf"\b(?:append|appendChild|prepend|replaceChildren)\s*\(\s*{re.escape(var_name)}\b",
            no_comments,
        ):
            return True
    # Check framework or component module imports when HTML defines an explicit mount container
    return bool(
        page.container_ids
        and re.search(r"""\bimport\s+[^;]*\bfrom\s+['"][^./][^'"]*['"]""", no_comments)
    )


def integration_issues(
    root,
    *,
    entry_point: str | None = None,
    technology_stack: list[str] | None = None,
    objective: str = "",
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

        for asset, is_module, has_defer, has_async, script_pos in parser.script_tags_meta:
            target = safe_path(
                root, str((root if asset.startswith("/") else hfile.parent) / asset.lstrip("/"))
            )
            if target.is_file() and target.suffix.lower() in _JS_EXTS:
                js_text = target.read_text(encoding="utf-8-sig", errors="replace")
                if not is_module and not has_defer and not has_async:
                    for dom_id in js_top_level_dom_lookup_ids(js_text):
                        elem_pos = parser.id_positions.get(dom_id)
                        if elem_pos is not None and script_pos < elem_pos:
                            issues.append(
                                f"{hrel}: blocking <script src='{asset}'> runs top-level DOM "
                                f"lookup for #{dom_id} before element is parsed in HTML "
                                '(place <script> after body elements, add defer/type="module", '
                                "or wrap in DOMContentLoaded)"
                            )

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
        page = AssetParser()
        if len(html_files) == 1:
            page.feed(html_files[0].read_text(encoding="utf-8-sig", errors="replace"))
        # External renderers, generated IDs and injected markup keep the DOM contract open.
        # Empty clears (.innerHTML = '') and static local ES imports do not generate HTML IDs.
        render_source = re.sub(r"""\.innerHTML\s*=\s*(?:''|""|``)\s*;?""", "", all_js_text)
        dynamic = re.search(
            r"\b(?:innerHTML|outerHTML|insertAdjacentHTML|createRoot|hydrateRoot|customElements|"
            r"DOMParser|createDocumentFragment|documentFragment|importNode|attachShadow)\b|"
            r"\.id\s*=\s*(?!\s*['\"])\S|\.setAttribute\s*\(\s*['\"]id['\"]",
            render_source,
        )
        closed_page = len(html_files) == 1 and not page.unknown_script_environment and not dynamic
        empty_container_shell = (
            len(html_files) == 1
            and not page.unknown_script_environment
            and bool(page.body_tags)
            and not page.body_text
            and not page.has_interactive_or_content
        )
        hrel_entry = html_files[0].relative_to(root).as_posix()
        js_code_stripped = _strip_js_literals_and_comments(all_js_text).strip(" ;\r\n\t")
        if (
            closed_page
            and empty_container_shell
            and re.search(r"\b(?:interactive|button|input field|form control)\b", objective, re.I)
            and not js_code_stripped
        ):
            issues.append(
                f"{hrel_entry}: required interactive interface has an empty shell and no renderer"
            )
        elif (
            empty_container_shell
            and bool(js_code_stripped)
            and not _has_js_ui_renderer(all_js_text, known_ids, page)
            and (
                bool(re.search(r"\bcreateElement\b|\.value\b|\.innerHTML\s*=", all_js_text))
                or bool(
                    re.search(
                        r"\b(?:interactive|converter|calculator|board|tracker|manager|form|"
                        r"button|input|select|control|editor|dashboard|widget|interface)\b",
                        objective,
                        re.I,
                    )
                )
            )
        ):
            issues.append(
                f"{hrel_entry}: empty interface shell with unrendered root container "
                "(no HTML or JS UI controls)"
            )
        if closed_page:
            for match in re.finditer(
                r"""\b(?:must (?:include|provide|have)|requires?)\s+(?:an?\s+)?"""
                r"""(?:button|input|select|form|element)\s+with\s+(?:the\s+)?id\s+"""
                r"""[\x60'"]([\w:-]+)[\x60'"]""",
                objective,
                re.I,
            ):
                if match[1] not in known_ids:
                    issues.append(
                        f"{hrel_entry}: missing explicitly required DOM id #{match[1]}"
                    )
        missing_controls = set()
        for jfile in js_files:
            jrel = jfile.relative_to(root).as_posix()
            jtxt = jfile.read_text(encoding="utf-8-sig", errors="replace")
            masked_js = _strip_js_literals_and_comments(jtxt)
            native_document = not re.search(
                r"\b(?:let|var|const|class|function|import)\s+document\b|"
                r"\([^()]*\bdocument\b[^()]*\)\s*(?:=>|\{)|"
                r"\bdocument\s*=>|\bdocument\.document\s*=",
                masked_js,
            )
            if native_document and re.search(
                r"(?<![\w$.])document\s*\.\s*document\s*\.\s*(?:document\s*\.\s*)*"
                r"(?:getElementById|querySelector|querySelectorAll|createElement|"
                r"createTextNode|getElementsBy\w+|body|head|documentElement)\b",
                masked_js,
            ):
                issues.append(f"{jrel}: invalid native Document access through document.document")
            checked_refs: set[tuple[str, str]] = set()
            for pat, kind in (
                (
                    r"""(?<![\w$.])(?:document\s*\.\s*)+getElementById\s*\(\s*['"]([A-Za-z_][\w:-]*)['"]\s*\)""",
                    "getElementById",
                ),
                (
                    r"""(?<![\w$.])(?:document\s*\.\s*)+querySelector\s*\(\s*['"]#([A-Za-z_][\w:-]*)['"]\s*\)""",
                    "querySelector",
                ),
            ):
                for m in re.finditer(pat, jtxt):
                    if not masked_js[m.start() :].lstrip().startswith("document"):
                        continue
                    dom_id = m.group(1)
                    assignment = re.search(
                        r"\b(?:const|let|var)\s+([\w$]+)\s*=\s*$", masked_js[: m.start()]
                    )
                    direct_deref = bool(
                        re.match(r"\s*\.", jtxt[m.end() :])
                        and not re.match(r"\s*\?\.", jtxt[m.end() :])
                    )
                    var_deref = bool(
                        assignment and _var_has_unguarded_deref(masked_js, m.end(), assignment[1])
                    )
                    unguarded_deref = direct_deref or var_deref
                    if (
                        native_document
                        and closed_page
                        and jfile in html_scripts
                        and dom_id not in known_ids
                        and unguarded_deref
                    ):
                        missing_controls.add(dom_id)
                        issues.append(
                            f"{jrel}: {kind} requires absent DOM target #{dom_id} "
                            f"in {hrel_entry}"
                        )
                    if dom_id not in known_ids and (kind, dom_id) not in checked_refs:
                        checked_refs.add((kind, dom_id))
                        arg = dom_id if kind == "getElementById" else f"#{dom_id}"
                        issues.append(f"{jrel}: {kind}('{arg}') references missing HTML id")
                        if unguarded_deref:
                            issues.append(f"{jrel}: {kind}('{arg}') dereferences missing HTML id")

        if (
            missing_controls
            and page.body_tags
            and not page.body_text
            and all(tag in _CONTAINER_TAGS for tag in page.body_tags)
        ):
            issues.append(
                f"{hrel_entry}: empty interface shell with "
                f"unavailable controls: {', '.join(sorted(missing_controls))}"
            )

        # Verify explicit HTML button controls have a listener, inline handler, or delegation
        if closed_page and page.buttons:
            no_comments_js = re.sub(r"//[^\n]*|/\*.*?\*/", "", all_js_text, flags=re.S)
            uses_delegation_or_broad_query = bool(
                re.search(
                    r"\.(?:closest|matches)\s*\(|"
                    r"\bdocument\s*\.\s*(?:addEventListener|querySelectorAll|"
                    r"getElementsByTagName|getElementsByClassName)\b|"
                    r"\bbutton\b[^;\n]*\.\s*addEventListener\b",
                    no_comments_js,
                )
                or re.search(
                    r"""querySelectorAll\s*\(\s*['"][^'"]*button""",
                    no_comments_js,
                    re.I,
                )
            )
            if not uses_delegation_or_broad_query:
                has_any_listener = bool(
                    re.search(r"\.addEventListener\s*\(|\.\s*on[a-z]+\s*=", no_comments_js)
                )
                for btn_id, btn_type, parent_form, has_inline in page.buttons:
                    if has_inline or not btn_id:
                        continue
                    if btn_type == "submit" and parent_form and re.search(
                        rf"""['"]#?{re.escape(parent_form)}['"][\s\S]{{0,120}}submit\b""",
                        no_comments_js,
                    ):
                        continue
                    id_referenced = bool(
                        re.search(rf"""['"]#?{re.escape(btn_id)}['"]""", no_comments_js)
                    )
                    # Check stored button variable or direct call has a listener/helper
                    bound_to_var = re.search(
                        rf"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
                        rf"(?:document\s*\.\s*)+(?:getElementById|querySelector)\s*\(\s*"
                        rf"""['"]#?{re.escape(btn_id)}['"]\s*\)""",
                        no_comments_js,
                    )
                    var_listener = True
                    if bound_to_var:
                        vname = re.escape(bound_to_var.group(1))
                        var_listener = bool(
                            re.search(
                                rf"\b{vname}\s*\.\s*(?:addEventListener\s*\(|on[a-z]+\s*=)|"
                                rf"\(\s*[^)]*\b{vname}\b[^)]*\)",
                                no_comments_js,
                            )
                        )
                    elif id_referenced:
                        var_listener = has_any_listener
                    if not id_referenced or not has_any_listener or not var_listener:
                        issues.append(
                            f"{hrel_entry}: interactive control #{btn_id} has no wired event "
                            "listener or delegation handler"
                        )

    if html_files and js_files:
        for coll_issue in js_delimiter_split_key_collisions(all_js_text):
            owner_js = next(
                (
                    j.relative_to(root).as_posix()
                    for j in js_files
                    if ".split" in j.read_text(encoding="utf-8-sig", errors="replace")
                ),
                js_files[0].relative_to(root).as_posix(),
            )
            issues.append(f"{owner_js}: {coll_issue}")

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
            + js_event_listener_issues(text)
            + js_delimiter_split_key_collisions(text)
            + js_swap_recalculation_warnings(text)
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
            if not code[m.start() :].startswith(("import", "export")):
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

    # Check for disconnected code modules within their language/entry graph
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
    if len(js_files) > 1 or (html_files and js_files):
        has_js_entry = bool(html_files) or any(
            jfile.relative_to(root).as_posix() in entry_candidates or jfile.name in entry_candidates
            for jfile in js_files
        )
        if has_js_entry or not referenced_files:
            for jfile in js_files:
                rel = jfile.relative_to(root).as_posix()
                if rel in entry_candidates or jfile.name in entry_candidates:
                    continue
                if jfile not in referenced_files:
                    issues.append(
                        f"{rel}: module is disconnected (not imported or loaded by entry point)"
                    )
    if len(py_files) > 1:
        has_py_entry = any(
            pfile.relative_to(root).as_posix() in entry_candidates or pfile.name in entry_candidates
            for pfile in py_files
        )
        if has_py_entry or not referenced_files:
            for pfile in py_files:
                rel = pfile.relative_to(root).as_posix()
                if (
                    rel in entry_candidates
                    or pfile.name in entry_candidates
                    or pfile in standalone
                    or pfile.name in {"__init__.py", "__main__.py"}
                ):
                    continue
                if pfile not in referenced_files:
                    issues.append(
                        f"{rel}: module is disconnected (not imported or loaded by entry point)"
                    )

    issues.extend(_css_font_size_issues(root, css_files, html_files, js_files))
    for cfile in files:
        if cfile.suffix.lower() == ".css":
            issues.extend(_css_syntax_issues(root, cfile))

    if py_files:
        py_texts = {
            p.relative_to(root).as_posix(): p.read_text(encoding="utf-8-sig", errors="replace")
            for p in py_files
            if p.stat().st_size <= 200_000
        }
        json_texts = {
            p.relative_to(root).as_posix(): p.read_text(encoding="utf-8-sig", errors="replace")
            for p in files
            if p.suffix.lower() == ".json" and p.stat().st_size <= 200_000
        }
        json_errors, _ = json_persistence_issues(
            py_texts, inspect_workspace_json_schemas(json_texts)
        )
        issues.extend(json_errors)

    return sorted(set(issues))


def json_persistence_warnings(root) -> list[str]:
    """Return non-blocking warnings for uncertain JSON persistence patterns."""
    files = [p for p in entries(root) if p.is_file() and p.stat().st_size <= 200_000]
    py_texts = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8-sig", errors="replace")
        for p in files
        if p.suffix == ".py"
        and not (
            p.name.startswith("test_") or p.name.endswith("_test.py") or p.name == "conftest.py"
        )
    }
    if not py_texts:
        return []
    json_texts = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8-sig", errors="replace")
        for p in files
        if p.suffix.lower() == ".json"
    }
    _, warnings = json_persistence_issues(py_texts, inspect_workspace_json_schemas(json_texts))
    return warnings


_COLOR_LITERAL_RE = re.compile(
    r"^(?:#(?:[\da-fA-F]{3,4}|[\da-fA-F]{6}|[\da-fA-F]{8})|"
    r"(?:rgb|rgba|hsl|hsla)\([^)]+\))$",
    re.I,
)
_LENGTH_LITERAL_RE = re.compile(
    r"^-?\d+(?:\.\d+)?(?:px|rem|em|vh|vw|vmin|vmax|pt|cm|mm|ch|ex)$", re.I
)
_CSS_LENGTH_PROPS = frozenset(
    {
        "font-size",
        "width",
        "min-width",
        "max-width",
        "height",
        "min-height",
        "max-height",
        "padding",
        "padding-top",
        "padding-right",
        "padding-bottom",
        "padding-left",
        "margin",
        "margin-top",
        "margin-right",
        "margin-bottom",
        "margin-left",
        "gap",
        "row-gap",
        "column-gap",
        "border-radius",
        "line-height",
    }
)
_CSS_COLOR_PROPS = frozenset({"color", "background-color", "border-color"})


def _css_font_size_issues(root, styles, pages, scripts):
    """Check resolvable CSS variable dimension/color property type mismatches."""

    def source(path):
        return path.read_text(encoding="utf-8-sig", errors="replace")

    if not styles or any(
        re.search(r"<style\b|\sstyle\s*=|<link[^>]+(?:https?:)?//", source(p), re.I) for p in pages
    ):
        return []
    if any(
        re.search(r"\b(?:setProperty|cssText|insertRule|adoptedStyleSheets)\b", source(p))
        for p in scripts
    ):
        return []
    sheets = {p: re.sub(r"/\*.*?\*/", "", source(p), flags=re.S) for p in styles}
    combined = "\n".join(sheets.values())
    if "@import" in combined:
        return []
    values = {}
    for name, value in re.findall(r"(?:^|[;{])\s*(--[\w-]+)\s*:\s*([^;}]+)", combined):
        values.setdefault(name, set()).add(value.strip())
    issues = []
    for path, sheet in sheets.items():
        rel = path.relative_to(root)
        for prop, name in re.findall(
            r"(?:^|[;{])\s*([a-z-]+)\s*:\s*var\(\s*(--[\w-]+)\s*\)\s*(?=[;}])", sheet
        ):
            prop_low = prop.lower()
            resolved = values.get(name)
            if not resolved:
                continue
            if prop_low in _CSS_LENGTH_PROPS and all(
                _COLOR_LITERAL_RE.fullmatch(v) for v in resolved
            ):
                if prop_low == "font-size":
                    issues.append(f"{rel}: font-size resolves to a literal color through {name}")
                else:
                    issues.append(
                        f"{rel}: CSS property '{prop_low}' resolves to a literal color "
                        f"through {name}"
                    )
            elif prop_low in _CSS_COLOR_PROPS and all(
                _LENGTH_LITERAL_RE.fullmatch(v) for v in resolved
            ):
                issues.append(
                    f"{rel}: CSS property '{prop_low}' resolves to a length value through {name}"
                )
    return issues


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
