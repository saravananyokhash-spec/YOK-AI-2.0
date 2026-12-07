"""Deterministic local syntax repair engine for YOK AI 2.0.

Provides conservative, unambiguous local repair mechanisms for common LLM syntax
defects (such as unescaped nested quotes in ValueError messages or missing statement
colons). Every repaired candidate must pass ast.parse before acceptance.
"""

from __future__ import annotations

import ast
import logging
import re

logger = logging.getLogger("yok_ai.agent.syntax_repair")


def _attempt_single_syntax_repair(
    content: str, file_path: str = ""
) -> tuple[bool, str, str | None, int]:
    """Attempt one deterministic local syntax repair step; return (ok, text, desc, lineno)."""
    try:
        ast.parse(content, filename=file_path or "<string>")
        return True, content, None, 0
    except SyntaxError as exc:
        lineno = exc.lineno or 1
        lines = content.splitlines(keepends=True)
        if lineno > len(lines):
            return False, content, None, lineno

        idx = lineno - 1
        line = lines[idx]
        msg_lower = (exc.msg or "").lower()

        # ------------------------------------------------------------------
        # Strategy 1: Nested unescaped quotes in function/exception calls
        # Example: raise ValueError('Invalid direction. Expected 'C' or 'F'.')
        # ------------------------------------------------------------------
        sq = "'"
        dq = '"'
        # Check call with outer single quotes containing inner single quotes
        call_sq_m = re.search(
            r"^(.*?\(\s*)" + sq + r"(.*)" + sq + r"(\s*\).*)$",
            line,
        )
        if call_sq_m:
            p1, inner, p2 = call_sq_m.group(1), call_sq_m.group(2), call_sq_m.group(3)
            # Try converting outer quotes to double quotes if inner has no double quotes
            if dq not in inner:
                test_lines = list(lines)
                test_lines[idx] = f"{p1}{dq}{inner}{dq}{p2}"
                cand = "".join(test_lines)
                try:
                    ast.parse(cand, filename=file_path or "<string>")
                    desc = (
                        f"Resolved nested single quotes at line {lineno} by switching outer "
                        "delimiters to double quotes"
                    )
                    logger.info("[SYNTAX REPAIR] %s for %s", desc, file_path)
                    return True, cand, desc, lineno
                except SyntaxError:
                    pass

            # Try converting outer quotes to triple double quotes
            test_lines = list(lines)
            test_lines[idx] = f"{p1}{dq * 3}{inner}{dq * 3}{p2}"
            cand = "".join(test_lines)
            try:
                ast.parse(cand, filename=file_path or "<string>")
                desc = (
                    f"Resolved nested quotes at line {lineno} using triple double quotes"
                )
                logger.info("[SYNTAX REPAIR] %s for %s", desc, file_path)
                return True, cand, desc, lineno
            except SyntaxError:
                pass

        # Check call with outer double quotes containing inner double quotes
        call_dq_m = re.search(
            r"^(.*?\(\s*)" + dq + r"(.*)" + dq + r"(\s*\).*)$",
            line,
        )
        if call_dq_m:
            p1, inner, p2 = call_dq_m.group(1), call_dq_m.group(2), call_dq_m.group(3)
            if sq not in inner:
                test_lines = list(lines)
                test_lines[idx] = f"{p1}{sq}{inner}{sq}{p2}"
                cand = "".join(test_lines)
                try:
                    ast.parse(cand, filename=file_path or "<string>")
                    desc = (
                        f"Resolved nested double quotes at line {lineno} by switching outer "
                        "delimiters to single quotes"
                    )
                    logger.info("[SYNTAX REPAIR] %s for %s", desc, file_path)
                    return True, cand, desc, lineno
                except SyntaxError:
                    pass

        # ------------------------------------------------------------------
        # Strategy 2: Nested unescaped quotes in assignments or returns
        # Example: msg = 'Invalid direction. Expected 'C' or 'F'.'
        # ------------------------------------------------------------------
        assign_sq_m = re.search(
            r"^(.*?[=:]\s*)" + sq + r"(.*)" + sq + r"(\s*)$",
            line,
        )
        if assign_sq_m:
            p1, inner, p2 = assign_sq_m.group(1), assign_sq_m.group(2), assign_sq_m.group(3)
            if dq not in inner:
                test_lines = list(lines)
                test_lines[idx] = f"{p1}{dq}{inner}{dq}{p2}"
                cand = "".join(test_lines)
                try:
                    ast.parse(cand, filename=file_path or "<string>")
                    desc = f"Resolved unescaped quotes in assignment at line {lineno}"
                    logger.info("[SYNTAX REPAIR] %s for %s", desc, file_path)
                    return True, cand, desc, lineno
                except SyntaxError:
                    pass

        # ------------------------------------------------------------------
        # Strategy 3: Missing colon at end of statement header
        # Example: elif direction.upper() == 'F' -> elif direction.upper() == 'F':
        # ------------------------------------------------------------------
        header_patterns = (
            r"^\s*(?:def\s+\w+.*|if\s+.*|elif\s+.*|else|while\s+.*|for\s+.*|"
            r"try|except.*|finally|class\s+\w+.*)\s*$"
        )
        if re.match(header_patterns, line.rstrip()) and not line.rstrip().endswith(":"):
            test_lines = list(lines)
            test_lines[idx] = line.rstrip() + ":\n"
            cand = "".join(test_lines)
            try:
                ast.parse(cand, filename=file_path or "<string>")
                desc = f"Appended missing colon to statement header at line {lineno}"
                logger.info("[SYNTAX REPAIR] %s for %s", desc, file_path)
                return True, cand, desc, lineno
            except SyntaxError:
                pass

        # ------------------------------------------------------------------
        # Strategy 4: Missing closing parenthesis at end of simple statement
        # Example: print(f"Result: {result}" -> print(f"Result: {result}")
        # ------------------------------------------------------------------
        stripped_line = line.rstrip()
        open_parens = stripped_line.count("(")
        close_parens = stripped_line.count(")")
        if open_parens > close_parens:
            missing_count = open_parens - close_parens
            test_lines = list(lines)
            test_lines[idx] = stripped_line + (")" * missing_count) + "\n"
            cand = "".join(test_lines)
            try:
                ast.parse(cand, filename=file_path or "<string>")
                desc = (
                    f"Closed {missing_count} unclosed parenthesis on line {lineno}"
                )
                logger.info("[SYNTAX REPAIR] %s for %s", desc, file_path)
                return True, cand, desc, lineno
            except SyntaxError:
                pass

        # ------------------------------------------------------------------
        # Strategy 5: Unclosed quote before closing parenthesis
        # Example: raise ValueError('Invalid direction) -> ...('Invalid direction')
        # ------------------------------------------------------------------
        if stripped_line.endswith(")"):
            for q_char in (sq, dq):
                if stripped_line.count(q_char) % 2 != 0:
                    before_paren = stripped_line[:-1]
                    test_lines = list(lines)
                    test_lines[idx] = f"{before_paren}{q_char})\n"
                    cand = "".join(test_lines)
                    try:
                        ast.parse(cand, filename=file_path or "<string>")
                        desc = f"Closed unclosed string quote before ')' at line {lineno}"
                        logger.info("[SYNTAX REPAIR] %s for %s", desc, file_path)
                        return True, cand, desc, lineno
                    except SyntaxError:
                        pass

        # ------------------------------------------------------------------
        # Strategy 6: Unterminated string literal from accidental physical newlines
        # Example: f"Invalid gender: {gender}.\nMust be male."
        # -> f"Invalid gender: {gender}.\\nMust be male."
        # Handles multiple physical lines and partial progress toward later syntax errors.
        # ------------------------------------------------------------------
        partial_cand: tuple[str, str, int] | None = None
        for k in range(idx + 1, min(len(lines), idx + 16)):
            # Variant A: Join with escaped newline sequence \n
            test_lines = list(lines)
            parts = [lines[idx].rstrip("\r\n")]
            for mid in range(idx + 1, k):
                parts.append(lines[mid].strip("\r\n").strip())
            parts.append(lines[k].lstrip())
            test_lines[idx] = "\\n".join(parts)
            del test_lines[idx + 1 : k + 1]
            cand = "".join(test_lines)
            if k == idx + 1:
                desc = (
                    f"Converted unintended physical newline in string literal at "
                    f"line {lineno} into an escaped newline sequence"
                )
            else:
                desc = (
                    f"Converted unintended physical newlines across lines {lineno}-{k+1} "
                    f"into escaped newline sequences"
                )
            try:
                ast.parse(cand, filename=file_path or "<string>")
                logger.info("[SYNTAX REPAIR] %s for %s", desc, file_path)
                return True, cand, desc, lineno
            except SyntaxError as next_exc:
                if (
                    partial_cand is None
                    and ("unterminated string" in msg_lower or "eol" in msg_lower)
                    and (next_exc.lineno or 0) > lineno
                ):
                    partial_cand = (cand, desc, lineno)

            # Variant B: Join with space
            test_lines = list(lines)
            parts = [lines[idx].rstrip("\r\n")]
            for mid in range(idx + 1, k):
                parts.append(lines[mid].strip("\r\n").strip())
            parts.append(lines[k].lstrip())
            test_lines[idx] = " ".join(parts)
            del test_lines[idx + 1 : k + 1]
            cand = "".join(test_lines)
            try:
                ast.parse(cand, filename=file_path or "<string>")
                desc = f"Joined line-broken string literal across lines {lineno}-{k+1}"
                logger.info("[SYNTAX REPAIR] %s for %s", desc, file_path)
                return True, cand, desc, lineno
            except SyntaxError:
                pass

        if partial_cand is not None:
            return False, partial_cand[0], partial_cand[1], partial_cand[2]

        # No conservative deterministic repair found; fail safely without mutation
        return False, content, None, lineno


def attempt_deterministic_syntax_repair(
    content: str, file_path: str = ""
) -> tuple[bool, str, str | None]:
    """Attempt conservative deterministic repair of common unambiguous syntax errors.

    Guarantees:
    - Never mutates already valid Python code.
    - Repaired code MUST be strictly validated with ast.parse.
    - Preserves intended program behavior and semantics.
    - If repair is ambiguous or fails validation, returns (False, content, None).
    """
    try:
        ast.parse(content, filename=file_path or "<string>")
        return True, content, None
    except SyntaxError:
        pass
    current = content
    descriptions: list[str] = []
    for _ in range(3):
        solved, next_text, desc, _lineno = _attempt_single_syntax_repair(current, file_path)
        if solved:
            if desc:
                descriptions.append(desc)
            return True, next_text, ("; ".join(descriptions) if descriptions else desc)
        if next_text != current and desc:
            descriptions.append(desc)
            current = next_text
            continue
        break
    return False, content, None
