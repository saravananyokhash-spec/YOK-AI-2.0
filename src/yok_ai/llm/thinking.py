"""Keep optional model reasoning separate from actionable response content."""

import re

from yok_ai.llm.exceptions import MalformedResponseError


def actionable_content(content: str) -> str:
    """Remove leading Qwen thinking blocks; fail closed on malformed/interleaved tags."""
    value = content.lstrip()
    while value.startswith("<think>"):
        end = value.find("</think>")
        if end < 0:
            raise MalformedResponseError("Unterminated thinking block")
        value = value[end + len("</think>") :].lstrip()
    if re.search(r"</?think(?:ing)?\b", value, re.IGNORECASE):
        raise MalformedResponseError("Unexpected reasoning marker in actionable content")
    return value
