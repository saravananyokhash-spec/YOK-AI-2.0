"""Context-local binding for cooperative workflow operation boundaries.

No budgets or policy live here. Legacy calls outside a workflow see no binding.
"""

from contextvars import ContextVar
from typing import Any

active_execution: ContextVar[Any] = ContextVar("yok_active_execution", default=None)
