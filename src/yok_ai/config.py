"""Configuration module for YOK AI 2.0.

Provides immutable runtime configuration (AppConfig) and centralized persistent
configuration (YokConfig) stored in TOML format using Pydantic v2.
"""

import json
import os
import tomllib
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AppConfig(BaseModel):
    """Immutable application configuration for YOK AI 2.0.

    Attributes:
        model: Name of the local LLM model (default: "qwen2.5-coder:3b").
        planner_model: Name of the planning LLM model (default: "qwen3:4b").
        coder_model: Name of the coding LLM model (default: "qwen2.5-coder:7b").
        ollama_base_url: Base URL for Ollama HTTP API (default: "http://127.0.0.1:11434").
        max_steps: Maximum autonomous agent steps (1-100, default: 20).
        request_timeout: HTTP request timeout in seconds (0 < timeout <= 600, default: 120.0).
        workspace: Path to the active project workspace directory.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    model: str = "qwen2.5-coder:3b"
    planner_model: str = "qwen3:4b"
    coder_model: str = "qwen2.5-coder:7b"
    ollama_base_url: str = "http://127.0.0.1:11434"
    max_steps: int = 20
    request_timeout: float = 120.0
    workspace: Path = Field(default_factory=Path.cwd)

    @field_validator("model", "planner_model", "coder_model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        """Validate that model is a non-empty string."""
        if not isinstance(value, str):
            raise ValueError("Model name must be a string")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model name cannot be empty or whitespace only")
        return cleaned

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_base_url(cls, value: str) -> str:
        """Validate that Ollama base URL is a valid HTTP/HTTPS origin."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Ollama base URL cannot be empty")

        url_str = value.strip()
        try:
            parsed = urlsplit(url_str)
        except Exception as exc:
            raise ValueError(f"Malformed Ollama URL: {exc}") from exc

        if parsed.scheme not in ("http", "https"):
            raise ValueError(
                f"Invalid URL scheme '{parsed.scheme}'. Ollama base URL must use HTTP or HTTPS."
            )

        if parsed.username or parsed.password:
            raise ValueError("Embedded credentials in Ollama base URL are not allowed.")

        if not parsed.hostname:
            raise ValueError("Ollama base URL must include a valid hostname.")

        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError(f"Invalid port in Ollama base URL: {exc}") from exc

        if port is not None and not (1 <= port <= 65535):
            raise ValueError(f"Port {port} is out of valid range (1-65535).")

        if parsed.path and parsed.path != "/":
            raise ValueError(
                f"Unexpected URL path '{parsed.path}'. "
                "Ollama base URL must be an origin without a path."
            )

        if parsed.query:
            raise ValueError("Unexpected query parameters in Ollama base URL.")

        if parsed.fragment:
            raise ValueError("Unexpected fragment in Ollama base URL.")

        # Return normalized origin without trailing slash
        return f"{parsed.scheme}://{parsed.netloc}"

    @field_validator("max_steps", mode="before")
    @classmethod
    def validate_max_steps(cls, value: Any) -> int:
        """Validate max_steps range and type."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("max_steps must be an integer")
        if value < 1 or value > 100:
            raise ValueError("max_steps must be between 1 and 100")
        return value

    @field_validator("request_timeout", mode="before")
    @classmethod
    def validate_request_timeout(cls, value: Any) -> float:
        """Validate request_timeout range and type."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("request_timeout must be a number")
        if value <= 0 or value > 600:
            raise ValueError("request_timeout must be greater than 0 and at most 600 seconds")
        return float(value)

    @field_validator("workspace", mode="before")
    @classmethod
    def validate_workspace(cls, value: Any) -> Path:
        """Resolve workspace path and ensure it exists and is a directory."""
        if value is None:
            path = Path.cwd().resolve()
        elif isinstance(value, (str, Path)):
            path = Path(value).resolve()
        else:
            raise ValueError(f"Invalid workspace type: {type(value).__name__}")

        if not path.exists():
            raise ValueError(f"Workspace directory does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Workspace path is not a directory: {path}")
        return path


# =====================================================================
# Centralized Persistent Configuration (YOK AI 2.0 / Project 2)
# =====================================================================

DEFAULT_CONFIG_DIR_NAME = ".yok-ai"
DEFAULT_CONFIG_FILE_NAME = "config.toml"


class LocalModelsConfig(BaseModel):
    """Configuration for local model provider."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "ollama"
    model: str = "qwen2.5:3b"

    @field_validator("provider", "model")
    @classmethod
    def validate_non_empty(cls, v: str, info: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"models.local.{info.field_name} cannot be empty")
        return v.strip()


class CloudModelsConfig(BaseModel):
    """Configuration for cloud model provider."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    enabled: bool = False
    timeout_seconds: int = 60
    max_output_tokens: int = 4096
    max_requests_per_run: int = 10
    max_retries: int = 2
    fallback_enabled: bool = False

    @field_validator("provider", "model")
    @classmethod
    def validate_non_empty(cls, v: str, info: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"models.cloud.{info.field_name} cannot be empty")
        return v.strip()

    @field_validator("enabled", "fallback_enabled", mode="before")
    @classmethod
    def validate_bool(cls, v: Any, info: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            cleaned = v.strip().lower()
            if cleaned in ("true", "1", "yes", "on"):
                return True
            if cleaned in ("false", "0", "no", "off"):
                return False
        raise ValueError(f"models.cloud.{info.field_name} must be a boolean, got: {v}")

    @field_validator(
        "timeout_seconds",
        "max_output_tokens",
        "max_requests_per_run",
        "max_retries",
        mode="before",
    )
    @classmethod
    def validate_non_negative_int(cls, v: Any, info: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, (int, str)):
            raise ValueError(f"models.cloud.{info.field_name} must be an integer")
        try:
            val = int(v)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"models.cloud.{info.field_name} must be an integer, got: {v}"
            ) from exc
        if val < 0:
            raise ValueError(
                f"models.cloud.{info.field_name} cannot be negative, got: {val}"
            )
        if info.field_name in ("timeout_seconds", "max_output_tokens") and val == 0:
            raise ValueError(f"models.cloud.{info.field_name} must be positive")
        return val


SUPPORTED_PROVIDERS: frozenset[str] = frozenset({"ollama", "openai", "gemini"})
PRODUCTION_AGENT_ROLES: tuple[str, ...] = (
    "requirements",
    "architect",
    "developer",
    "qa",
    "debugger",
    "documentation",
)
_MAX_MODEL_NAME_CHARS = 128


class RoleModelConfig(BaseModel):
    """Provider and model assignment for a single production agent role."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "ollama"
    model: str = "qwen2.5:3b"

    @field_validator("provider", mode="before")
    @classmethod
    def validate_provider(cls, v: Any) -> str:
        if type(v) is not str or not v.strip():
            raise ValueError("models.roles.<role>.provider must be a non-empty string")
        cleaned = v.strip().lower()
        if cleaned not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider '{cleaned}'. "
                f"Supported providers: {sorted(SUPPORTED_PROVIDERS)}"
            )
        return cleaned

    @field_validator("model", mode="before")
    @classmethod
    def validate_model(cls, v: Any) -> str:
        if type(v) is not str or not v.strip():
            raise ValueError("models.roles.<role>.model must be a non-empty string")
        cleaned = v.strip()
        if len(cleaned) > _MAX_MODEL_NAME_CHARS:
            raise ValueError(
                f"models.roles.<role>.model exceeds {_MAX_MODEL_NAME_CHARS} characters"
            )
        return cleaned

    @model_validator(mode="after")
    def validate_provider_model_compatibility(self) -> "RoleModelConfig":
        """Reject obvious deterministic cross-provider model mismatches."""
        m_low = self.model.lower()
        if self.provider == "ollama" and m_low.startswith(("gpt-", "gemini-", "o1-", "o3-")):
            raise ValueError(
                f"Cloud model '{self.model}' is incompatible with local provider 'ollama'"
            )
        if self.provider == "openai" and m_low.startswith(
            ("gemini-", "qwen", "llama", "deepseek", "mistral", "phi")
        ):
            raise ValueError(
                f"Model '{self.model}' is incompatible with provider 'openai'"
            )
        if self.provider == "gemini" and m_low.startswith(
            ("gpt-", "o1-", "o3-", "qwen", "llama", "deepseek", "mistral", "phi")
        ):
            raise ValueError(
                f"Model '{self.model}' is incompatible with provider 'gemini'"
            )
        return self


class RoleModelsConfig(BaseModel):
    """Per-role model assignments for the six Agentic Software Factory roles."""

    model_config = ConfigDict(extra="forbid")

    requirements: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(provider="ollama", model="qwen2.5:3b")
    )
    architect: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(provider="ollama", model="qwen3:4b")
    )
    developer: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(provider="ollama", model="qwen2.5-coder:7b")
    )
    qa: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(provider="openai", model="gpt-6-luna")
    )
    debugger: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(provider="ollama", model="qwen2.5-coder:7b")
    )
    documentation: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(provider="ollama", model="qwen2.5:3b")
    )


class ModelsConfig(BaseModel):
    """Configuration for LLM models."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "ollama"
    planner: str = "qwen3:4b"
    coder: str = "qwen2.5-coder:7b"
    ollama_url: str = "http://127.0.0.1:11434"
    local: LocalModelsConfig = Field(default_factory=LocalModelsConfig)
    cloud: CloudModelsConfig = Field(default_factory=CloudModelsConfig)
    roles: RoleModelsConfig = Field(default_factory=RoleModelsConfig)

    @field_validator("provider", "planner", "coder", "ollama_url")
    @classmethod
    def validate_non_empty(cls, v: str, info: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"models.{info.field_name} cannot be empty")
        return v.strip()


class ExecutionConfig(BaseModel):
    """Configuration for autonomous agent execution."""

    model_config = ConfigDict(extra="forbid")

    max_steps: int = 30
    default_mode: str = "single"
    auto_approve: bool = False

    @field_validator("max_steps", mode="before")
    @classmethod
    def validate_max_steps(cls, v: Any) -> int:
        if isinstance(v, bool):
            raise ValueError("execution.max_steps must be an integer, not boolean")
        try:
            val = int(v)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"execution.max_steps must be an integer, got: {v}"
            ) from exc
        if not (1 <= val <= 100):
            raise ValueError(
                f"execution.max_steps must be between 1 and 100, got: {val}"
            )
        return val

    @field_validator("default_mode")
    @classmethod
    def validate_default_mode(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("execution.default_mode must be a string")
        cleaned = v.strip().lower()
        if cleaned not in ("single", "dual", "dual-model"):
            raise ValueError(
                f"Invalid execution.default_mode '{v}'. Allowed modes: 'single', 'dual'"
            )
        return "dual" if cleaned == "dual-model" else cleaned

    @field_validator("auto_approve", mode="before")
    @classmethod
    def validate_auto_approve(cls, v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            cleaned = v.strip().lower()
            if cleaned in ("true", "1", "yes", "on"):
                return True
            if cleaned in ("false", "0", "no", "off"):
                return False
        raise ValueError(
            f"execution.auto_approve must be a boolean, got: {v}"
        )


class VerificationConfig(BaseModel):
    """Configuration for requirement verification."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    require_behavioral_checks: bool = True
    strict_semantic: bool = False

    @field_validator("enabled", "require_behavioral_checks", "strict_semantic", mode="before")
    @classmethod
    def validate_bool(cls, v: Any, info: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            cleaned = v.strip().lower()
            if cleaned in ("true", "1", "yes", "on"):
                return True
            if cleaned in ("false", "0", "no", "off"):
                return False
        raise ValueError(
            f"verification.{info.field_name} must be a boolean, got: {v}"
        )


class AgentsConfig(BaseModel):
    """Configuration flags for agent roles in Agentic Software Factory."""

    model_config = ConfigDict(extra="forbid")

    requirements: bool = True
    architect: bool = True
    developer: bool = True
    qa: bool = True
    debugger: bool = True
    documentation: bool = True

    @field_validator(
        "requirements",
        "architect",
        "developer",
        "qa",
        "debugger",
        "documentation",
        mode="before",
    )
    @classmethod
    def validate_agent_flag(cls, v: Any, info: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            cleaned = v.strip().lower()
            if cleaned in ("true", "1", "yes", "on"):
                return True
            if cleaned in ("false", "0", "no", "off"):
                return False
        raise ValueError(
            f"agents.{info.field_name} must be a boolean flag, got: {v}"
        )


class YokConfig(BaseModel):
    """Centralized persistent configuration model for YOK AI 2.0."""

    model_config = ConfigDict(extra="forbid")

    models: ModelsConfig = Field(default_factory=ModelsConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)


SUPPORTED_CONFIG_KEYS: dict[str, type] = {
    # Models (legacy / active local)
    "models.provider": str,
    "models.planner": str,
    "models.coder": str,
    # Models (local hybrid)
    "models.local.provider": str,
    "models.local.model": str,
    # Models (cloud hybrid)
    "models.cloud.provider": str,
    "models.cloud.model": str,
    "models.cloud.enabled": bool,
    "models.cloud.timeout_seconds": int,
    "models.cloud.max_output_tokens": int,
    "models.cloud.max_requests_per_run": int,
    "models.cloud.max_retries": int,
    "models.cloud.fallback_enabled": bool,
    # Models (per-role)
    "models.roles.requirements.provider": str,
    "models.roles.requirements.model": str,
    "models.roles.architect.provider": str,
    "models.roles.architect.model": str,
    "models.roles.developer.provider": str,
    "models.roles.developer.model": str,
    "models.roles.qa.provider": str,
    "models.roles.qa.model": str,
    "models.roles.debugger.provider": str,
    "models.roles.debugger.model": str,
    "models.roles.documentation.provider": str,
    "models.roles.documentation.model": str,
    # Execution
    "execution.max_steps": int,
    "execution.default_mode": str,
    "execution.auto_approve": bool,
    # Verification
    "verification.enabled": bool,
    "verification.require_behavioral_checks": bool,
    "verification.strict_semantic": bool,
    # Agents
    "agents.requirements": bool,
    "agents.architect": bool,
    "agents.developer": bool,
    "agents.qa": bool,
    "agents.debugger": bool,
    "agents.documentation": bool,
}


def get_config_dir() -> Path:
    """Return the cross-platform base configuration directory (~/.yok-ai)."""
    return Path.home() / DEFAULT_CONFIG_DIR_NAME


def get_config_path(override_path: Path | str | None = None) -> Path:
    """Return the active configuration file path.

    Precedence:
    1. Explicit override_path argument.
    2. YOK_CONFIG_PATH environment variable.
    3. Default location (%USERPROFILE%\\.yok-ai\\config.toml or ~/.yok-ai/config.toml).
    """
    if override_path is not None:
        return Path(override_path).resolve()
    env_override = os.environ.get("YOK_CONFIG_PATH")
    if env_override:
        return Path(env_override).resolve()
    return (get_config_dir() / DEFAULT_CONFIG_FILE_NAME).resolve()


def atomic_write_text(file_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text content to file using a temporary file in the same directory."""
    target = file_path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_file = target.with_name(f"{target.name}.tmp.{uuid.uuid4().hex[:8]}")
    try:
        with open(temp_file, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        temp_file.replace(target)
    except Exception:
        if temp_file.exists():
            with suppress(OSError):
                temp_file.unlink()
        raise


def dump_toml(data: dict[str, Any]) -> str:
    """Serialize configuration dictionary to structured TOML format recursively."""
    lines: list[str] = []
    section_order = ["models", "execution", "verification", "agents"]
    all_sections = [s for s in section_order if s in data]
    for s in data:
        if s not in all_sections:
            all_sections.append(s)

    def _format_value(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return str(v)
        if isinstance(v, str):
            return json.dumps(v, ensure_ascii=False).replace("\x7f", "\\u007f")
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(_format_value(item) for item in v) + "]"
        return f'"{v}"'

    # Emit any root-level scalars first if present
    root_scalars = {k: v for k, v in data.items() if not isinstance(v, dict)}
    if root_scalars:
        for k, v in root_scalars.items():
            lines.append(f"{k} = {_format_value(v)}")
        lines.append("")

    def _emit_table(table_path: str, table_dict: dict[str, Any]) -> None:
        scalars = {k: v for k, v in table_dict.items() if not isinstance(v, dict)}
        subtables = {k: v for k, v in table_dict.items() if isinstance(v, dict)}

        if scalars or not subtables:
            lines.append(f"[{table_path}]")
            for k, v in scalars.items():
                lines.append(f"{k} = {_format_value(v)}")
            lines.append("")

        for sub_name, sub_values in subtables.items():
            _emit_table(f"{table_path}.{sub_name}", sub_values)

    for section in all_sections:
        values = data.get(section)
        if isinstance(values, dict):
            _emit_table(section, values)

    return "\n".join(lines).strip() + "\n"


def load_config(path: Path | str | None = None) -> YokConfig:
    """Load configuration from the specified or active configuration file path."""
    target_path = get_config_path(path)
    if not target_path.exists():
        raise FileNotFoundError(f"Configuration file does not exist: {target_path}")

    with open(target_path, "rb") as f:
        try:
            parsed = tomllib.load(f)
        except Exception as exc:
            raise ValueError(
                f"Failed to parse configuration file at '{target_path}': {exc}"
            ) from exc

    try:
        return YokConfig.model_validate(parsed)
    except Exception as exc:
        raise ValueError(
            f"Invalid configuration content at '{target_path}': {exc}"
        ) from exc


def save_config(config: YokConfig, path: Path | str | None = None) -> Path:
    """Persist YokConfig to the target configuration file using atomic write."""
    target_path = get_config_path(path)
    toml_str = dump_toml(config.model_dump())
    atomic_write_text(target_path, toml_str)
    return target_path


def load_or_create_config(path: Path | str | None = None) -> YokConfig:
    """Load existing configuration, or create and persist default configuration if not present."""
    target_path = get_config_path(path)
    if target_path.exists() and target_path.is_file():
        return load_config(target_path)

    default_config = YokConfig()
    save_config(default_config, target_path)
    return default_config


def list_config_values(
    config: YokConfig | None = None,
    path: Path | str | None = None,
) -> dict[str, Any]:
    """Return all supported configuration keys and values in a flattened dictionary."""
    cfg = config if config is not None else load_or_create_config(path)
    raw = cfg.model_dump()
    flat: dict[str, Any] = {}

    def _flatten(d: dict[str, Any], prefix: str = "") -> None:
        for k, v in d.items():
            full_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                _flatten(v, prefix=full_key)
            elif full_key in SUPPORTED_CONFIG_KEYS:
                flat[full_key] = v

    _flatten(raw)
    return flat


def get_config_value(key: str, path: Path | str | None = None) -> Any:
    """Retrieve a configuration value by section name or dotted key."""
    cleaned_key = key.strip()
    cfg = load_or_create_config(path)

    # Allow retrieving an entire section or role subtable dictionary
    if cleaned_key in ("models", "execution", "verification", "agents"):
        return getattr(cfg, cleaned_key).model_dump()
    if cleaned_key == "models.roles":
        return cfg.models.roles.model_dump()
    if cleaned_key.startswith("models.roles."):
        role_part = cleaned_key[len("models.roles.") :]
        if role_part in PRODUCTION_AGENT_ROLES:
            return getattr(cfg.models.roles, role_part).model_dump()

    if cleaned_key not in SUPPORTED_CONFIG_KEYS:
        supported_list = "\n".join(f"  - {k}" for k in sorted(SUPPORTED_CONFIG_KEYS.keys()))
        raise ValueError(
            f"Unknown configuration key '{cleaned_key}'.\n"
            f"Supported configuration keys:\n{supported_list}"
        )

    parts = cleaned_key.split(".")
    obj: Any = cfg
    for p in parts:
        obj = getattr(obj, p)
    return obj


def set_config_value(
    key: str,
    value: Any,
    path: Path | str | None = None,
) -> tuple[YokConfig, Any]:
    """Validate, update, and atomically persist a configuration setting."""
    cleaned_key = key.strip()
    if cleaned_key not in SUPPORTED_CONFIG_KEYS:
        supported_list = "\n".join(f"  - {k}" for k in sorted(SUPPORTED_CONFIG_KEYS.keys()))
        raise ValueError(
            f"Unknown configuration key '{cleaned_key}'.\n"
            f"Supported configuration keys:\n{supported_list}"
        )

    target_type = SUPPORTED_CONFIG_KEYS[cleaned_key]
    typed_val: Any

    if target_type is bool:
        if isinstance(value, bool):
            typed_val = value
        elif isinstance(value, str):
            clean_str = value.strip().lower()
            if clean_str in ("true", "1", "yes", "on"):
                typed_val = True
            elif clean_str in ("false", "0", "no", "off"):
                typed_val = False
            else:
                raise ValueError(
                    f"Invalid boolean value '{value}' for '{cleaned_key}'. "
                    "Allowed values: true, false"
                )
        else:
            raise ValueError(
                f"Invalid boolean value '{value}' for '{cleaned_key}'. "
                "Allowed values: true, false"
            )
    elif target_type is int:
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(
                f"Invalid integer value '{value}' for '{cleaned_key}': value must be an integer"
            )
        try:
            typed_val = int(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Invalid integer value '{value}' for '{cleaned_key}': value must be an integer"
            ) from exc
        if cleaned_key == "execution.max_steps" and not (1 <= typed_val <= 100):
            raise ValueError(
                f"Invalid value '{value}' for '{cleaned_key}': max_steps must be between 1 and 100"
            )
        if cleaned_key.startswith("models.cloud.") and typed_val < 0:
            raise ValueError(
                f"Invalid value '{value}' for '{cleaned_key}': value cannot be negative"
            )
    elif target_type is str:
        if not isinstance(value, str):
            raise ValueError(
                f"Invalid string value '{value}' for '{cleaned_key}': value must be a string"
            )
        typed_val = value.strip()
        if not typed_val:
            raise ValueError(f"Value for '{cleaned_key}' cannot be empty")
        if cleaned_key == "execution.default_mode":
            mode_clean = typed_val.lower()
            if mode_clean not in ("single", "dual", "dual-model"):
                raise ValueError(
                    f"Invalid default_mode '{value}'. Allowed modes: 'single', 'dual'"
                )
            typed_val = "dual" if mode_clean == "dual-model" else mode_clean
    else:
        typed_val = value

    cfg = load_or_create_config(path)
    parts = cleaned_key.split(".")

    raw_dict = cfg.model_dump()
    target_dict = raw_dict
    for p in parts[:-1]:
        target_dict = target_dict[p]
    target_dict[parts[-1]] = typed_val

    # Re-validate with Pydantic
    updated_cfg = YokConfig.model_validate(raw_dict)
    save_config(updated_cfg, path)
    return updated_cfg, typed_val


def reset_config(path: Path | str | None = None) -> YokConfig:
    """Restore configuration file to default settings."""
    default_cfg = YokConfig()
    save_config(default_cfg, path)
    return default_cfg


def set_role_model(
    role: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    path: Path | str | None = None,
) -> tuple[YokConfig, RoleModelConfig]:
    """Atomically update provider and/or model for a production agent role."""
    clean_role = role.strip().lower() if isinstance(role, str) else ""
    if clean_role not in PRODUCTION_AGENT_ROLES:
        raise ValueError(
            f"Unknown agent role '{role}'. Supported roles: {list(PRODUCTION_AGENT_ROLES)}"
        )
    if provider is None and model is None:
        raise ValueError("At least one of provider or model must be specified")

    cfg = load_or_create_config(path)
    raw_dict = cfg.model_dump()
    role_dict = raw_dict["models"]["roles"][clean_role]
    if provider is not None:
        role_dict["provider"] = provider
    if model is not None:
        role_dict["model"] = model

    updated_cfg = YokConfig.model_validate(raw_dict)
    save_config(updated_cfg, path)
    return updated_cfg, getattr(updated_cfg.models.roles, clean_role)


class RoleModelResolution(BaseModel):
    """Deterministic resolved provider/model assignment for a production role.

    Cloud authorization remains governed exclusively by models.cloud.enabled
    and ModelRouter; cloud_authorized=True is informational only for cloud
    providers and never overrides per-run local-only restrictions.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str
    provider: str
    model: str
    source: Literal["explicit_override", "role_config", "legacy_inherited", "default"]
    cloud_required: bool
    cloud_authorized: bool


def resolve_role_model(
    role: str,
    config: YokConfig,
    *,
    explicit_provider: str | None = None,
    explicit_model: str | None = None,
) -> RoleModelResolution:
    """Deterministically resolve provider and model for a production agent role.

    Precedence:
    1. Explicit trusted override (explicit_provider / explicit_model).
    2. Explicit role-specific configuration (models.roles.<role>).
    3. Legacy configuration inheritance (models.local / models.planner / models.coder /
       models.cloud) when customized and models.roles.<role> was not explicitly set.
    4. Default RoleModelsConfig assignment.
    """
    clean_role = role.strip().lower() if isinstance(role, str) else ""
    if clean_role not in PRODUCTION_AGENT_ROLES:
        raise ValueError(
            f"Unknown agent role '{role}'. Supported roles: {list(PRODUCTION_AGENT_ROLES)}"
        )

    roles_cfg = config.models.roles
    role_entry: RoleModelConfig = getattr(roles_cfg, clean_role)

    if explicit_provider is not None or explicit_model is not None:
        cand = RoleModelConfig(
            provider=explicit_provider if explicit_provider is not None else role_entry.provider,
            model=explicit_model if explicit_model is not None else role_entry.model,
        )
        provider, model = cand.provider, cand.model
        source: Literal["explicit_override", "role_config", "legacy_inherited", "default"] = (
            "explicit_override"
        )
    elif clean_role in roles_cfg.model_fields_set and (
        "provider" in role_entry.model_fields_set or "model" in role_entry.model_fields_set
    ):
        provider, model = role_entry.provider, role_entry.model
        source = "role_config"
    else:
        # Dynamic legacy inheritance when role was not explicitly overridden
        local_defaults = LocalModelsConfig()
        cloud_defaults = CloudModelsConfig()
        models_cfg = config.models

        if clean_role in ("requirements", "documentation") and (
            models_cfg.local.model != local_defaults.model
            or models_cfg.local.provider != local_defaults.provider
        ):
            provider, model = models_cfg.local.provider, models_cfg.local.model
            source = "legacy_inherited"
        elif clean_role == "architect" and models_cfg.planner != "qwen3:4b":
            provider, model = models_cfg.provider, models_cfg.planner
            source = "legacy_inherited"
        elif clean_role in ("developer", "debugger") and models_cfg.coder != "qwen2.5-coder:7b":
            provider, model = models_cfg.provider, models_cfg.coder
            source = "legacy_inherited"
        elif clean_role == "qa" and (
            models_cfg.cloud.provider != cloud_defaults.provider
            or models_cfg.cloud.model != cloud_defaults.model
        ):
            provider, model = models_cfg.cloud.provider, models_cfg.cloud.model
            source = "legacy_inherited"
        else:
            provider, model = role_entry.provider, role_entry.model
            source = "default"

    cloud_required = provider in ("openai", "gemini")
    cloud_authorized = bool(config.models.cloud.enabled) if cloud_required else False
    return RoleModelResolution(
        role=clean_role,
        provider=provider,
        model=model,
        source=source,
        cloud_required=cloud_required,
        cloud_authorized=cloud_authorized,
    )
