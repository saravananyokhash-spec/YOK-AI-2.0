"""Command-line interface for YOK AI 2.0.

Provides 'yok' CLI commands using Click.
"""

import io
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
from pydantic import ValidationError

from yok_ai import __version__
from yok_ai.capabilities import (
    RoleCapabilityStatus,
    build_system_capability_report,
    format_readiness_label,
)
from yok_ai.config import (
    AppConfig,
    YokConfig,
    dump_toml,
    get_config_path,
    get_config_value,
    list_config_values,
    load_config,
    load_or_create_config,
    reset_config,
    set_config_value,
    set_role_model,
)
from yok_ai.llm import (
    ChatMessage,
    ChatRequest,
    LLMError,
    ModelRouter,
    OllamaClient,
    Role,
    create_default_registry,
)
from yok_ai.multi_agent import (
    AgentContext,
    AgentLifecycleState,
    AgentMessage,
    AgentMessageType,
    AgentRegistry,
    AgentTask,
    DiagnosticTestAgent,
    MessageBus,
)
from yok_ai.multi_agent.diagnostic_cli import orchestration_group


def format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic ValidationError into a user-friendly string."""
    messages = []
    for error in exc.errors():
        location = " -> ".join(str(loc) for loc in error["loc"]) if error["loc"] else "config"
        messages.append(f"{location}: {error['msg']}")
    return " | ".join(messages)


def format_size(size_bytes: int | None) -> str:
    """Format byte count into human-readable representation."""
    if size_bytes is None:
        return "N/A"
    bytes_float = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_float < 1024.0:
            return f"{bytes_float:.1f} {unit}"
        bytes_float /= 1024.0
    return f"{bytes_float:.1f} PB"


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version=__version__, prog_name="yok", message="%(prog)s version %(version)s")
def cli() -> None:
    """YOK AI 2.0: Local autonomous AI coding agent."""


def _resolve_effective_ask_defaults() -> tuple[str | None, str | None]:
    """Return configured default local model and Ollama URL from YokConfig if present."""
    try:
        cfg_path = get_config_path()
        if not cfg_path.is_file():
            return None, None
        yok_cfg = load_config()
        model_name = yok_cfg.models.local.model.strip() if yok_cfg.models.local.model else None
        ollama_url = yok_cfg.models.ollama_url.strip() if yok_cfg.models.ollama_url else None
        return model_name, ollama_url
    except Exception:
        return None, None


def _probe_ollama_via_cli(
    yok_cfg: YokConfig, base_url: str | None = None
) -> tuple[bool, list[str], str | None, str]:
    """Read-only probe using cli.OllamaClient so unit mocks intercept cleanly."""
    from yok_ai.llm.exceptions import LLMConnectionError, LLMTimeoutError

    ollama_url = (base_url or yok_cfg.models.ollama_url or "http://127.0.0.1:11434").strip()
    installed_models: list[str] = []
    connected = False
    error: str | None = None
    client = OllamaClient(base_url=ollama_url, timeout=2.0, max_retries=0)
    try:
        models_info = client.list_models()
        installed_models = sorted(
            {
                (m.name or m.model or "").strip()
                for m in (models_info or [])
                if (m.name or m.model or "").strip()
            }
        )
        connected = True
    except (LLMConnectionError, LLMTimeoutError, Exception) as exc:
        error = str(exc)
    finally:
        client.close()
    return connected, installed_models, error, ollama_url


def _availability_note(role_status: RoleCapabilityStatus, ollama_connected: bool) -> str:
    """Format model availability string without fabricating connectivity."""
    if role_status.is_cloud:
        return "cloud target (unprobed)"
    if not ollama_connected:
        return "ollama offline"
    if role_status.model_available is True:
        return "model installed"
    if role_status.model_available is False:
        return "model MISSING"
    return "not verified"


@cli.command("info")
@click.option(
    "--model",
    "-m",
    default=None,
    type=str,
    help="Override configured LLM model name.",
)
@click.option(
    "--workspace",
    "-w",
    default=None,
    type=click.Path(),
    help="Override configured workspace directory.",
)
def info(model: str | None, workspace: str | None) -> None:
    """Display application information and resolved configuration."""
    overrides = {}
    if model is not None:
        overrides["model"] = model
    if workspace is not None:
        overrides["workspace"] = workspace

    try:
        config = AppConfig(**overrides)
    except ValidationError as exc:
        click.secho(f"Error: {format_validation_error(exc)}", fg="red", err=True)
        sys.exit(1)
    except Exception as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)

    yok_cfg = load_or_create_config()
    cap_report = build_system_capability_report(yok_cfg, check_ollama=False)
    impl_names = ", ".join(r.role for r in cap_report.roles if r.implemented and not r.is_cloud)
    local_models = ", ".join(g.model for g in cap_report.local_model_groups)
    cloud_global = "enabled" if cap_report.global_cloud_enabled else "disabled"

    click.echo(f"Application:         YOK AI v{__version__}")
    click.echo(f"CLI Source:          {cap_report.cli_source_path}")
    click.echo(f"Model:               {config.model}")
    click.echo(f"Ollama Base URL:     {config.ollama_base_url}")
    click.echo(f"Workspace Directory: {config.workspace}")
    click.echo(f"Max Agent Steps:     {config.max_steps}")
    click.echo(f"Request Timeout:     {config.request_timeout}s")
    click.echo(
        f"Cloud Policy:        Local-only default (cloud prohibited without --cloud-review; "
        f"global models.cloud.enabled={cloud_global})"
    )
    click.echo(
        f"Local Role Models:   {cap_report.distinct_local_models_count} distinct "
        f"({local_models or 'none'}) -> {impl_names or 'none'}"
    )
    click.echo(
        "Special Roles:       qa=cloud-review gate only; "
        "documentation=configured only (NOT IMPLEMENTED)"
    )


@cli.command("status")
@click.option(
    "--workspace",
    "-w",
    default=None,
    type=click.Path(),
    help="Workspace directory to inspect (default: current working directory).",
)
@click.option(
    "--base-url",
    default=None,
    type=str,
    help="Override Ollama base URL.",
)
def status(workspace: str | None, base_url: str | None) -> None:
    """Display version, workspace, Ollama connectivity, role mappings, and agent status."""
    yok_cfg = load_or_create_config()
    ws_path = Path(workspace).resolve() if workspace else Path.cwd().resolve()
    ws_state = "valid directory" if (ws_path.exists() and ws_path.is_dir()) else "missing/invalid"
    ollama_connected, installed_models, ollama_error, ollama_url = _probe_ollama_via_cli(
        yok_cfg, base_url=base_url
    )

    cap = build_system_capability_report(
        yok_cfg,
        local_only=True,
        ollama_connected=ollama_connected,
        installed_models=installed_models,
        ollama_error=ollama_error,
        ollama_url_override=ollama_url,
    )

    click.echo("=" * 72)
    click.echo("YOK AI 2.0 Runtime Status")
    click.echo("=" * 72)
    click.echo(f"Version:             YOK AI v{__version__}")
    click.echo(f"CLI Source:          {cap.cli_source_path}")
    click.echo(f"Python Executable:   {sys.executable}")
    click.echo(f"Workspace:           {ws_path} ({ws_state})")
    click.echo(f"Ollama URL:          {ollama_url}")
    if ollama_connected:
        click.secho("Ollama Connectivity: Connected", fg="green")
        models_summary = ", ".join(installed_models) if installed_models else "(none installed)"
        click.echo(f"Local Models ({len(installed_models)}):    {models_summary}")
    else:
        click.secho(f"Ollama Connectivity: Unreachable ({ollama_error or 'offline'})", fg="yellow")
        click.echo("Local Models:        Unavailable while Ollama is offline")
    click.echo(
        f"Cloud Policy:        Local-only default (cloud prohibited; "
        f"global models.cloud.enabled={'true' if cap.global_cloud_enabled else 'false'})"
    )

    click.echo(
        f"\nDistinct Local Models ({cap.distinct_local_models_count}) -> Role Assignments:"
    )
    for grp in cap.local_model_groups:
        inst_note = (
            "installed"
            if grp.installed is True
            else "MISSING"
            if grp.installed is False
            else "unverified"
        )
        roles_desc = ", ".join(
            f"{r}{' (configured only)' if r in grp.configured_only_roles else ''}"
            for r in grp.roles
        )
        click.echo(f"  * ollama/{grp.model:<20} [{inst_note}] -> {roles_desc}")

    click.echo("\nRole Capabilities, Implementation & Runtime State (local-only policy):")
    for r in cap.roles:
        readiness = format_readiness_label(r)
        flag_label = "enabled" if r.config_enabled else "disabled"
        avail_label = _availability_note(r, ollama_connected)
        click.echo(
            f"  - {r.role:<17} model={r.provider}/{r.model:<20} "
            f"[{readiness}; flag={flag_label}; {avail_label}; live={r.live_state}; "
            f"active=none; {r.cloud_policy}; via={r.execution_mechanism}]"
        )

    reg_labels = ", ".join(
        f"{a.agent_id} ({'registered' if a.registered_in_default_registry else 'standalone class'})"
        for a in cap.registered_agents
    )
    click.echo("\nRegistered & Standalone BaseAgent Classes / Orchestration Capabilities:")
    click.echo(f"  * BaseAgent Classes:     {reg_labels or 'none'} (active_runs=0 in CLI status)")
    click.echo(
        "  * Multi-Model Pipeline:  TaskPlanner, ReActAgent, CentralOrchestrator "
        "(COHERENT / DISTRIBUTED), AST/JS/CSS/JSON static checks, syntax repair"
    )
    click.echo("  * Studio Integration:    Local API + ConPTY PowerShell terminal bridge")
    click.echo("=" * 72)


@cli.command("doctor")
@click.option(
    "--workspace",
    "-w",
    default=None,
    type=click.Path(),
    help="Workspace directory to verify (default: current working directory).",
)
@click.option(
    "--check-ollama",
    "--check-llm",
    "check_ollama",
    is_flag=True,
    default=False,
    help="Verify Ollama server reachability and configured model availability.",
)
def doctor(workspace: str | None, check_ollama: bool) -> None:
    """Verify local environment readiness and configuration validity."""
    all_passed = True

    click.echo("YOK AI Environment Diagnostic (doctor)")
    click.echo("=" * 45)

    # 1. Python version check
    major, minor, micro = sys.version_info.major, sys.version_info.minor, sys.version_info.micro
    version_str = f"{major}.{minor}.{micro}"
    if (3, 11) <= sys.version_info < (3, 14):
        msg = f"[PASS] Python Version:       {version_str} (compatible >=3.11, <3.14)"
        click.secho(msg, fg="green")
    else:
        click.secho(
            f"[FAIL] Python Version:       {version_str} (incompatible, requires >=3.11, <3.14)",
            fg="red",
        )
        all_passed = False

    # 2. Workspace directory check
    ws_path = Path(workspace).resolve() if workspace else Path.cwd().resolve()
    if ws_path.exists() and ws_path.is_dir():
        click.secho(f"[PASS] Workspace Directory:  {ws_path} (exists, is directory)", fg="green")
    else:
        click.secho(
            f"[FAIL] Workspace Directory:  {ws_path} (does not exist or not a directory)",
            fg="red",
        )
        all_passed = False

    # 3. Configuration validity check
    app_cfg: AppConfig | None = None
    try:
        resolved_model, resolved_url = _resolve_effective_ask_defaults()
        app_cfg_kwargs: dict[str, Any] = {}
        if ws_path.exists() and ws_path.is_dir():
            app_cfg_kwargs["workspace"] = ws_path
        if resolved_model:
            app_cfg_kwargs["model"] = resolved_model
        if resolved_url:
            app_cfg_kwargs["ollama_base_url"] = resolved_url
        app_cfg = AppConfig(**app_cfg_kwargs)
        cfg_msg = "[PASS] Configuration Model:  AppConfig default validation succeeded"
        click.secho(cfg_msg, fg="green")
    except ValidationError as exc:
        click.secho(f"[FAIL] Configuration Model:  {format_validation_error(exc)}", fg="red")
        all_passed = False

    # 4. Ollama connectivity check
    if not check_ollama:
        click.secho(
            "[INFO] Ollama Connectivity:  Not checked "
            "(pass --check-ollama to test server and model)",
            fg="yellow",
        )
    else:
        from yok_ai.llm.exceptions import LLMConnectionError, LLMTimeoutError
        from yok_ai.llm.ollama import OllamaClient

        ollama_url = app_cfg.ollama_base_url if app_cfg else "http://127.0.0.1:11434"
        target_model = app_cfg.model if app_cfg else "qwen2.5:3b"

        try:
            with OllamaClient(base_url=ollama_url, timeout=5.0, max_retries=0) as client:
                try:
                    available_models = client.list_models()
                    click.secho(
                        f"[PASS] Ollama Reachability: Reachable at {ollama_url}",
                        fg="green",
                    )
                except (LLMConnectionError, LLMTimeoutError) as exc:
                    click.secho(
                        f"[FAIL] Ollama Reachability: Unreachable at {ollama_url} ({exc})",
                        fg="red",
                    )
                    all_passed = False
                    available_models = None

                if available_models is not None:
                    if client.is_model_available(target_model):
                        click.secho(
                            f"[PASS] Configured Model:    '{target_model}' is installed "
                            f"and available",
                            fg="green",
                        )
                    else:
                        model_names = [m.name for m in available_models]
                        click.secho(
                            f"[FAIL] Configured Model:    '{target_model}' not found in Ollama. "
                            f"Installed models: {model_names}",
                            fg="red",
                        )
                        all_passed = False
        except Exception as exc:
            click.secho(
                f"[FAIL] Ollama Reachability: Diagnostic check error: {exc}",
                fg="red",
            )
            all_passed = False

    click.echo("=" * 45)
    if all_passed:
        click.secho("Result: Environment is healthy and ready.", fg="green")
        sys.exit(0)
    else:
        click.secho("Result: Diagnostics detected environment issues.", fg="red", err=True)
        sys.exit(1)


def _list_local_models(base_url: str | None = None) -> None:
    """Display locally installed Ollama models and assigned specialized roles."""
    config_kwargs = {}
    if base_url is not None:
        config_kwargs["ollama_base_url"] = base_url

    try:
        config = AppConfig(**config_kwargs)
    except ValidationError as exc:
        click.secho(f"Error: {format_validation_error(exc)}", fg="red", err=True)
        sys.exit(1)

    client = OllamaClient(base_url=config.ollama_base_url, timeout=config.request_timeout)
    try:
        available = client.list_models()
    except LLMError as exc:
        click.secho(f"Error connecting to Ollama: {exc}", fg="red", err=True)
        sys.exit(1)
    finally:
        client.close()

    if not available:
        click.echo("No models found on Ollama server.")
        return

    yok_cfg = load_or_create_config()
    installed_names = [
        (m.name or m.model or "").strip() for m in available if (m.name or m.model or "").strip()
    ]
    cap = build_system_capability_report(
        yok_cfg,
        local_only=True,
        ollama_connected=True,
        installed_models=installed_names,
        ollama_url_override=config.ollama_base_url,
    )
    roles_by_model = {g.model: g for g in cap.local_model_groups}

    click.echo(f"Installed Ollama models ({config.ollama_base_url}):")
    click.echo(f"{'NAME':<28} {'SIZE':<12} {'MODIFIED':<22} {'ASSIGNED ROLES'}")
    click.echo("-" * 92)
    for m in available:
        size_str = format_size(m.size)
        mod_str = m.modified_at[:19] if m.modified_at else "Unknown"
        grp = roles_by_model.get(m.name)
        if grp is None and m.name.endswith(":latest"):
            grp = roles_by_model.get(m.name[: -len(":latest")])
        if grp:
            roles_str = ", ".join(
                f"{r}{'*' if r in grp.configured_only_roles else ''}" for r in grp.roles
            )
        else:
            roles_str = "(unassigned)"
        click.echo(f"{m.name:<28} {size_str:<12} {mod_str:<22} {roles_str}")
    click.echo(
        f"\nDistinct local role models configured: {cap.distinct_local_models_count} "
        "(* = configured only / not implemented). Effective policy: local-only (cloud prohibited)."
    )


@cli.group("models", invoke_without_command=True)
@click.option(
    "--base-url",
    "-b",
    default=None,
    type=str,
    help="Ollama server base URL (e.g. http://127.0.0.1:11434).",
)
@click.pass_context
def models(ctx: click.Context, base_url: str | None) -> None:
    """Manage and inspect LLM model providers (local and cloud)."""
    if ctx.invoked_subcommand is None:
        _list_local_models(base_url=base_url)


@models.command("list")
@click.option(
    "--provider",
    "-p",
    default=None,
    type=click.Choice(["ollama", "gemini", "openai"], case_sensitive=False),
    help="Filter models by provider.",
)
@click.option(
    "--base-url",
    "-b",
    default=None,
    type=str,
    help="Ollama server base URL.",
)
def models_list(provider: str | None, base_url: str | None) -> None:
    """List available models across local and cloud providers."""
    target_p = provider.lower() if provider else None
    if target_p == "ollama" or target_p is None:
        _list_local_models(base_url=base_url)

    if target_p in ("gemini", "openai"):
        yok_cfg = load_or_create_config()
        registry = create_default_registry(config=yok_cfg)
        try:
            prov = registry.get(target_p)
            models_result = prov.list_models()
            click.echo(f"\nAvailable {target_p.title()} models (cloud):")
            click.echo(f"{'NAME':<35} {'PROVIDER':<10}")
            click.echo("-" * 48)
            for m in models_result:
                click.echo(f"{m.name:<35} {m.provider:<10}")
        except LLMError as exc:
            click.secho(f"Could not list models for '{target_p}': {exc}", fg="yellow")
        except Exception as exc:
            click.secho(f"Error querying '{target_p}': {exc}", fg="red", err=True)


@models.command("status")
def models_status() -> None:
    """Display status of all local and cloud model providers without billable inference."""
    yok_cfg = load_or_create_config()
    click.echo("=" * 65)
    click.echo("YOK AI 2.0 Model Providers Diagnostic Status (Zero Inference)")
    click.echo("=" * 65)

    # 1. Ollama (local)
    base_url = "http://127.0.0.1:11434"
    if hasattr(yok_cfg.models, "ollama_url"):
        base_url = yok_cfg.models.ollama_url
    client = OllamaClient(base_url=base_url, timeout=3.0)
    ollama_status = "OFFLINE"
    ollama_details = f"Unreachable at {base_url}"
    try:
        available_models = client.list_models()
        ollama_status = "ONLINE"
        ollama_details = f"{len(available_models)} models installed ({base_url})"
    except Exception as exc:
        ollama_details = f"Cannot connect to {base_url}: {exc}"
    finally:
        client.close()

    click.echo("Provider:  ollama (local)")
    click.echo(f"Status:    {ollama_status}")
    click.echo(f"Details:   {ollama_details}")
    click.echo("-" * 65)

    # 2. Gemini (cloud)
    cloud_enabled = getattr(yok_cfg.models.cloud, "enabled", False)
    global_auth = "AUTHORIZED" if cloud_enabled else "DISABLED (models.cloud.enabled=false)"
    cfg_provider = (getattr(yok_cfg.models.cloud, "provider", "") or "").lower()
    cfg_model = getattr(yok_cfg.models.cloud, "model", "") or ""

    gemini_key = os.environ.get("GEMINI_API_KEY")
    gemini_key_status = "CONFIGURED" if gemini_key and gemini_key.strip() else "MISSING"
    gemini_selected = cfg_provider == "gemini"
    if gemini_selected and cloud_enabled:
        gemini_status = "SELECTED (ACTIVE)"
    elif gemini_selected:
        gemini_status = "SELECTED (INACTIVE - Cloud Disabled)"
    else:
        gemini_status = f"NOT SELECTED (configured: {cfg_provider or 'none'})"

    try:
        import google.genai  # noqa: F401
        gemini_sdk = "INSTALLED (google.genai)"
    except ImportError:
        try:
            import google.generativeai  # noqa: F401
            gemini_sdk = "INSTALLED (google.generativeai)"
        except ImportError:
            gemini_sdk = "MISSING (pip install google-genai)"

    click.echo("Provider:  gemini (cloud)")
    click.echo(f"Global Auth:     {global_auth}")
    click.echo(f"Provider Status: {gemini_status}")
    if gemini_selected and cfg_model:
        click.echo(f"Active Model:    {cfg_model}")
    click.echo(f"API Key:         {gemini_key_status} (GEMINI_API_KEY)")
    click.echo(f"SDK:             {gemini_sdk}")
    click.echo("-" * 65)

    # 3. OpenAI (cloud)
    openai_key = os.environ.get("OPENAI_API_KEY")
    openai_key_status = "CONFIGURED" if openai_key and openai_key.strip() else "MISSING"
    openai_selected = cfg_provider == "openai"
    if openai_selected and cloud_enabled:
        openai_status = "SELECTED (ACTIVE)"
    elif openai_selected:
        openai_status = "SELECTED (INACTIVE - Cloud Disabled)"
    else:
        openai_status = f"NOT SELECTED (configured: {cfg_provider or 'none'})"

    try:
        import openai  # noqa: F401
        openai_sdk = "INSTALLED (openai)"
    except ImportError:
        openai_sdk = "MISSING (pip install openai)"

    click.echo("Provider:  openai (cloud)")
    click.echo(f"Global Auth:     {global_auth}")
    click.echo(f"Provider Status: {openai_status}")
    if openai_selected and cfg_model:
        click.echo(f"Active Model:    {cfg_model}")
    click.echo(f"API Key:         {openai_key_status} (OPENAI_API_KEY)")
    click.echo(f"SDK:             {openai_sdk}")
    click.echo("-" * 65)
    cap = build_system_capability_report(
        yok_cfg,
        local_only=True,
        ollama_connected=(ollama_status == "ONLINE"),
        installed_models=[],
        ollama_url_override=base_url,
        check_ollama=False,
    )
    click.echo(
        "Effective Policy: Local-only default (cloud prohibited in Studio and CLI "
        "without explicit --cloud-review / --mode hybrid)"
    )
    cloud_roles = [r for r in cap.roles if r.is_cloud]
    if cloud_roles:
        for cr in cloud_roles:
            click.echo(
                f"Cloud Role ({cr.role}): {cr.provider}/{cr.model} [{cr.cloud_policy}]"
            )
    else:
        click.echo("Cloud Roles:     none configured")
    click.echo(
        "Local Role Mapping: "
        + "; ".join(
            f"{g.model} -> {', '.join(g.roles)}" for g in cap.local_model_groups
        )
    )
    click.echo("=" * 65)


@models.command("test")
@click.option(
    "--provider",
    "-p",
    required=True,
    type=str,
    help="Provider identifier (ollama, gemini, openai).",
)
@click.option(
    "--model",
    "-m",
    required=True,
    type=str,
    help="Target model identifier.",
)
def models_test(provider: str, model: str) -> None:
    """Test connectivity and inference with a specified provider and model."""
    pid = provider.strip().lower()
    mid = model.strip()

    yok_cfg = load_or_create_config()
    registry = create_default_registry(config=yok_cfg)

    if not registry.has_provider(pid):
        registered = ", ".join(registry.list_providers())
        click.secho(
            f"Error: Unknown provider '{pid}'. Available: {registered}",
            fg="red",
            err=True,
        )
        sys.exit(1)

    prov = registry.get(pid)
    if prov.is_cloud:
        click.secho(
            f"[NOTICE] Sending test inference request to cloud provider '{pid}' "
            f"with model '{mid}'.",
            fg="yellow",
        )
        cloud_enabled = getattr(yok_cfg.models.cloud, "enabled", False)
        if not cloud_enabled:
            click.secho(
                "Error: Cloud inference is disabled (models.cloud.enabled = false). "
                "Enable it with 'yok config set models.cloud.enabled true' before testing.",
                fg="red",
                err=True,
            )
            sys.exit(1)

    prompt = "Respond with the single word 'OK'."
    click.echo(f"Sending minimal test prompt: {prompt!r}")

    req = ChatRequest(
        model=mid,
        messages=[ChatMessage(role=Role.USER, content=prompt)],
        provider=pid,
        max_tokens=16,
    )

    try:
        resp = ModelRouter(registry, config=yok_cfg).chat(req, allow_fallback=False)
        if not resp.content.strip() and not resp.has_tool_calls:
            click.secho(
                f"[FAILED] Test inference failed: Model returned empty response "
                f"(finish_reason='{resp.finish_reason}').",
                fg="red",
                err=True,
            )
            sys.exit(1)
        if resp.finish_reason == "length":
            click.secho(
                "[FAILED] Test inference failed: Model response was truncated due to token limit "
                "(finish_reason='length').",
                fg="red",
                err=True,
            )
            sys.exit(1)

        click.secho("[SUCCESS] Test inference completed.", fg="green")
        click.echo(f"Provider:      {resp.provider}")
        click.echo(f"Model:         {resp.model or mid}")
        click.echo(f"Response:      {resp.content.strip()!r}")
        if resp.latency_seconds is not None:
            click.echo(f"Latency:       {resp.latency_seconds:.3f}s")
        if resp.token_usage:
            tok = resp.token_usage
            click.echo(
                f"Token Usage:   prompt={tok.prompt_tokens}, "
                f"completion={tok.completion_tokens}, total={tok.total_tokens}"
            )
        if resp.finish_reason:
            click.echo(f"Finish Reason: {resp.finish_reason}")
    except LLMError as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)
    except Exception as exc:
        click.secho(f"Unexpected error: {exc}", fg="red", err=True)
        sys.exit(1)


@cli.group("agents", invoke_without_command=True)
@click.pass_context
def agents(ctx: click.Context) -> None:
    """Inspect and manage specialized agents in the Agentic Software Factory."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(agents_status)


@agents.command("list")
def agents_list() -> None:
    """List all registered BaseAgent classes and operational multi-model roles."""
    yok_cfg = load_or_create_config()
    ollama_connected, installed_models, ollama_error, ollama_url = _probe_ollama_via_cli(
        yok_cfg
    )
    cap = build_system_capability_report(
        yok_cfg,
        local_only=True,
        ollama_connected=ollama_connected,
        installed_models=installed_models,
        ollama_error=ollama_error,
        ollama_url_override=ollama_url,
    )

    click.echo("=" * 72)
    click.echo("YOK AI 2.0 Registered Specialized Agents")
    click.echo("=" * 72)
    click.echo(f"{'AGENT ID':<22} {'ROLE':<15} {'REGISTERED':<12} {'STATE':<13} {'ENABLED'}")
    click.echo("-" * 72)
    for agent in cap.registered_agents:
        reg_str = "Yes" if agent.registered_in_default_registry else "Standalone"
        enabled_str = "Yes" if agent.enabled else "No"
        click.echo(
            f"{agent.agent_id:<22} {agent.role:<15} {reg_str:<12} "
            f"{agent.state:<13} {enabled_str}"
        )

    click.echo("\n" + "=" * 72)
    click.echo("Operational Multi-Model & Configured Production Roles (Local-Only Policy)")
    click.echo("=" * 72)
    for r in cap.roles:
        readiness = format_readiness_label(r)
        flag_str = "Enabled" if r.config_enabled else "Disabled"
        avail_str = _availability_note(r, ollama_connected)
        click.echo(
            f"  - {r.role:<17} [{readiness}] "
            f"(Flag: {flag_str}; Model: {r.provider}/{r.model} [{avail_str}]; "
            f"Cloud: {r.cloud_policy}; Live: {r.live_state}; Via: {r.execution_mechanism})"
        )
    click.echo("=" * 72)


@agents.command("status")
def agents_status() -> None:
    """Display unified capability and readiness status of agents and pipeline roles."""
    yok_cfg = load_or_create_config()
    ollama_connected, installed_models, ollama_error, ollama_url = _probe_ollama_via_cli(
        yok_cfg
    )
    cap = build_system_capability_report(
        yok_cfg,
        local_only=True,
        ollama_connected=ollama_connected,
        installed_models=installed_models,
        ollama_error=ollama_error,
        ollama_url_override=ollama_url,
    )

    click.echo("=" * 72)
    click.echo("Agentic Software Factory Framework & Multi-Model Status")
    click.echo("=" * 72)
    registered_count = sum(1 for a in cap.registered_agents if a.registered_in_default_registry)
    standalone_count = sum(1 for a in cap.registered_agents if not a.registered_in_default_registry)
    click.echo(
        f"Implemented Agents Registered: {registered_count} "
        f"(+ {standalone_count} standalone BaseAgent class)"
    )
    for agent in cap.registered_agents:
        reg_label = (
            "registered" if agent.registered_in_default_registry else "standalone BaseAgent class"
        )
        click.echo(
            f"  * {agent.agent_id} [{agent.role}] - {reg_label}, "
            f"State: {agent.state}, Enabled: {agent.enabled}"
        )

    ollama_summary = (
        f"Connected ({len(installed_models)} local models at {ollama_url})"
        if ollama_connected
        else f"Offline/Unreachable ({ollama_error or ollama_url})"
    )
    click.echo(f"\nLocal Runtime (Ollama): {ollama_summary}")
    click.echo(
        f"Cloud Policy:           Local-only default (cloud prohibited; "
        f"global models.cloud.enabled={'true' if cap.global_cloud_enabled else 'false'})"
    )

    click.echo("\nMulti-Model & Configured Role Capabilities:")
    for r in cap.roles:
        readiness = format_readiness_label(r)
        avail_str = _availability_note(r, ollama_connected)
        click.echo(
            f"  - {r.role:<17}: {readiness:<36} "
            f"(Config flag: {r.config_enabled}, Model: {r.provider}/{r.model} "
            f"[{avail_str}; {r.cloud_policy}], Live: {r.live_state}, "
            f"Mechanism: {r.execution_mechanism})"
        )

    click.echo(
        f"\nDistinct Local Models ({cap.distinct_local_models_count}) -> Role Sharing:"
    )
    for grp in cap.local_model_groups:
        inst = (
            "installed"
            if grp.installed is True
            else "MISSING"
            if grp.installed is False
            else "unverified"
        )
        click.echo(
            f"  * {grp.provider}/{grp.model:<20} [{inst}] -> {', '.join(grp.roles)}"
        )

    click.echo(
        "\nNote: Configuration flags alone never mark unimplemented roles operational. "
        "Local-only CLI and Studio execution prohibit cloud inference; 'qa' is limited to "
        "optional --cloud-review --share-file and 'documentation' is configured only."
    )
    click.echo("=" * 72)


@agents.command("inspect")
@click.argument("agent_id", type=str)
def agents_inspect(agent_id: str) -> None:
    """Inspect configuration, capabilities, and permissions of an agent."""
    from yok_ai.multi_agent.specialists.requirements import RequirementsAgent

    reg = AgentRegistry()
    reg.register(DiagnosticTestAgent())
    reg.register(RequirementsAgent())

    aid = agent_id.strip().lower()
    if not reg.has_agent(aid):
        registered = ", ".join(reg.list_agents()) or "none"
        click.secho(
            f"Error: Agent '{aid}' not found. Registered agents: {registered}",
            fg="red",
            err=True,
        )
        sys.exit(1)

    agent = reg.get(aid)
    info = agent.inspect_info()

    click.echo("=" * 65)
    click.echo(f"Agent Inspection: {agent.name}")
    click.echo("=" * 65)
    click.echo(f"Agent ID:       {info['agent_id']}")
    click.echo(f"Name:           {info['name']}")
    click.echo(f"Role:           {info['role']}")
    click.echo(f"Description:    {info['description']}")
    click.echo(f"Capabilities:   {', '.join(info['capabilities'])}")
    click.echo(f"Lifecycle:      {info['state']}")
    click.echo(f"Enabled:        {info['enabled']}")
    click.echo(f"Timeout:        {info['timeout_seconds']}s")
    click.echo(f"Provider:       {info['provider_id']}")
    click.echo(f"Model:          {info['model_name']}")
    tools_str = ", ".join(info["allowed_tools"]) if info["allowed_tools"] else "None (read-only)"
    click.echo(f"Allowed Tools:  {tools_str}")
    click.echo("=" * 65)


@agents.command("test")
@click.option(
    "--provider",
    "-p",
    default="ollama",
    type=str,
    help="Inference provider identifier (e.g. ollama, gemini, openai).",
)
@click.option(
    "--model",
    "-m",
    default="qwen2.5:3b",
    type=str,
    help="Target LLM model identifier.",
)
def agents_test(provider: str, model: str) -> None:
    """Execute a structured end-to-end multi-agent framework diagnostic test."""
    pid = provider.strip().lower()
    mid = model.strip()

    click.echo("=" * 65)
    click.echo("YOK AI 2.0 Multi-Agent Framework Diagnostic Test")
    click.echo("=" * 65)

    yok_cfg = load_or_create_config()
    provider_registry = create_default_registry(config=yok_cfg)
    model_router = ModelRouter(provider_registry, config=yok_cfg)
    bus = MessageBus()
    agent_registry = AgentRegistry()

    # 1. Agent Registration
    click.echo("\n[Step 1/9] Agent Registration")
    diag_agent = DiagnosticTestAgent(
        router=model_router,
        message_bus=bus,
        provider_id=pid,
        model_name=mid,
    )
    agent_registry.register(diag_agent)
    click.echo(
        f"  * Registered diagnostic agent: '{diag_agent.agent_id}' "
        f"(role: {diag_agent.role})"
    )
    click.echo(f"  * Initial lifecycle state:     {diag_agent.state.value}")

    # 2. Task Creation
    click.echo("\n[Step 2/9] Task Creation")
    task = AgentTask(
        assigned_role=diag_agent.role,
        objective="Verify multi-agent communication and model router integration.",
        constraints=["Respond concisely in one sentence."],
    )
    click.echo(f"  * Task ID:       {task.task_id}")
    click.echo(f"  * Assigned Role: {task.assigned_role}")
    click.echo(f"  * Objective:     {task.objective}")

    # 3. Shared Context Creation
    click.echo("\n[Step 3/9] Shared Context Creation")
    context = AgentContext(
        user_request="Diagnostic verification of multi-agent core framework.",
    )
    context.add_requirement("Framework must support discrete task assignment.")
    context.add_requirement("Framework must support in-process message delivery.")
    click.echo(f"  * Run ID:        {context.run_id}")
    click.echo(f"  * Requirements:  {len(context.requirements)} loaded")

    # 4. Task Assignment & Lifecycle Transition
    click.echo("\n[Step 4/9] Task Assignment")
    diag_agent.transition_to(AgentLifecycleState.READY)
    click.echo(f"  * Agent transitioned to: {diag_agent.state.value}")
    bus.publish(
        AgentMessage(
            sender="orchestrator",
            recipient=diag_agent.agent_id,
            run_id=context.run_id,
            correlation_id=task.task_id,
            message_type=AgentMessageType.TASK_ASSIGNMENT,
            payload={
                "task_id": task.task_id,
                "objective": task.objective,
                "assigned_role": task.assigned_role,
            },
        )
    )
    click.echo(
        f"  * Published TASK_ASSIGNMENT: 'orchestrator' -> '{diag_agent.agent_id}' "
        f"(task: {task.task_id})"
    )

    # 5. Model Invocation & Execution
    click.echo(f"\n[Step 5/9] Model Invocation ({pid} / {mid})")
    click.echo("  * Dispatching task execution to DiagnosticTestAgent...")
    result = diag_agent.execute(task, context)

    # 6. Structured Result Validation & Telemetry
    click.echo("\n[Step 6/9] Structured Result Validation & Telemetry")
    click.echo(f"  * Result Status:       {result.status.value}")
    click.echo(f"  * Execution Time:      {result.execution_duration:.3f}s")
    click.echo(f"  * Provider / Model:    {result.provider} / {result.model}")

    token_budget = result.structured_output.get("effective_token_budget")
    if token_budget:
        click.echo(f"  * Token Budget:        {token_budget} tokens")

    finish_reason = result.structured_output.get("finish_reason")
    if finish_reason:
        click.echo(f"  * Finish Reason:       {finish_reason}")

    retries = result.structured_output.get("retry_count", 0)
    click.echo(f"  * Retry Count:         {retries}")

    val_res = result.structured_output.get("validation_result", "N/A")
    click.echo(f"  * Validation Result:   {val_res}")

    if result.token_usage:
        tok = result.token_usage
        usage_str = f"prompt={tok.prompt_tokens}, completion={tok.completion_tokens}"
        if tok.reasoning_tokens is not None:
            usage_str += f", reasoning={tok.reasoning_tokens}"
        usage_str += f", total={tok.total_tokens}"
        click.echo(f"  * Token Usage:         {usage_str}")

    click.echo(f"  * Status:              {result.structured_output.get('status', '')!r}")
    click.echo(f"  * Summary:             {result.structured_output.get('summary', '')!r}")

    # 7. Message Delivery Audit
    click.echo("\n[Step 7/9] In-Process Message Bus Audit")
    messages = bus.get_messages(run_id=context.run_id)
    click.echo(f"  * Messages Transmitted: {len(messages)}")
    for idx, msg in enumerate(messages, 1):
        corr_info = f" (corr: {msg.correlation_id})" if msg.correlation_id else ""
        click.echo(
            f"    {idx}. [{msg.message_type.value}] from '{msg.sender}' "
            f"to '{msg.recipient}'{corr_info}"
        )

    # 8. Lifecycle Transitions Audit
    click.echo("\n[Step 8/9] Lifecycle Transitions Audit")
    click.echo(f"  * Final Agent State:   {diag_agent.state.value}")
    if diag_agent.state != AgentLifecycleState.COMPLETED and result.is_success:
        click.secho("  * Warning: Agent state is not COMPLETED", fg="yellow")

    # 9. Final Task Result Verification
    click.echo("\n[Step 9/9] Final Result & Context Verification")
    assert task.task_id in context.task_results, "Task result must be recorded in context"
    click.echo(f"  * Task recorded in context: Yes (ID: {task.task_id})")

    if result.is_success:
        click.secho(
            "\n[SUCCESS] Diagnostic multi-agent verification completed successfully.",
            fg="green",
        )
        click.echo("=" * 65)
    else:
        click.secho(
            f"\n[FAILED] Diagnostic execution failed: {result.error}",
            fg="red",
            err=True,
        )
        click.echo("=" * 65)
        sys.exit(1)


@cli.command("ask")
@click.argument("prompt", type=str)
@click.option(
    "--model",
    "-m",
    default=None,
    type=str,
    help="Override LLM model name.",
)
@click.option(
    "--base-url",
    "-b",
    default=None,
    type=str,
    help="Override Ollama base URL.",
)
@click.option(
    "--workspace",
    "-w",
    default=None,
    type=click.Path(),
    help="Workspace directory context.",
)
def ask(prompt: str, model: str | None, base_url: str | None, workspace: str | None) -> None:
    """Send a prompt to the configured local model and print its response."""
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        click.secho("Error: Prompt cannot be empty.", fg="red", err=True)
        sys.exit(1)

    resolved_model, resolved_url = _resolve_effective_ask_defaults()
    config_kwargs: dict[str, Any] = {}
    if model is not None:
        config_kwargs["model"] = model
    elif resolved_model:
        config_kwargs["model"] = resolved_model
    if base_url is not None:
        config_kwargs["ollama_base_url"] = base_url
    elif resolved_url:
        config_kwargs["ollama_base_url"] = resolved_url
    if workspace is not None:
        config_kwargs["workspace"] = workspace

    try:
        config = AppConfig(**config_kwargs)
    except ValidationError as exc:
        click.secho(f"Error: {format_validation_error(exc)}", fg="red", err=True)
        sys.exit(1)

    client = OllamaClient(base_url=config.ollama_base_url, timeout=config.request_timeout)
    try:
        if not client.is_model_available(config.model):
            err_msg = (
                f"Error: Model '{config.model}' is not installed on Ollama server "
                f"({config.ollama_base_url}).\n"
                f"Run 'ollama pull {config.model}' to download it."
            )
            click.secho(err_msg, fg="red", err=True)
            sys.exit(1)

        request = ChatRequest(
            model=config.model,
            messages=[ChatMessage(role=Role.USER, content=cleaned_prompt)],
        )
        response = client.chat(request)
        click.echo(response.content)
    except LLMError as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)
    finally:
        client.close()


class CLIAuthorizationResult(tuple):
    """Backward-compatible tuple (is_approved, input_available) with .state attribute."""

    def __new__(cls, state: Any) -> "CLIAuthorizationResult":
        is_approved = (getattr(state, "value", state) == "AUTHORIZED")
        input_available = (getattr(state, "value", state) in ("AUTHORIZED", "OPERATOR_DENIED"))
        instance = super().__new__(cls, (is_approved, input_available))
        instance.state = state
        instance.is_approved = is_approved
        instance.input_available = input_available
        return instance

    def __eq__(self, other: Any) -> bool:
        if hasattr(self, "state") and hasattr(other, "value"):
            return self.state == other or getattr(self.state, "value", None) == other.value
        if hasattr(self, "state") and isinstance(other, str):
            return getattr(self.state, "value", str(self.state)) == other
        return super().__eq__(other)


def prompt_for_cli_authorization(
    command: str,
    workspace: Path,
    input_fn: Callable[[str], str] | None = None,
    execution_mode: str = "captured",
    stdin_payload: str | None = None,
) -> CLIAuthorizationResult:
    """Prompt human operator for authorization at the top-level CLI boundary.

    Returns:
        CLIAuthorizationResult unpackable as (is_approved, input_available)
        and comparable to AuthorizationState.
    """
    from yok_ai.tools.shell import AuthorizationState

    if input_fn is not None:
        try:
            banner_lines = [
                "",
                "[SECURITY APPROVAL REQUIRED]",
                f"Workspace: {workspace}",
                f"Command:   {command}",
                f"Mode:      {execution_mode}",
            ]
            if stdin_payload:
                preview = stdin_payload[:80].replace("\r", "").replace("\n", "\\n")
                if len(stdin_payload) > 80:
                    preview += "..."
                banner_lines.append(f"Stdin:     Supplied: '{preview}'")
            else:
                banner_lines.append("Stdin:     None")
            banner_lines.append("Authorize execution? [y/N]: ")
            prompt_str = "\n".join(banner_lines)

            ans = input_fn(prompt_str)
            cleaned = (ans or "").lstrip("\ufeff").strip().lower()
            if cleaned in ("y", "yes"):
                return CLIAuthorizationResult(AuthorizationState.AUTHORIZED)
            elif cleaned in ("n", "no"):
                return CLIAuthorizationResult(AuthorizationState.OPERATOR_DENIED)
            else:
                return CLIAuthorizationResult(AuthorizationState.INPUT_UNAVAILABLE)
        except (EOFError, KeyboardInterrupt):
            return CLIAuthorizationResult(AuthorizationState.INPUT_UNAVAILABLE)

    # 1. In StringIO test environments
    if isinstance(sys.stdin, io.StringIO):
        line = sys.stdin.readline()
        cleaned = (line or "").lstrip("\ufeff").strip().lower()
        if cleaned in ("y", "yes"):
            return CLIAuthorizationResult(AuthorizationState.AUTHORIZED)
        elif cleaned in ("n", "no"):
            return CLIAuthorizationResult(AuthorizationState.OPERATOR_DENIED)
        return CLIAuthorizationResult(AuthorizationState.INPUT_UNAVAILABLE)

    # 2. In piped/non-interactive streams (echo y | yok, type nul | yok, CI)
    if sys.stdin is not None and not (hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
        try:
            line = sys.stdin.readline()
            if not line:
                return CLIAuthorizationResult(AuthorizationState.INPUT_UNAVAILABLE)
            cleaned = line.lstrip("\ufeff").strip().lower()
            if cleaned in ("y", "yes"):
                return CLIAuthorizationResult(AuthorizationState.AUTHORIZED)
            elif cleaned in ("n", "no"):
                return CLIAuthorizationResult(AuthorizationState.OPERATOR_DENIED)
            return CLIAuthorizationResult(AuthorizationState.INPUT_UNAVAILABLE)
        except Exception:
            return CLIAuthorizationResult(AuthorizationState.INPUT_UNAVAILABLE)

    # 3. In real interactive terminal (sys.stdin.isatty() is True)
    if sys.stdin is not None and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
        if os.name == "nt":
            try:
                import msvcrt
                while msvcrt.kbhit():
                    msvcrt.getwch()
            except Exception:
                pass

        prompt_str = "Authorize execution? [y/N]: "
        try:
            line = input(prompt_str)
            cleaned = (line or "").lstrip("\ufeff").strip().lower()
            if cleaned in ("y", "yes"):
                return CLIAuthorizationResult(AuthorizationState.AUTHORIZED)
            elif cleaned in ("n", "no"):
                return CLIAuthorizationResult(AuthorizationState.OPERATOR_DENIED)
            else:
                return CLIAuthorizationResult(AuthorizationState.INPUT_UNAVAILABLE)
        except (EOFError, KeyboardInterrupt, click.exceptions.Abort):
            return CLIAuthorizationResult(AuthorizationState.INPUT_UNAVAILABLE)

    return CLIAuthorizationResult(AuthorizationState.INPUT_UNAVAILABLE)


@cli.group("config", invoke_without_command=True)
@click.pass_context
def config_group(ctx: click.Context) -> None:
    """Manage YOK AI persistent configuration."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(config_show)


@config_group.command("show", hidden=True)
def config_show() -> None:
    """Display current configuration in TOML format."""
    cfg = load_or_create_config()
    toml_str = dump_toml(cfg.model_dump())
    click.echo(toml_str.strip())


@config_group.command("list")
def config_list() -> None:
    """List all configuration values."""
    cfg = load_or_create_config()
    values = list_config_values(cfg)
    for k in sorted(values.keys()):
        val = values[k]
        val_str = "true" if val is True else ("false" if val is False else str(val))
        click.echo(f"{k} = {val_str}")


@config_group.command("get")
@click.argument("key")
def config_get(key: str) -> None:
    """Retrieve a configuration setting."""
    try:
        val = get_config_value(key)
        if isinstance(val, dict):
            def _echo_dict(d: dict[str, Any], prefix: str) -> None:
                for sub_k in sorted(d.keys()):
                    sub_v = d[sub_k]
                    full_k = f"{prefix}.{sub_k}"
                    if isinstance(sub_v, dict):
                        _echo_dict(sub_v, full_k)
                    else:
                        v_str = (
                            "true"
                            if sub_v is True
                            else ("false" if sub_v is False else str(sub_v))
                        )
                        click.echo(f"{full_k} = {v_str}")

            _echo_dict(val, key)
        elif isinstance(val, bool):
            click.echo("true" if val else "false")
        else:
            click.echo(str(val))
    except ValueError as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)


@config_group.command("set")
@click.argument("key")
@click.argument("value")
def config_set(key: str, value: str) -> None:
    """Update a configuration setting."""
    try:
        _, typed_val = set_config_value(key, value)
        v_str = (
            "true"
            if typed_val is True
            else ("false" if typed_val is False else str(typed_val))
        )
        click.secho(f"Set {key} = {v_str}", fg="green")
    except ValueError as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)


@config_group.command("set-role")
@click.argument("role")
@click.option("--provider", "-p", default=None, type=str, help="Target provider identifier.")
@click.option("--model", "-m", default=None, type=str, help="Target model identifier.")
def config_set_role(role: str, provider: str | None, model: str | None) -> None:
    """Atomically update provider and/or model for a production agent role."""
    try:
        _, updated_role = set_role_model(role, provider=provider, model=model)
        click.secho(
            f"Set models.roles.{role.strip().lower()} = "
            f"{updated_role.provider}/{updated_role.model}",
            fg="green",
        )
    except ValueError as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)


@config_group.command("reset")
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    default=False,
    help="Confirm reset without prompting.",
)
def config_reset(yes: bool) -> None:
    """Restore configuration defaults after confirmation."""
    if not yes:
        confirmed = click.confirm(
            "Are you sure you want to reset configuration to defaults?",
            default=False,
        )
        if not confirmed:
            click.echo("Configuration reset cancelled.")
            return

    reset_config()
    click.secho("Configuration reset to defaults.", fg="green")


@config_group.command("path")
def config_path() -> None:
    """Display the active configuration file path."""
    active_path = get_config_path()
    click.echo(str(active_path))


@cli.command("run")
@click.option("--multi-model", is_flag=True, help="Use guarded sequential role-model execution.")
@click.option("--local-only", is_flag=True,
    help="Forbid cloud inference (default for multi-model).")
@click.option("--cloud-review", is_flag=True,
    help="Authorize review of only named --share-file content.")
@click.option("--share-file", multiple=True,
    help="Exact workspace-relative source file to share with QA.")
@click.option("--four-model-acceptance", is_flag=True,
    help="Require the four configured MVP routes.")
@click.option("--quick", is_flag=True, help="Skip requirements and planning for simple tasks.")
@click.option("--ollama-think/--no-ollama-think", default=None)
@click.option("--keep-alive", default=None, help="Ollama residency duration, e.g. 5m or 0.")
@click.option("--execution-image", default="native", show_default=True)
@click.option("--approve-command", multiple=True,
              help="Exact native command approval; host-user execution is not sandboxed.")
@click.option("--approve-operation", multiple=True,
              help="Exact JSON array of operation and paths; repeat for each grant.")
@click.argument("task", type=str)
@click.option(
    "--workspace",
    "-w",
    default=None,
    type=click.Path(),
    help="Workspace directory for task execution (default: current workspace).",
)
@click.option(
    "--model",
    "-m",
    default=None,
    type=str,
    help="LLM model name to use for reasoning and tool calling (default: qwen2.5:3b).",
)
@click.option(
    "--max-steps",
    "-s",
    default=None,
    type=int,
    help="Maximum reasoning and execution steps (default: 30).",
)
@click.option(
    "--base-url",
    "-b",
    default=None,
    type=str,
    help="Ollama server base URL (default: http://127.0.0.1:11434).",
)
@click.option(
    "--auto-approve",
    "-y",
    is_flag=True,
    default=False,
    help="Automatically authorize safe test commands without prompting (test-only policy).",
)
@click.option(
    "--authorizer-policy",
    type=click.Choice(["interactive", "test-only", "allow-all"], case_sensitive=False),
    default=None,
    help="Command authorization policy: interactive, test-only, or allow-all.",
)
@click.option(
    "--diagnostics",
    "-d",
    is_flag=True,
    default=False,
    help="Display structured diagnostic logs for each step.",
)
@click.option(
    "--dual-model",
    is_flag=True,
    default=False,
    help="Enable dual-model routing (planner: qwen3:4b, coder: qwen2.5-coder:7b).",
)
@click.option(
    "--resume/--no-resume",
    "resume",
    default=True,
    help="Resume from previous checkpoint if available (default: True).",
)
@click.option(
    "--strict-verification",
    is_flag=True,
    default=False,
    help="Enable strict semantic verification and bounded semantic repair gating.",
)
def run(
    task: str,
    workspace: str | None,
    model: str | None,
    max_steps: int | None,
    base_url: str | None,
    auto_approve: bool,
    authorizer_policy: str | None = None,
    diagnostics: bool = False,
    dual_model: bool = False,
    resume: bool = True,
    multi_model: bool = False,
    local_only: bool = False,
    cloud_review: bool = False,
    share_file: tuple[str, ...] = (),
    four_model_acceptance: bool = False,
    quick: bool = False,
    ollama_think: bool | None = None,
    keep_alive: str | None = None,
    execution_image: str = "native",
    approve_operation: tuple[str, ...] = (),
    approve_command: tuple[str, ...] = (),
    strict_verification: bool = False,
) -> None:
    """Execute an autonomous software engineering task using ReAct agent."""
    if multi_model:
        import json

        from yok_ai.mvp_cli import run_command
        approve_operation = (*approve_operation, *(
            json.dumps([operation, command])
            for command in approve_command
            for operation in ("native_execution", "command")
        ))

        run_command(task, workspace, max_steps, model=model, dual_model=dual_model,
                    base_url=base_url, resume=resume, local_only=local_only,
                    cloud_review=cloud_review, share_files=share_file,
                    four_model_acceptance=four_model_acceptance, quick=quick,
                    think=ollama_think, keep_alive=keep_alive,
                    execution_image=execution_image, grants=approve_operation,
                    strict_verification=strict_verification)
        return
    if any((local_only, cloud_review, share_file, four_model_acceptance, quick,
            approve_operation, approve_command)):
        raise click.UsageError("These options require --multi-model")
    cleaned_task = task.strip()
    if not cleaned_task:
        click.secho("Error: Task prompt cannot be empty.", fg="red", err=True)
        sys.exit(1)

    try:
        yok_cfg = load_or_create_config()
    except Exception:
        yok_cfg = YokConfig()

    ws_path = Path(workspace).resolve() if workspace else Path.cwd().resolve()
    ws_path.mkdir(parents=True, exist_ok=True)

    dual_model = dual_model or (yok_cfg.execution.default_mode == "dual")
    auto_approve = auto_approve or yok_cfg.execution.auto_approve

    if dual_model:
        planner_model = yok_cfg.models.planner
        coder_model = model.strip() if model else yok_cfg.models.coder
    else:
        planner_model = None
        coder_model = model.strip() if model else "qwen2.5:3b"

    step_budget = max_steps if max_steps is not None else yok_cfg.execution.max_steps
    ollama_url = base_url.strip() if base_url else "http://127.0.0.1:11434"

    from yok_ai.agent.controller import ReActAgent
    from yok_ai.agent.state import AgentState
    from yok_ai.llm.exceptions import LLMError
    from yok_ai.llm.ollama import OllamaClient
    from yok_ai.tools.registry import create_default_registry
    from yok_ai.tools.shell import (
        AllowAllAuthorizer,
        AuthorizationState,
        CLIAuthorizationBroker,
        InteractiveAuthorizer,
        SafeTestCommandAuthorizer,
        ScopedCommandAuthorizer,
    )

    if authorizer_policy == "allow-all":
        authorizer = AllowAllAuthorizer()
    elif authorizer_policy == "test-only" or auto_approve:
        authorizer = SafeTestCommandAuthorizer()
    else:
        broker = CLIAuthorizationBroker()
        authorizer = InteractiveAuthorizer(broker=broker)

    registry = create_default_registry(authorizer=authorizer)

    client = OllamaClient(base_url=ollama_url, timeout=300.0)
    try:
        if dual_model and planner_model:
            if not client.is_model_available(planner_model):
                err_msg = (
                    f"Error: Planner model '{planner_model}' is not installed on Ollama server "
                    f"({ollama_url}).\n"
                    f"Run 'ollama pull {planner_model}' to download it."
                )
                click.secho(err_msg, fg="red", err=True)
                sys.exit(1)

            if not client.is_model_available(coder_model):
                err_msg = (
                    f"Error: Coder model '{coder_model}' is not installed on Ollama server "
                    f"({ollama_url}).\n"
                    f"Run 'ollama pull {coder_model}' to download it."
                )
                click.secho(err_msg, fg="red", err=True)
                sys.exit(1)
        else:
            if not client.is_model_available(coder_model):
                err_msg = (
                    f"Error: Model '{coder_model}' is not installed on Ollama server "
                    f"({ollama_url}).\n"
                    f"Run 'ollama pull {coder_model}' to download it."
                )
                click.secho(err_msg, fg="red", err=True)
                sys.exit(1)

        def cli_observer(state: AgentState, data: dict[str, Any]) -> None:
            if state == AgentState.THINKING:
                step_val = data.get("step", "?")
                max_val = data.get("max_steps", "?")
                if data.get("action") == "planning":
                    click.secho(
                        f"[PLANNING] Generating task plan with "
                        f"{data.get('model', planner_model)}...",
                        fg="cyan",
                        bold=True,
                    )
                elif data.get("action") == "resuming":
                    v_files = ", ".join(data.get("verified_files", []))
                    click.secho(
                        f"[RECOVERY] Resuming execution from checkpoint ({v_files})...",
                        fg="yellow",
                        bold=True,
                    )
                else:
                    click.secho(f"\n[Step {step_val}/{max_val}] Thinking...", fg="cyan", bold=True)
                if diagnostics and "diagnostic" in data:
                    diag = data["diagnostic"]
                    tokens = diag.token_usage
                    tok_str = (
                        f"in={tokens.get('prompt_eval_count', '?')}, "
                        f"out={tokens.get('eval_count', '?')}"
                    )
                    click.secho(
                        f"  [Diagnostic] Type: {diag.response_type} | Tokens: {tok_str}\n"
                        f"  Recovery: {diag.recovery_counters} | "
                        f"Followed: {diag.model_followed_instruction}",
                        fg="blue",
                    )
            elif state == AgentState.EXECUTING:
                tool = data.get("tool")
                if tool:
                    if tool == "run_shell_command":
                        cmd = data.get("arguments", {}).get("command", "")
                        click.secho(f"  [EXECUTION] {cmd}", fg="yellow")
                    else:
                        args_str = str(data.get("arguments", {}))
                        click.secho(f"  [EXECUTION] {tool} with args: {args_str}", fg="yellow")
            elif state == AgentState.OBSERVING:
                tool = data.get("tool")
                success = data.get("success", False)
                if tool:
                    if success:
                        out = str(data.get("output", "")).strip().replace("\n", " ")[:80]
                        click.secho(f"  [RESULT] [{tool}] Success: {out}", fg="green")
                    else:
                        err = str(data.get("error", "Failed"))
                        if "Authorization Required:" in err or data.get("authorization_required"):
                            click.secho(
                                f"  [PAUSED] [{tool}] Authorization Required (handing off to CLI)",
                                fg="yellow",
                            )
                        else:
                            click.secho(f"  [ERROR] [{tool}] Failed: {err}", fg="red")
                if "recovery" in data:
                    rec_msg = str(data["recovery"]).strip().splitlines()[0][:90]
                    click.secho(f"  [RECOVERY] {rec_msg}", fg="yellow", bold=True)
                if "diagnosis" in data:
                    click.secho(f"  [DIAGNOSIS] {data['diagnosis']}", fg="yellow")
            elif state == AgentState.VERIFYING:
                click.secho(
                    "  [VERIFICATION] Verifying deliverables and test evidence...",
                    fg="magenta",
                )
                if diagnostics and data.get("content"):
                    snippet = str(data["content"]).strip().replace("\n", " ")[:200]
                    click.secho(f"  [Text Content]: {snippet}...", fg="magenta")

        click.echo("=" * 60)
        click.secho("YOK AI 2.0 Autonomous Agent", fg="cyan", bold=True)
        click.echo(f"Workspace:   {ws_path}")
        if dual_model:
            click.echo(f"Planner:     {planner_model}")
            click.echo(f"Coder:       {coder_model}")
        else:
            click.echo(f"Model:       {coder_model}")
        click.echo(f"Max Steps:   {step_budget}")
        click.echo(f"Auto-Approve:{auto_approve}")
        click.echo(f"Task:        {cleaned_task}")
        click.echo("=" * 60)

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=ws_path,
            model=coder_model,
            enable_planning=dual_model,
            planner_model=planner_model or "qwen3:4b",
            coder_model=coder_model,
            max_steps=step_budget,
            authorizer=authorizer,
            observer=cli_observer,
        )

        result = agent.run(cleaned_task, resume=resume)

        # Phase 2 & 3: Top-level CLI authorization handoff loop
        while (
            result.final_state == AgentState.BLOCKED
            and result.evidence.authorization_blocked
            and result.evidence.pending_execution_command
        ):
            pending_cmd = result.evidence.pending_execution_command
            pending_mode = getattr(result.evidence, "pending_execution_mode", "captured")
            pending_stdin = getattr(result.evidence, "pending_stdin_payload", None)

            # If not auto-approve and policy requires interactive confirmation
            if not auto_approve and authorizer_policy not in ("test-only", "allow-all"):
                click.echo("")
                click.secho("[SECURITY APPROVAL REQUIRED]", fg="yellow", bold=True)
                click.echo(f"Workspace: {ws_path}")
                click.echo(f"Command:   {pending_cmd}")
                click.echo(f"Mode:      {pending_mode}")
                if pending_stdin:
                    preview = pending_stdin[:80].replace("\r", "").replace("\n", "\\n")
                    if len(pending_stdin) > 80:
                        preview += "..."
                    click.echo(f"Stdin:     Supplied ({len(pending_stdin)} chars): '{preview}'")
                else:
                    click.echo("Stdin:     None")

                auth_res = prompt_for_cli_authorization(
                    command=pending_cmd,
                    workspace=ws_path,
                    execution_mode=pending_mode,
                    stdin_payload=pending_stdin,
                )

                if auth_res.state == AuthorizationState.AUTHORIZED:
                    click.secho(
                        "\n[SECURITY] Execution approved by operator. Executing command...",
                        fg="green",
                        bold=True,
                    )
                    scoped_auth = ScopedCommandAuthorizer(
                        command=pending_cmd,
                        workspace=ws_path,
                        execution_mode=pending_mode,
                        stdin_payload=pending_stdin,
                    )
                    from yok_ai.agent.results import ToolExecutionRecord
                    from yok_ai.tools.base import ToolContext
                    from yok_ai.tools.shell import RunShellCommandTool

                    cmd_res = None
                    try:
                        shell_tool = RunShellCommandTool(authorizer=scoped_auth)
                        cmd_res = shell_tool.execute(
                            arguments={
                                "command": pending_cmd,
                                "execution_mode": pending_mode,
                                "stdin_data": pending_stdin,
                            },
                            context=ToolContext(workspace=ws_path),
                        )
                    except Exception as exc:
                        click.secho(
                            f"\n[ERROR] Command execution failed: {exc}",
                            fg="red",
                            err=True,
                        )
                        result.evidence.execution_status = "FAILED"
                        result.evidence.verification_status = "FAILED"
                        result.final_state = AgentState.BLOCKED
                        result.final_message = (
                            f"Command execution failed with internal error: {exc}"
                        )

                    if cmd_res is not None:
                        if cmd_res.output:
                            click.echo(cmd_res.output)
                        if cmd_res.error:
                            click.secho(cmd_res.error, fg="red", err=True)

                        result.tool_history.append(
                            ToolExecutionRecord(
                                step=result.step_count,
                                tool_name="run_shell_command",
                                arguments={"command": pending_cmd},
                                success=cmd_res.success,
                                output_summary=(cmd_res.output or "")[:500],
                                error=cmd_res.error,
                                duration_seconds=float(
                                    cmd_res.metadata.get("duration_seconds", 0.0)
                                ),
                            )
                        )

                        result.evidence.authorization_blocked = False
                        result.evidence.authorization_source = "operator"
                        result.evidence.pending_execution_command = None
                        if pending_cmd not in result.evidence.execution_commands_run:
                            result.evidence.execution_commands_run.append(pending_cmd)

                        exit_code = cmd_res.metadata.get("exit_code", 0 if cmd_res.success else 1)
                        result.evidence.execution_exit_code = exit_code

                        if "pytest" in pending_cmd or "unittest" in pending_cmd:
                            if pending_cmd not in result.evidence.test_commands_run:
                                result.evidence.test_commands_run.append(pending_cmd)
                            result.evidence.tests_passed = cmd_res.success
                            result.evidence.test_exit_code = exit_code
                            result.evidence.test_output_summary = (cmd_res.output or "")[:1500]

                        if cmd_res.success:
                            result.evidence.execution_status = "PASSED"
                            if pending_mode == "interactive":
                                click.echo("")
                                click.secho(
                                    "[AUTOMATED VERIFICATION] Running independent behavioral "
                                    "checks in captured mode...",
                                    fg="cyan",
                                    bold=True,
                                )
                            from yok_ai.agent.controller import verify_requirement_coverage

                            cov_status, unverified = verify_requirement_coverage(
                                cleaned_task, ws_path, result.evidence
                            )
                            result.evidence.unverified_requirements = unverified

                            from yok_ai.agent.checkpoint import CheckpointManager

                            loaded_ckpt = CheckpointManager.load_checkpoint(ws_path, cleaned_task)
                            remaining_work = []
                            if loaded_ckpt and loaded_ckpt.pending_requirements:
                                remaining_work = [
                                    r
                                    for r in loaded_ckpt.pending_requirements
                                    if not r.startswith("Execute pending command:")
                                ]

                            if cov_status == "FULL" and not unverified and not remaining_work:
                                result.evidence.verification_status = "VERIFIED"
                                result.final_state = AgentState.COMPLETED
                                result.final_message = (
                                    f"Command '{pending_cmd}' executed successfully and verified."
                                )
                                CheckpointManager.clear_checkpoint(ws_path)
                                break
                            else:
                                from yok_ai.agent.checkpoint import (
                                    CheckpointManager,
                                    TaskCheckpoint,
                                )

                                ckpt_to_save = TaskCheckpoint(
                                    task=cleaned_task,
                                    plan=result.plan,
                                    step_count=result.step_count,
                                    max_steps=step_budget,
                                    verified_artifacts=(
                                        list(result.evidence.verified_file_hashes.keys())
                                        if result.evidence.verified_file_hashes
                                        else []
                                    ),
                                    pending_requirements=unverified or remaining_work,
                                    is_resumable=True,
                                    blocker_reason=(
                                        f"Continued execution after command '{pending_cmd}'"
                                    ),
                                )
                                CheckpointManager.save_checkpoint(ws_path, ckpt_to_save)
                                resumed_registry = create_default_registry(authorizer=authorizer)
                                resumed_agent = ReActAgent(
                                    client=client,
                                    registry=resumed_registry,
                                    workspace=ws_path,
                                    model=coder_model,
                                    enable_planning=dual_model,
                                    planner_model=planner_model or "qwen3:4b",
                                    coder_model=coder_model,
                                    max_steps=step_budget,
                                    authorizer=authorizer,
                                    observer=cli_observer,
                                )
                                result = resumed_agent.run(cleaned_task, resume=True)
                        else:
                            from yok_ai.agent.failure import FailureCategory, classify_failure

                            fail_rec = classify_failure(
                                source="tool:run_shell_command",
                                command=pending_cmd,
                                output=cmd_res.output or "",
                                error=cmd_res.error or "",
                                exit_code=exit_code,
                            )
                            if fail_rec.category == FailureCategory.MISSING_STDIN:
                                click.secho(
                                    "\n[RECOVERY] Command requested interactive standard input "
                                    "(MISSING_STDIN).",
                                    fg="yellow",
                                    bold=True,
                                )
                                click.secho(
                                    "Preserving valid source code and running automated "
                                    "behavioral verification...",
                                    fg="cyan",
                                )
                                from yok_ai.agent.general_verifier import (
                                    evaluate_general_python_deliverable,
                                    extract_general_acceptance_cases,
                                )

                                gen_cases = extract_general_acceptance_cases(cleaned_task)
                                if gen_cases:
                                    gen_res = evaluate_general_python_deliverable(
                                        cleaned_task, ws_path, result.evidence
                                    )
                                    scorecard = {
                                        "all_passed": gen_res["all_passed"],
                                        "passed_count": len(gen_res["passed_checks"]),
                                        "total_count": gen_res["cases_evaluated"],
                                        "checks": [
                                            {"name": c, "passed": True}
                                            for c in gen_res["passed_checks"]
                                        ],
                                        "failed_checks": gen_res["failed_checks"],
                                    }
                                elif (
                                    "user_details" in cleaned_task.lower()
                                    or "user details" in cleaned_task.lower()
                                    or (ws_path / "user_details.py").is_file()
                                ):
                                    from yok_ai.agent.interactive import (
                                        evaluate_user_details_deliverable,
                                    )

                                    scorecard = (
                                        evaluate_user_details_deliverable(
                                            ws_path
                                        )
                                    )
                                elif (
                                    "interest_calculator" in cleaned_task.lower()
                                    or (
                                        "interest" in cleaned_task.lower()
                                        and "calculator" in cleaned_task.lower()
                                    )
                                    or (ws_path / "interest_calculator.py").is_file()
                                ):
                                    from yok_ai.agent.interactive import (
                                        evaluate_interest_calculator_deliverable,
                                    )

                                    scorecard = (
                                        evaluate_interest_calculator_deliverable(
                                            ws_path
                                        )
                                    )
                                elif (
                                    "bmi" in cleaned_task.lower()
                                    or (ws_path / "bmi.py").is_file()
                                ):
                                    from yok_ai.agent.interactive import (
                                        evaluate_bmi_deliverable,
                                    )

                                    scorecard = evaluate_bmi_deliverable(ws_path)
                                elif (
                                    "height_estimator" in cleaned_task.lower()
                                    or "estimate_height" in cleaned_task.lower()
                                    or (ws_path / "height_estimator.py").is_file()
                                ):
                                    from yok_ai.agent.interactive import (
                                        evaluate_height_estimator_deliverable,
                                    )

                                    scorecard = evaluate_height_estimator_deliverable(
                                        ws_path
                                    )
                                elif (
                                    "converter" in cleaned_task.lower()
                                    or "temperature" in cleaned_task.lower()
                                    or (ws_path / "converter.py").is_file()
                                ):
                                    from yok_ai.agent.interactive import (
                                        evaluate_temperature_converter_deliverable,
                                    )

                                    scorecard = evaluate_temperature_converter_deliverable(
                                        ws_path
                                    )
                                elif (
                                    "grade_calculator" in cleaned_task.lower()
                                    or (
                                        "grade" in cleaned_task.lower()
                                        and "calculator" in cleaned_task.lower()
                                    )
                                    or (ws_path / "grade_calculator.py").is_file()
                                ):
                                    from yok_ai.agent.interactive import (
                                        evaluate_student_grade_calculator_deliverable,
                                    )

                                    scorecard = (
                                        evaluate_student_grade_calculator_deliverable(
                                            ws_path
                                        )
                                    )
                                elif (ws_path / "calculator.py").is_file() and not any(
                                    kw in cleaned_task.lower()
                                    for kw in ("electricity", "bill", "bmi", "grade", "tax", "tip")
                                ):
                                    from yok_ai.agent.interactive import (
                                        evaluate_calculator_deliverable,
                                    )

                                    scorecard = evaluate_calculator_deliverable(ws_path)
                                else:
                                    scorecard = {
                                        "all_passed": False,
                                        "passed_count": 0,
                                        "total_count": 0,
                                        "checks": [],
                                        "failed_checks": [
                                            "No automated behavioral verifier matched deliverable"
                                        ],
                                    }

                                if scorecard.get("all_passed"):
                                    click.secho(
                                        f"\n[VERIFIED] All {scorecard.get('passed_count', 0)} "
                                        "behavioral checks passed!",
                                        fg="green",
                                        bold=True,
                                    )
                                    result.evidence.behavioral_checks = scorecard.get(
                                        "checks", []
                                    )
                                    result.evidence.execution_status = "PASSED"
                                    result.evidence.verification_status = "VERIFIED"
                                    result.final_state = AgentState.COMPLETED
                                    result.final_message = (
                                        f"Command '{pending_cmd}' verified via automated "
                                        "behavioral checks."
                                    )
                                    from yok_ai.agent.checkpoint import CheckpointManager

                                    CheckpointManager.clear_checkpoint(ws_path)
                                    break
                                else:
                                    from yok_ai.agent.checkpoint import (
                                        CheckpointManager,
                                        TaskCheckpoint,
                                    )

                                    ckpt_to_save = TaskCheckpoint(
                                        task=cleaned_task,
                                        plan=result.plan,
                                        step_count=result.step_count,
                                        max_steps=step_budget,
                                        verified_artifacts=(
                                        list(result.evidence.verified_file_hashes.keys())
                                        if result.evidence.verified_file_hashes
                                        else []
                                    ),
                                        pending_requirements=scorecard.get("failed_checks", []),
                                        is_resumable=True,
                                        blocker_reason="Behavioral verification incomplete",
                                    )
                                    CheckpointManager.save_checkpoint(ws_path, ckpt_to_save)
                                    resumed_registry = create_default_registry(
                                        authorizer=authorizer
                                    )
                                    resumed_agent = ReActAgent(
                                        client=client,
                                        registry=resumed_registry,
                                        workspace=ws_path,
                                        model=coder_model,
                                        enable_planning=dual_model,
                                        planner_model=planner_model or "qwen3:4b",
                                        coder_model=coder_model,
                                        max_steps=step_budget,
                                        authorizer=authorizer,
                                        observer=cli_observer,
                                    )
                                    result = resumed_agent.run(cleaned_task, resume=True)
                            else:
                                result.evidence.execution_status = "FAILED"
                                result.evidence.verification_status = "FAILED"
                                result.final_state = AgentState.FAILED
                                result.final_message = (
                                    f"Command '{pending_cmd}' failed with exit code {exit_code}."
                                )
                                break
                elif auth_res.state == AuthorizationState.OPERATOR_DENIED:
                    click.secho(
                        "\n[SECURITY] Execution explicitly denied by operator.",
                        fg="yellow",
                        bold=True,
                    )
                    click.secho(
                        "Workflow safely halted as BLOCKED (RESUMABLE). Files preserved.",
                        fg="yellow",
                    )
                    result.evidence.authorization_blocked = True
                    result.evidence.authorization_source = "operator"
                    result.evidence.execution_status = "OPERATOR_DENIED"
                    result.evidence.verification_status = "OPERATOR_DENIED"
                    result.final_state = AgentState.BLOCKED
                    result.final_message = (
                        f"Execution of '{pending_cmd}' was explicitly denied by operator."
                    )
                    break
                else:  # AuthorizationState.INPUT_UNAVAILABLE
                    click.secho(
                        "\n[SECURITY] Status: INPUT_UNAVAILABLE (no explicit response received).",
                        fg="yellow",
                    )
                    click.secho(
                        "Execution safely paused awaiting authorization. Checkpoint preserved.",
                        fg="yellow",
                    )
                    click.echo("To resume interactively:")
                    click.echo(f'  yok run --workspace "{ws_path}" --resume')
                    click.echo("To authorize safe test commands non-interactively:")
                    click.echo(f'  yok run --workspace "{ws_path}" --auto-approve')
                    result.evidence.authorization_blocked = True
                    result.evidence.authorization_source = "none"
                    result.evidence.execution_status = "INPUT_UNAVAILABLE"
                    result.evidence.verification_status = "INPUT_UNAVAILABLE"
                    result.final_state = AgentState.BLOCKED
                    result.final_message = (
                        f"Shell execution authorization required for '{pending_cmd}', "
                        "but interactive terminal input is unavailable in the current session."
                    )
                    break
            else:
                break

        if (
            result.final_state == AgentState.BLOCKED
            and result.evidence.authorization_blocked
            and result.evidence.pending_execution_command
        ):
            from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint

            ckpt_blocked = TaskCheckpoint(
                task=cleaned_task,
                plan=result.plan,
                step_count=result.step_count,
                max_steps=step_budget,
                verified_artifacts=(
                    list(result.evidence.verified_file_hashes.keys())
                    if result.evidence.verified_file_hashes
                    else []
                ),
                pending_requirements=(
                    result.evidence.unverified_requirements
                    or [f"Authorize execution: {result.evidence.pending_execution_command}"]
                ),
                is_resumable=True,
                pending_command=result.evidence.pending_execution_command,
                pending_execution_mode=getattr(
                    result.evidence, "pending_execution_mode", "captured"
                ),
                pending_stdin_payload=getattr(
                    result.evidence, "pending_stdin_payload", None
                ),
                authorization_blocked=True,
                blocker_reason=(
                    f"Authorization required for '{result.evidence.pending_execution_command}'"
                ),
            )
            CheckpointManager.save_checkpoint(ws_path, ckpt_blocked)

        click.echo("\n" + "=" * 60)
        click.secho("TASK EXECUTION SUMMARY", fg="cyan", bold=True)
        click.echo("=" * 60)

        is_completed = result.final_state in (AgentState.COMPLETED, AgentState.STOPPED)
        state_color = "green" if result.is_success else "yellow" if is_completed else "red"
        status_label = f"Final State:         {result.outcome_label}"
        click.secho(f"[STATUS] {result.outcome_label}", fg=state_color, bold=True)
        click.secho(status_label, fg=state_color, bold=True)
        click.echo(f"Steps Executed:      {result.step_count}/{result.max_steps}")

        if result.evidence.files_created:
            created_str = ", ".join(sorted(result.evidence.files_created))
            click.secho(f"Files Created:       {created_str}", fg="green")
        if result.evidence.files_restored:
            restored_str = ", ".join(sorted(result.evidence.files_restored))
            click.secho(f"Files Restored:      {restored_str}", fg="cyan")
        if result.evidence.files_modified:
            mod_str = ", ".join(sorted(result.evidence.files_modified))
            click.secho(f"Files Modified:      {mod_str}", fg="yellow")
        if result.evidence.pre_existing_files:
            pre_str = ", ".join(sorted(result.evidence.pre_existing_files))
            click.echo(f"Pre-existing Files:  {pre_str}")

        if result.evidence.pending_execution_command:
            click.secho(
                f"Pending Command:     {result.evidence.pending_execution_command} "
                "(Authorization Required)",
                fg="yellow",
                bold=True,
            )

        if result.final_state == AgentState.BLOCKED:
            click.echo("")
            click.secho(
                "[RESUME INSTRUCTION] Task is BLOCKED (RESUMABLE).",
                fg="yellow",
                bold=True,
            )
            click.echo("To authorize the pending command and resume execution, run:")
            click.secho(f'  yok run --workspace "{ws_path}" --resume', fg="cyan", bold=True)

        if result.evidence.execution_commands_run:
            exec_cmds = ", ".join(result.evidence.execution_commands_run)
            exec_status = result.evidence.execution_status
            exec_col = "green" if exec_status == "PASSED" else "red"
            click.secho(f"Execution:           {exec_status} ({exec_cmds})", fg=exec_col)

        if result.evidence.test_commands_run:
            cmd_str = ", ".join(result.evidence.test_commands_run)
            test_status = "PASSED" if result.evidence.tests_passed else "FAILED"
            test_col = "green" if result.evidence.tests_passed else "red"
            click.secho(f"Tests:               {test_status} ({cmd_str})", fg=test_col)
        else:
            click.secho("Tests:               NOT RUN", fg="yellow")

        if result.final_message:
            click.echo("\nAgent Response:")
            click.echo(result.final_message)

        if diagnostics and result.step_diagnostics:
            click.echo("\n" + "-" * 60)
            click.secho("STRUCTURED STEP DIAGNOSTICS", fg="blue", bold=True)
            click.echo("-" * 60)
            for d in result.step_diagnostics:
                calls = [c["name"] for c in d.tool_calls]
                followed_str = str(d.model_followed_instruction)
                click.echo(
                    f"Step {d.step:02d} | Model: {d.model} | Type: {d.response_type:<10} | "
                    f"Tools: {calls} | Injected: {d.controller_injected_instruction} | "
                    f"Followed: {followed_str}"
                )

        click.echo("=" * 60)

        if result.is_success or result.final_state == AgentState.COMPLETED:
            sys.exit(0)
        else:
            sys.exit(1)
    except LLMError as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)
    finally:
        client.close()


cli.add_command(orchestration_group)

if __name__ == "__main__":
    cli()
