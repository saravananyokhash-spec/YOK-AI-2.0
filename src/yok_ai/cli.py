"""Command-line interface for YOK AI 2.0.

Provides 'yok' CLI commands using Click.
"""

import sys
from pathlib import Path
from typing import Any

import click
from pydantic import ValidationError

from yok_ai import __version__
from yok_ai.config import AppConfig
from yok_ai.llm import ChatMessage, ChatRequest, LLMError, OllamaClient, Role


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

    click.echo(f"Application:         YOK AI v{__version__}")
    click.echo(f"Model:               {config.model}")
    click.echo(f"Ollama Base URL:     {config.ollama_base_url}")
    click.echo(f"Workspace Directory: {config.workspace}")
    click.echo(f"Max Agent Steps:     {config.max_steps}")
    click.echo(f"Request Timeout:     {config.request_timeout}s")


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
        app_cfg = (
            AppConfig(workspace=ws_path) if ws_path.exists() and ws_path.is_dir() else AppConfig()
        )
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


@cli.command("models")
@click.option(
    "--base-url",
    "-b",
    default=None,
    type=str,
    help="Ollama server base URL (e.g. http://127.0.0.1:11434).",
)
def models(base_url: str | None) -> None:
    """Display locally installed Ollama models."""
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

    click.echo(f"Installed Ollama models ({config.ollama_base_url}):")
    click.echo(f"{'NAME':<28} {'SIZE':<12} {'MODIFIED'}")
    click.echo("-" * 65)
    for m in available:
        size_str = format_size(m.size)
        mod_str = m.modified_at[:19] if m.modified_at else "Unknown"
        click.echo(f"{m.name:<28} {size_str:<12} {mod_str}")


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

    config_kwargs = {}
    if model is not None:
        config_kwargs["model"] = model
    if base_url is not None:
        config_kwargs["ollama_base_url"] = base_url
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


@cli.command("run")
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
) -> None:
    """Execute an autonomous software engineering task using ReAct agent."""
    cleaned_task = task.strip()
    if not cleaned_task:
        click.secho("Error: Task prompt cannot be empty.", fg="red", err=True)
        sys.exit(1)

    ws_path = Path(workspace).resolve() if workspace else Path.cwd().resolve()
    ws_path.mkdir(parents=True, exist_ok=True)

    if dual_model:
        app_cfg = AppConfig()
        planner_model = app_cfg.planner_model
        coder_model = model.strip() if model else app_cfg.coder_model
    else:
        planner_model = None
        coder_model = model.strip() if model else "qwen2.5:3b"

    step_budget = max_steps if max_steps is not None else 30
    ollama_url = base_url.strip() if base_url else "http://127.0.0.1:11434"

    from yok_ai.agent.controller import ReActAgent
    from yok_ai.agent.state import AgentState
    from yok_ai.llm.exceptions import LLMError
    from yok_ai.llm.ollama import OllamaClient
    from yok_ai.tools.registry import create_default_registry
    from yok_ai.tools.shell import (
        AllowAllAuthorizer,
        InteractiveAuthorizer,
        SafeTestCommandAuthorizer,
    )

    if authorizer_policy == "allow-all":
        authorizer = AllowAllAuthorizer()
    elif authorizer_policy == "test-only" or auto_approve:
        authorizer = SafeTestCommandAuthorizer()
    else:
        authorizer = InteractiveAuthorizer()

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
                    args_str = str(data.get("arguments", {}))
                    click.secho(f"  -> Tool Call: {tool} with args: {args_str}", fg="yellow")
            elif state == AgentState.OBSERVING:
                tool = data.get("tool")
                success = data.get("success", False)
                if success:
                    click.secho(f"  <- Result [{tool}]: Success", fg="green")
                else:
                    err = data.get("error", "Failed")
                    click.secho(f"  <- Result [{tool}]: Failed ({err})", fg="red")
            elif state == AgentState.VERIFYING:
                click.secho("  [Verifying deliverables and test evidence...]", fg="magenta")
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

        result = agent.run(cleaned_task)

        click.echo("\n" + "=" * 60)
        click.secho("TASK EXECUTION SUMMARY", fg="cyan", bold=True)
        click.echo("=" * 60)

        is_completed = result.final_state in (AgentState.COMPLETED, AgentState.STOPPED)
        state_color = "green" if result.is_success else "yellow" if is_completed else "red"
        status_label = (
            f"Final State:         {result.final_state} ({result.evidence.verification_status})"
        )
        click.secho(status_label, fg=state_color, bold=True)
        click.echo(f"Steps Executed:      {result.step_count}/{result.max_steps}")

        if result.evidence.files_created:
            created_str = ", ".join(sorted(result.evidence.files_created))
            click.secho(f"Files Created:       {created_str}", fg="green")
        if result.evidence.files_modified:
            mod_str = ", ".join(sorted(result.evidence.files_modified))
            click.secho(f"Files Modified:      {mod_str}", fg="yellow")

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


if __name__ == "__main__":
    cli()
