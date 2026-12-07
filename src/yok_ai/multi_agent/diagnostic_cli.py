"""Click CLI group 'yok orchestration' and terminal telemetry formatter (Phase 3.6)."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import click

from yok_ai.config import load_or_create_config
from yok_ai.llm.exceptions import (
    CloudInferenceNotPermittedError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    sanitize_secret,
)
from yok_ai.llm.registry import ModelRouter, create_default_registry
from yok_ai.multi_agent.checkpoint_store import AtomicCheckpointStore
from yok_ai.multi_agent.diagnostic_workflows import (
    DIAGNOSTIC_MAX_CLOUD_REQUESTS,
    HYBRID_CLOUD_MODEL,
    HYBRID_CLOUD_PROVIDER,
    LOCAL_MODEL,
    LOCAL_PROVIDER,
    DiagnosticWorkflowReport,
    prepare_calculator_workspace,
    run_calculator_diagnostic,
    run_collaboration_diagnostic,
)
from yok_ai.multi_agent.workflow import WorkflowState


def _render_report(report: DiagnosticWorkflowReport) -> None:
    """Render sanitized, non-fabricated diagnostic telemetry to the terminal."""
    wf = report.workflow_result
    res = wf.resources or {}

    click.echo("=" * 72)
    click.secho("YOK AI 2.0 — Multi-Agent Orchestration Diagnostic", fg="cyan", bold=True)
    click.echo("=" * 72)

    # Workflow information
    click.echo("\n[Workflow Information]")
    click.echo(f"  Scenario:         {report.scenario}")
    click.echo(f"  Runtime Mode:     {report.mode}")
    click.echo(f"  Workspace:        {report.workspace}")
    click.echo(f"  Workflow ID:      {wf.workflow_id}")
    click.echo(f"  Run ID:           {wf.run_id}")
    val_order = ", ".join(report.validated_execution_order) or "(none)"
    click.echo(f"  Validated Order:  {val_order}")
    click.echo(f"  Dispatched Order: {', '.join(wf.execution_order) or '(none)'}")

    # Agent information
    click.echo("\n[Agent & Task Outcomes]")
    blocked_tasks = [t for t in wf.tasks if t.status.value == "BLOCKED"]
    for t_out in wf.tasks:
        meta = report.agent_assignments.get(t_out.agent_id, {})
        role = meta.get("role", "unknown")
        prov = meta.get("provider", "unknown")
        mod = meta.get("model", "unknown")
        blocked_str = f" | blocked_by={list(t_out.blocked_by)}" if t_out.blocked_by else ""
        click.echo(
            f"  * {t_out.task_id} ({t_out.agent_id}, role={role}) | "
            f"{prov}/{mod} | status={t_out.status.value} | "
            f"attempts={t_out.attempts} | duration={t_out.duration_seconds:.3f}s{blocked_str}"
        )
        if t_out.result and t_out.result.structured_output:
            sout = t_out.result.structured_output
            if "stage" in sout:
                line_col = ""
                if sout.get("syntax_error_line") is not None:
                    line_col = (
                        f" | line={sout.get('syntax_error_line')}"
                        f", col={sout.get('syntax_error_column')}"
                    )
                click.echo(
                    f"      stage={sout.get('stage')} | format={sout.get('detected_format')} | "
                    f"finish={sout.get('finish_reason')} | "
                    f"corrections={sout.get('correction_attempts', 0)}{line_col}"
                )
        if t_out.error:
            click.secho(f"      error: {sanitize_secret(t_out.error)}", fg="red")

    if blocked_tasks:
        click.echo("\n[Blocked Tasks]")
        for bt in blocked_tasks:
            click.echo(f"  * {bt.task_id}: blocked_by={list(bt.blocked_by)}")

    # Collaboration information
    if report.scenario == "collaboration" and report.collaboration_details:
        click.echo("\n[Collaboration Summary]")
        click.echo(f"  Details: {json.dumps(report.collaboration_details)}")

    # Resource information
    click.echo("\n[Resource Telemetry]")
    click.echo(f"  Logical Tasks:           {res.get('scheduled_tasks', len(wf.tasks))}")
    click.echo(f"  Dispatch Attempts:       {wf.total_attempts}")
    click.echo(f"  Execution Steps:         {res.get('execution_steps', 'unknown')}")
    click.echo(f"  Provider Attempts:       {res.get('provider_attempts', 'unknown')}")
    click.echo(f"  Provider Retries:        {res.get('provider_retries', 'unknown')}")
    click.echo(f"  Cloud Requests:          {wf.cloud_requests_count}")
    if report.configured_cloud_limit:
        click.echo(
            f"  Cloud Limits:            global={report.configured_cloud_limit}, "
            f"effective_diagnostic={report.effective_cloud_limit}"
        )
    click.echo(f"  Known Prompt Tokens:     {wf.reported_prompt_tokens}")
    click.echo(f"  Known Completion Tokens: {wf.reported_completion_tokens}")
    click.echo(f"  Known Reasoning Tokens:  {wf.reported_reasoning_tokens}")
    click.echo(f"  Unknown Reserved Tokens: {res.get('reserved_unknown_output_tokens', 0)}")
    click.echo(
        f"  Remaining Budgets:       attempts={res.get('remaining_attempts', 'unknown')}, "
        f"steps={res.get('remaining_steps', 'unknown')}, "
        f"output_tokens={res.get('remaining_output_tokens', 'unknown')}, "
        f"time={wf.remaining_time_seconds:.2f}s"
    )

    # Calculator information
    if report.scenario == "calculator":
        click.echo("\n[Calculator Application & Verification]")
        click.echo(f"  Generated Files:       {', '.join(report.generated_files) or '(none)'}")
        if report.pytest_summary is not None:
            ps = report.pytest_summary
            passed_txt = str(ps.passed_count) if ps.passed_count is not None else "unknown"
            failed_txt = str(ps.failed_count) if ps.failed_count is not None else "unknown"
            click.echo(f"  Discovered Tests:      {ps.discovered_tests}")
            click.echo(f"  Pytest Exit Code:      {ps.exit_code}")
            click.echo(f"  Passed / Failed:       {passed_txt} / {failed_txt}")
        else:
            click.echo("  Pytest Execution:      NOT RUN")

        if report.independent_acceptance is not None:
            ia = report.independent_acceptance
            click.echo(
                f"  Independent Checks:    {'PASSED' if ia.passed else 'FAILED'} "
                f"({len(ia.passed_checks)} passed, {len(ia.failed_checks)} failed)"
            )
            if ia.error:
                click.secho(f"      reason: {sanitize_secret(ia.error)}", fg="red")

    # Checkpoint information
    if wf.checkpoint_id is not None:
        ckpt_loc = Path(report.workspace) / ".yok_ai" / "workflows" / wf.run_id
        click.echo("\n[Checkpoint Information]")
        click.echo(f"  Checkpoint Location:   {ckpt_loc}")
        click.echo(f"  Checkpoint ID:         {wf.checkpoint_id}")
        click.echo(f"  Generation:            {wf.checkpoint_generation}")
        click.echo(f"  Schema Version:        {wf.checkpoint_schema_version}")
        click.echo(f"  Last Boundary:         {wf.last_checkpoint_boundary}")
        click.echo("  Terminal Protection:   ENABLED (completed runs cannot be reopened)")

    # Final diagnostic outcome
    click.echo("\n[Final Diagnostic Outcome]")
    click.echo(f"  Workflow State:            {wf.state.value}")
    if report.scenario == "calculator":
        app_test_status = (
            "PASSED"
            if (report.pytest_summary and report.pytest_summary.exit_code == 0)
            else "FAILED"
            if report.pytest_summary
            else "NOT RUN"
        )
        ind_status = (
            "PASSED"
            if (report.independent_acceptance and report.independent_acceptance.passed)
            else "FAILED"
        )
        click.echo(f"  Application Test Result:   {app_test_status}")
        click.echo(f"  Independent Verification:  {ind_status}")
    diag_color = "green" if report.diagnostic_passed else "red"
    diag_label = "PASSED" if report.diagnostic_passed else "FAILED"
    click.secho(f"  Diagnostic Acceptance:     {diag_label}", fg=diag_color, bold=True)
    click.echo("  Project Verification:      NOT ESTABLISHED (diagnostic execution only)")
    if report.error:
        click.secho(f"  Error Summary:             {sanitize_secret(report.error)}", fg="red")
    click.echo("=" * 72)


@click.group("orchestration", invoke_without_command=True)
@click.pass_context
def orchestration_group(ctx: click.Context) -> None:
    """Inspect and run multi-agent diagnostic orchestration workflows."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


def _probe_ollama_readiness(reg: object) -> tuple[str, bool, list[str], str | None]:
    """Check local Ollama service reachability and return installed model names."""
    try:
        ollama_prov = reg.get(LOCAL_PROVIDER)  # type: ignore[attr-defined]
    except Exception:
        return "UNKNOWN (provider not registered)", False, [], "provider not registered"

    try:
        models = ollama_prov.list_models()
    except LLMTimeoutError:
        return "TIMED OUT (service did not respond in time)", False, [], "timed out"
    except LLMConnectionError:
        return "UNREACHABLE (service offline or refused connection)", False, [], "unreachable"
    except Exception as exc:
        msg = str(exc).lower()
        if "timed out" in msg or "timeout" in msg:
            return "TIMED OUT (readiness check timed out)", False, [], "timed out"
        if "connect" in msg or "refused" in msg:
            return "UNREACHABLE (service offline)", False, [], "unreachable"
        return (
            f"UNKNOWN ({sanitize_secret(str(exc))[:80]})",
            False,
            [],
            sanitize_secret(str(exc))[:80],
        )

    installed_names = sorted(
        {
            (getattr(m, "name", "") if not isinstance(m, dict) else m.get("name", "")).strip()
            for m in (models or [])
            if (getattr(m, "name", "") if not isinstance(m, dict) else m.get("name", "")).strip()
        }
    )
    if LOCAL_MODEL in installed_names or any(
        n.split(":")[0] == LOCAL_MODEL.split(":")[0] and n == LOCAL_MODEL for n in installed_names
    ):
        return (
            f"AVAILABLE (service reachable, {LOCAL_MODEL} installed)",
            True,
            installed_names,
            None,
        )
    return (
        f"MODEL MISSING (service reachable, {LOCAL_MODEL} not found)",
        True,
        installed_names,
        None,
    )


def _check_ollama_readiness(reg: object) -> str:
    """Check local Ollama service reachability and configured model presence."""
    status_text, _, _, _ = _probe_ollama_readiness(reg)
    return status_text


@orchestration_group.command("status")
def orchestration_status() -> None:
    """Display multi-agent orchestration readiness without invoking paid models."""
    from yok_ai.capabilities import build_system_capability_report, format_readiness_label

    cfg = load_or_create_config()
    reg = create_default_registry(config=cfg)

    local_state, ollama_connected, installed_names, ollama_error = _probe_ollama_readiness(reg)
    cloud_enabled = bool(cfg.models.cloud.enabled)
    cloud_max_req = int(cfg.models.cloud.max_requests_per_run)
    effective_diag_cloud = min(DIAGNOSTIC_MAX_CLOUD_REQUESTS, cloud_max_req)
    cap = build_system_capability_report(
        cfg,
        local_only=True,
        ollama_connected=ollama_connected,
        installed_models=installed_names,
        ollama_error=ollama_error,
    )
    impl_roles = ", ".join(r.role for r in cap.roles if r.implemented and not r.is_cloud)

    click.echo("=" * 72)
    click.secho("YOK AI 2.0 — Orchestration Infrastructure Status", fg="cyan", bold=True)
    click.echo("=" * 72)
    click.echo("  Orchestrator Available:      Yes (CentralOrchestrator / AgentDispatcher)")
    click.echo("  Supported Scenarios:         collaboration, calculator")
    click.echo(f"  Local Provider ({LOCAL_PROVIDER}):     {local_state}")
    click.echo(f"  Local Runtime Model:         {LOCAL_MODEL}")
    click.echo(f"  Global Cloud Config:         {'ENABLED' if cloud_enabled else 'DISABLED'}")
    click.echo(
        "  Effective Default Policy:    LOCAL-ONLY (cloud prohibited unless --mode hybrid "
        "or --cloud-review)"
    )
    click.echo(f"  Hybrid Cloud Target:         {HYBRID_CLOUD_PROVIDER} / {HYBRID_CLOUD_MODEL}")
    click.echo(f"  Configured Global Cloud Lim: {cloud_max_req}")
    click.echo(f"  Effective Diagnostic Limit:  {effective_diag_cloud}")
    click.echo("  Checkpoint Infrastructure:   AtomicCheckpointStore (schema 1.0.0)")
    click.echo(
        "  Diagnostic CLI Specialists:  Diagnostic workflows use diagnostic agents only; "
        "RequirementsAgent standalone class not wired to diagnostic CLI"
    )
    click.echo(
        f"  Multi-Model Pipeline Roles:  {impl_roles or 'none'} "
        f"({cap.distinct_local_models_count} distinct local models)"
    )
    for r in cap.roles:
        click.echo(
            f"    * {r.role:<17}: {format_readiness_label(r)} "
            f"[{r.provider}/{r.model}; {r.cloud_policy}]"
        )
    click.echo("=" * 72)


@orchestration_group.command("test")
@click.option(
    "--mode",
    type=click.Choice(["local", "hybrid"], case_sensitive=False),
    default="local",
    show_default=True,
    help="Diagnostic routing mode (local=ollama only, hybrid=openai planner + local workers).",
)
@click.option(
    "--scenario",
    type=click.Choice(["collaboration", "calculator"], case_sensitive=False),
    default="collaboration",
    show_default=True,
    help="Diagnostic workflow scenario to execute.",
)
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional isolated workspace directory path.",
)
def orchestration_test(mode: str, scenario: str, workspace: Path | None) -> None:
    """Execute a multi-agent diagnostic workflow scenario."""
    norm_mode = mode.strip().lower()
    norm_scenario = scenario.strip().lower()

    try:
        cfg = load_or_create_config()
        reg = create_default_registry(config=cfg)
        router = ModelRouter(reg, config=cfg)

        if norm_scenario == "calculator":
            ws = prepare_calculator_workspace(Path.cwd(), workspace)
            store = AtomicCheckpointStore(ws)
            report = run_calculator_diagnostic(
                mode=norm_mode,  # type: ignore[arg-type]
                router=router,
                config=cfg,
                workspace=ws,
                checkpoint_store=store,
            )
        else:
            if workspace is None:
                ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
                ws = (Path.cwd() / "workspaces" / f"orchestration_collaboration_{ts}").resolve()
            else:
                ws = workspace.resolve()
            report = run_collaboration_diagnostic(
                mode=norm_mode,  # type: ignore[arg-type]
                router=router,
                config=cfg,
                workspace=ws,
            )
    except (
        CloudInferenceNotPermittedError,
        PermissionError,
        FileExistsError,
        LLMError,
        Exception,
    ) as exc:
        click.secho(
            f"Orchestration diagnostic failed: {sanitize_secret(str(exc))}",
            fg="red",
            err=True,
        )
        sys.exit(1)

    _render_report(report)
    if report.diagnostic_passed and report.workflow_result.state == WorkflowState.COMPLETED:
        sys.exit(0)
    sys.exit(1)
