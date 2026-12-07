"""Click boundary for the opt-in multi-model workflow."""

import json
import re
import tomllib
from pathlib import Path

import click
from click.core import ParameterSource

from yok_ai.agent.controller import extract_task_requirements
from yok_ai.agent.multi_model import (
    SOURCE_EXTENSIONS,
    is_existing_enhancement_task,
    is_greenfield_generation_task,
    normalize_workspace_rel_path,
    resolve_repair_targets,
    run_multi_model,
)
from yok_ai.config import YokConfig, load_config
from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.llm.registry import ModelRouter, create_default_registry
from yok_ai.tools.mvp import entries, safe_path
from yok_ai.tools.sandbox import WorkspaceSecurityError


def run_command(
    task,
    workspace,
    max_steps,
    *,
    model,
    dual_model,
    base_url,
    resume,
    local_only,
    cloud_review,
    share_files,
    four_model_acceptance,
    quick,
    think,
    keep_alive,
    execution_image,
    grants,
    strict_verification=False,
):
    ctx = click.get_current_context()
    if resume and ctx.get_parameter_source("resume") == ParameterSource.COMMANDLINE:
        raise click.UsageError("Multi-model checkpoint resume is not supported; use --no-resume")
    if model or dual_model or base_url:
        raise click.UsageError("Multi-model uses configured role identities and Ollama URL")
    if local_only and cloud_review:
        raise click.UsageError("--local-only conflicts with --cloud-review")
    approved = set()
    try:
        for grant in grants:
            parsed = json.loads(grant)
            if (
                not isinstance(parsed, list)
                or len(parsed) < 2
                or not all(isinstance(v, str) and v for v in parsed)
            ):
                raise ValueError("Expected a JSON array of operation and exact paths/command")
            approved.add(tuple(parsed))
    except (ValueError, TypeError) as exc:
        raise click.UsageError(str(exc)) from exc

    denied = set()

    def approve(operation, paths):
        key = (operation, *paths)
        if key in denied:
            return False
        if (operation, *paths) in approved:
            return True
        norm_paths = [normalize_workspace_rel_path(path) for path in paths]
        if (
            operation == "modify"
            and config.execution.auto_approve
            and all(
                norm_path in requested_files
                or (original_files is not None and norm_path not in original_files)
                for norm_path in norm_paths
            )
        ):
            for norm_path in norm_paths:
                safe_path(root, norm_path, root_ok=False)
            return True
        # Native commands, destructive operations and cloud sharing retain explicit grants.
        try:
            allowed = click.confirm(f"Approve {operation}: {json.dumps(paths)}?", default=False)
            if not allowed:
                denied.add(key)
            return allowed
        except (click.Abort, EOFError):
            denied.add(key)
            return False

    providers = None
    try:
        try:
            config = load_config()  # Read only; never create persistent configuration.
        except FileNotFoundError:
            config = YokConfig()
        root = Path(workspace or ".").expanduser().resolve()
        project_config = Path.cwd() / "yok.toml"
        if project_config.is_file():
            settings = tomllib.loads(project_config.read_text(encoding="utf-8-sig"))
            value = settings.get("execution", {}).get("auto_approve")
            if value is not None:
                if type(value) is not bool:
                    raise ValueError("execution.auto_approve must be boolean")
                config.execution.auto_approve = value
        try:
            original_files = {p.relative_to(root).as_posix() for p in entries(root) if p.is_file()}
        except WorkspaceSecurityError:
            # Incomplete inspection cannot authorize inferred modification scope.
            original_files = None
        explicit_files = {
            normalize_workspace_rel_path(f) for f in extract_task_requirements(task)["files"]
        }
        explicit_new_files = {
            f
            for f in explicit_files
            if Path(f).suffix.lower() in SOURCE_EXTENSIONS
            and (original_files is None or f not in original_files)
        }
        greenfield = (
            original_files is not None
            and is_greenfield_generation_task(task, original_files, explicit_new_files)
        )
        if original_files and not greenfield and (
            re.search(
                r"\b(?:fix|repair|debug|diagnos\w*|traceback)\b",
                task,
                re.I,
            )
            or is_existing_enhancement_task(task, original_files)
        ):
            requested_files = resolve_repair_targets(task, original_files, workspace=root) | {
                f
                for f in explicit_files
                if f not in original_files and Path(f).suffix.lower() != ".json"
            }
        else:
            requested_files = explicit_files
        providers = create_default_registry(config)
        router = ModelRouter(providers, config)
        click.echo(
            "Native execution is NOT an OS-level sandbox; exact native_execution and command "
            "approvals are required."
            if execution_image == "native"
            else "Docker execution selected; commands require explicit approval."
        )

        def observer(state, data):
            if "orchestrator_dispatch" in data:
                orch = data["orchestrator_dispatch"]
                click.echo(
                    f"[Orchestrator] workflow={orch.get('workflow_id')} "
                    f"strategy={orch.get('strategy')} "
                    f"dispatches={orch.get('dispatch_count')} "
                    f"state={orch.get('state')}"
                )
            if "generation_diagnostic" in data:
                click.echo("[Generation] " + json.dumps(data["generation_diagnostic"]))
            if "planner_telemetry" in data:
                tel = data["planner_telemetry"]
                parts = [
                    f"attempt={tel.get('attempt')}",
                    f"model={tel.get('model')}",
                    f"think={tel.get('thinking_enabled')}",
                    f"reserved={tel.get('reserved_output_tokens')}",
                    f"completion={tel.get('actual_completion_tokens')}",
                ]
                if tel.get("reasoning_tokens") is not None:
                    parts.append(f"reasoning={tel.get('reasoning_tokens')}")
                if tel.get("remaining_shared_budget") is not None:
                    parts.append(f"remaining_budget={tel.get('remaining_shared_budget')}")
                parts.append(f"finish_reason={tel.get('finish_reason')}")
                click.echo("[Planner Telemetry] " + " ".join(parts))
            if "role" in data:
                click.echo(f"[{data['role'].title()}] {data['provider']}/{data['model']}")
            if "tool" not in data:
                return
            name = re.sub(r"[^a-z_]", "", data["tool"])[:40]
            value = data.get("path", data.get("arguments", {}).get("path", ""))
            try:
                path = safe_path(root, str(value)).relative_to(root).as_posix()
            except (ValueError, PermissionError):
                path = "<invalid path>"
            if "success" not in data:
                click.echo(f"[Step {data.get('step', '?')}] {name}: {path}")
                return
            error = data.get("error") or ""
            approval = "approval" in error.lower() or "authorization" in error.lower()
            summary = (
                "Invalid arguments; use the registered tool schema."
                if "schema" in error.lower()
                else re.sub(r"(['\"]).*?\1", "<value>", sanitize_secret(error).split("\n")[0])[:180]
            )
            click.echo(
                f"[Tool Result] {'SUCCESS' if data['success'] else 'FAILED'}"
                f"; progress={'yes' if data.get('progress') else 'no'}"
                f"; approval_required={'yes' if approval else 'no'}"
                + (f" — {summary}" if summary else "")
            )

        outcome = run_multi_model(
            task,
            root,
            config,
            router,
            approve,
            max_steps=40 if max_steps is None else max_steps,
            local_only=not cloud_review,
            cloud_review=cloud_review,
            share_files=share_files,
            four_model_acceptance=four_model_acceptance,
            quick=quick,
            think=think,
            keep_alive=keep_alive,
            execution_image=execution_image,
            observer=observer,
            strict_verification=strict_verification,
        )
        click.echo("Routes: " + json.dumps(outcome.routes))
        click.echo("Verification: " + outcome.execution.evidence.verification_status)
        click.echo(sanitize_secret(outcome.execution.final_message))
        delivery = getattr(outcome, "delivery", None) or {}
        if delivery:
            click.echo("Generated/Modified Files: " + ", ".join(delivery.get("files") or ["none"]))
            if delivery.get("entry_point"):
                click.echo("Entry Point: " + str(delivery["entry_point"]))
            click.echo("Dependencies: " + (", ".join(delivery.get("dependencies") or []) or "none"))
            if delivery.get("manual_run_instructions"):
                click.echo("Run Instructions: " + str(delivery["manual_run_instructions"]))
            if delivery.get("warnings"):
                click.echo("Warnings: " + json.dumps(delivery["warnings"]))
            runtime_status = str(delivery.get("runtime_verification", "NOT PERFORMED"))
            click.echo("Runtime Verification: " + runtime_status)
        if outcome.review:
            click.echo("Review: " + outcome.review.model_dump_json())
        if getattr(outcome, "review_warnings", None):
            click.echo("Review Warnings: " + json.dumps(outcome.review_warnings))
        status = outcome.execution.evidence.verification_status
        delivered_statuses = {
            "ANALYZED",
            "STATICALLY_VERIFIED",
            "GENERATED",
            "GENERATED_WITH_WARNINGS",
        }
        if (
            not outcome.execution.is_success
            and not getattr(outcome, "filesystem_verified", False)
            and status not in delivered_statuses
        ):
            raise click.ClickException(
                "Task did not pass independent verification; resume is disabled"
            )
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.ClickException(sanitize_secret(str(exc))) from exc
    finally:
        if providers is not None:
            providers.close_all()
