import { INITIAL_SIMULATED_MODELS } from '../data/demoWorkspace';
import type {
  EngineCallbacks,
  EngineRunRequest,
  MockDiffProposal,
  PlanStep,
  ProblemItem,
  SimulatedModel,
  StudioEngineService,
} from '../types/studio';
import { computeLineDiff } from '../utils/diff';

function formatTime(date = new Date()): string {
  return date.toTimeString().slice(0, 8);
}

function formatLogTime(date = new Date()): string {
  const base = date.toTimeString().slice(0, 8);
  const ms = String(date.getMilliseconds()).padStart(3, '0');
  return `${base}.${ms}`;
}

function uid(prefix: string): string {
  return `${prefix}-${Date.now().toString(36)}-${Math.random()
    .toString(36)
    .slice(2, 6)}`;
}

function buildProposedPatch(request: EngineRunRequest): {
  filePath: string;
  title: string;
  summary: string;
  proposedContent: string;
} {
  const targetPath =
    request.activeFilePath && request.files[request.activeFilePath]
      ? request.activeFilePath
      : 'src/App.tsx';

  const original = request.files[targetPath]?.content ?? '';
  const lower = request.prompt.toLowerCase();

  if (
    request.quickAction === 'fix-debug' ||
    lower.includes('fix') ||
    lower.includes('debug') ||
    lower.includes('timeout')
  ) {
    const file = request.files['src/engine/agentLoop.ts'];
    if (file) {
      const updated = file.content.includes('startedAt')
        ? file.content.replace(
            '// Simulated multi-step verification loop with timeout guard',
            '// Simulated multi-step verification loop (hardened debug guard)'
          )
        : file.content.replace(
            'const diagnostics: string[] = [];',
            `const diagnostics: string[] = [];\n    const startedAt = Date.now();`
          ).replace(
            'steps += 1;',
            `if (this.config.timeoutMs !== undefined && Date.now() - startedAt > this.config.timeoutMs) {\n        diagnostics.push(\`[Timeout] Aborted after \${this.config.timeoutMs}ms\`);\n        return { passed: false, stepsCompleted: steps, diagnostics };\n      }\n      steps += 1;`
          );

      return {
        filePath: 'src/engine/agentLoop.ts',
        title: 'Add timeoutMs guard & debug diagnostic in AgentRunner',
        summary:
          'Simulated fix: enforces RunnerConfig.timeoutMs inside execute() and emits structured timeout diagnostics.',
        proposedContent:
          updated === file.content
            ? `${file.content}\n// [Demo Debug Patch] Verified invariant check at ${formatTime()}\n`
            : updated,
      };
    }
  }

  if (
    request.quickAction === 'add-feature' ||
    lower.includes('feature') ||
    lower.includes('metric') ||
    lower.includes('retry')
  ) {
    const metricsFile = request.files['src/components/MetricsCard.tsx'];
    if (metricsFile) {
      const hasSubtitle = metricsFile.content.includes('subtitle?: string');
      const proposed = hasSubtitle
        ? `${metricsFile.content}\n// [Demo Feature] Added telemetry tooltip hook\n`
        : metricsFile.content
            .replace(
              '  delta?: string;\n}',
              '  delta?: string;\n  subtitle?: string;\n}'
            )
            .replace(
              '  delta,\n}: MetricsCardProps)',
              '  delta,\n  subtitle,\n}: MetricsCardProps)'
            )
            .replace(
              "{delta && <span style={{ color: accent, fontSize: 11 }}>{delta}</span>}",
              `{delta && <span style={{ color: accent, fontSize: 11 }}>{delta}</span>}\n      {subtitle && <div style={{ color: '#94A3B8', fontSize: 10, marginTop: 4 }}>{subtitle}</div>}`
            );
      return {
        filePath: 'src/components/MetricsCard.tsx',
        title: 'Add optional subtitle metadata to MetricsCard',
        summary:
          'Simulated feature: extends MetricsCardProps with an optional subtitle line for agent telemetry.',
        proposedContent: proposed,
      };
    }
  }

  if (targetPath === 'src/App.tsx') {
    const proposed = original.includes('lastError')
      ? `${original}\n// [Demo Build] Incremental UI status refinement (${formatTime()})\n`
      : original
          .replace(
            "const [iterations, setIterations] = useState(0);",
            "const [iterations, setIterations] = useState(0);\n  const [lastSummary, setLastSummary] = useState<string>('Ready (Demo)');"
          )
          .replace(
            "setIterations(result.stepsCompleted);",
            "setIterations(result.stepsCompleted);\n    setLastSummary(result.diagnostics[result.diagnostics.length - 1] ?? 'Completed');"
          )
          .replace(
            '<button onClick={handleRunCheck}>Run Simulated Check</button>',
            `<p style={{ color: '#94A3B8', fontSize: 12 }}>{lastSummary}</p>\n      <button onClick={handleRunCheck}>Run Simulated Check</button>`
          );

    return {
      filePath: 'src/App.tsx',
      title: 'Surface live diagnostic summary in App.tsx',
      summary:
        'Simulated build edit: tracks lastSummary state from AgentRunner diagnostics and renders it above the trigger.',
      proposedContent: proposed,
    };
  }

  return {
    filePath: targetPath,
    title: `Simulated scoped update to ${targetPath}`,
    summary: `Demo patch generated for "${request.prompt.slice(0, 60)}"`,
    proposedContent: `${original.trimEnd()}\n\n// [YOK-AI Demo Simulation @ ${formatTime()}] Applied scoped update\n`,
  };
}

function buildResponseText(
  request: EngineRunRequest,
  modelName: string,
  diff?: MockDiffProposal
): string {
  const attachedNote =
    request.attachments.length > 0
      ? `\n- **Attached context:** ${request.attachments
          .map((a) => `\`${a.label}\``)
          .join(', ')}`
      : '';

  if (request.mode === 'chat') {
    const active = request.activeFilePath ?? 'src/App.tsx';
    const fileContent = request.files[active]?.content ?? '';
    const lineCount = fileContent.split('\n').length;
    return `### Chat Analysis *(Simulated · ${modelName})*

I inspected \`${active}\` (${lineCount} lines in the virtual workspace) regarding your question:
> ${request.prompt}
${attachedNote}

**Key observations (Demo Data):**
1. \`App.tsx\` delegates execution to \`AgentRunner\` in \`src/engine/agentLoop.ts\` and displays state via \`MetricsCard\`.
2. In \`RunnerConfig\`, \`timeoutMs\` is optional—adding a wall-clock guard inside \`execute()\` prevents runaway simulated loops.
3. All engine interactions are isolated behind \`StudioEngineService\`, so swapping in a real Python/SSE backend requires replacing only the service adapter.

\`\`\`ts
// Example contract usage in the virtual workspace
const runner = new AgentRunner({ maxSteps: 4, strictValidation: true, timeoutMs: 1500 });
const result = await runner.execute('Verify telemetry schema');
\`\`\`

*Switch to **Plan** for a read-only blueprint, or **Build** to stage a reviewable diff.*`;
  }

  if (request.mode === 'plan') {
    return `### Read-Only Implementation Plan *(Simulated · ${modelName})*

**Goal:** ${request.prompt}
**Scope:** Read-only analysis (no workspace files modified)${attachedNote}

| Phase | Target | Planned Action |
| :--- | :--- | :--- |
| 1. Analyze | \`src/App.tsx\` | Inspect state transitions and runner invocation |
| 2. Design | \`src/engine/agentLoop.ts\` | Define \`timeoutMs\` guard & error diagnostic shape |
| 3. Validate | \`backend/orchestrator.py\` | Align Python \`TaskRequest\` schema with TS types |
| 4. Verify | Virtual Workspace | Run simulated \`tsc --noEmit\` and unit checks |

**Execution Plan** in the right-hand Agent Collaboration panel has been updated with these steps. Switch to **Build** mode when you want me to stage the diff.`;
  }

  // Build mode
  const diffNote = diff
    ? `\n**Staged Mock Diff (\`${diff.filePath}\`):** \`+${diff.additions}\` / \`-${diff.deletions}\` lines.\n- Review it in the **Diff Review** tab inside the editor using **Accept** or **Reject**${
        request.approvalScope === 'safe-auto'
          ? ' *(Auto-Approved under Safe Auto-Approve scope)*'
          : ''
      }.`
    : '';

  return `### Autonomous Build Run *(Simulated · ${modelName})*

Completed simulated **Plan → Code → Validate → Debug** loop for:
> ${request.prompt}
${attachedNote}

- **Planner:** Mapped affected symbols in \`${diff?.filePath ?? 'src/App.tsx'}\`
- **Coder:** Generated minimal scoped patch${diffNote}
- **Validator:** Simulated \`tsc --noEmit\` passed with 0 errors
- **Debugger:** Verified telemetry and timeline event emission

*Note: This is a local UI simulation. No real shell commands or external LLM APIs were executed.*`;
}

export class MockStudioEngine implements StudioEngineService {
  readonly isSimulated = true as const;
  readonly engineLabel = 'Demo Simulation Engine (No Backend)';

  getModels(): SimulatedModel[] {
    return INITIAL_SIMULATED_MODELS.map((m) => ({ ...m }));
  }

  runPrompt(
    request: EngineRunRequest,
    callbacks: EngineCallbacks
  ): { cancel: () => void } {
    let cancelled = false;
    const timers: number[] = [];

    const models = this.getModels();
    const activeModel =
      models.find((m) => m.id === request.modelId) ?? models[1];
    const plannerModel = models[0];
    const reviewerModel = models[2];

    const schedule = (fn: () => void, delayMs: number) => {
      const id = window.setTimeout(() => {
        if (!cancelled) fn();
      }, delayMs);
      timers.push(id);
    };

    const ts = formatTime();
    callbacks.onLogEntry({
      id: uid('log'),
      timestamp: formatLogTime(),
      level: 'INFO',
      subsystem: 'engine.dispatch',
      message: `[DEMO] Dispatching ${request.mode.toUpperCase()} run on ${activeModel.name}`,
      isDemo: true,
    });

    callbacks.onModelStateChange(activeModel.id, { status: 'thinking' });
    if (request.mode !== 'chat') {
      callbacks.onModelStateChange(plannerModel.id, { status: 'thinking' });
    }

    callbacks.onOutputLine({
      id: uid('out'),
      timestamp: ts,
      channel: 'Agent',
      text: `[DEMO ${request.mode.toUpperCase()}] Started run with ${activeModel.name}`,
      tone: 'accent',
    });

    let stagedDiff: MockDiffProposal | undefined;

    if (request.mode === 'plan' || request.mode === 'build') {
      const steps: PlanStep[] = [
        {
          id: uid('step'),
          title: 'Scan workspace context & AST',
          detail: `Inspected ${Object.keys(request.files).length} virtual files`,
          phase: 'analyze',
          status: 'active',
          fileRef: request.activeFilePath ?? 'src/App.tsx',
        },
        {
          id: uid('step'),
          title:
            request.mode === 'plan'
              ? 'Draft read-only architecture steps'
              : 'Synthesize minimal scoped diff',
          detail:
            request.mode === 'plan'
              ? 'Zero-mutation blueprint for review'
              : 'Prepare reviewable patch with rollback safety',
          phase: request.mode === 'plan' ? 'plan' : 'code',
          status: 'pending',
        },
        {
          id: uid('step'),
          title: 'Run simulated static validation',
          detail: 'Simulated typecheck & contract check',
          phase: 'validate',
          status: 'pending',
        },
        {
          id: uid('step'),
          title:
            request.mode === 'plan'
              ? 'Publish plan checklist'
              : 'Verify diagnostics & telemetry',
          detail: 'Emit timeline & problem updates',
          phase: 'debug',
          status: 'pending',
        },
      ];

      callbacks.onPlanUpdate(steps);
      callbacks.onTimelineEvent({
        id: uid('evt'),
        timestamp: ts,
        kind: 'planning',
        agentName: plannerModel.name,
        title: `Started ${request.mode} analysis`,
        detail: `Prompt: "${request.prompt.slice(0, 72)}"`,
        status: 'running',
      });

      schedule(() => {
        steps[0] = { ...steps[0], status: 'done', durationMs: 190 };
        steps[1] = { ...steps[1], status: 'active' };
        callbacks.onPlanUpdate([...steps]);
        callbacks.onModelStateChange(plannerModel.id, { status: 'idle' });
        callbacks.onModelStateChange(activeModel.id, { status: 'streaming' });

        if (request.mode === 'build') {
          const patch = buildProposedPatch(request);
          const original = request.files[patch.filePath]?.content ?? '';
          const diffCalc = computeLineDiff(original, patch.proposedContent);
          stagedDiff = {
            id: uid('diff'),
            filePath: patch.filePath,
            title: patch.title,
            summary: patch.summary,
            originalContent: original,
            proposedContent: patch.proposedContent,
            status: 'pending',
            createdAt: formatTime(),
            createdByModel: activeModel.name,
            additions: diffCalc.additions,
            deletions: diffCalc.deletions,
          };
          callbacks.onDiffProposed(stagedDiff);
          callbacks.onTimelineEvent({
            id: uid('evt'),
            timestamp: formatTime(),
            kind: 'coding',
            agentName: activeModel.name,
            title: `Staged mock diff for ${patch.filePath}`,
            detail: `+${diffCalc.additions} / -${diffCalc.deletions} lines (${
              request.approvalScope === 'safe-auto'
                ? 'Safe Auto-Approve'
                : 'Awaiting Review'
            })`,
            status: 'success',
          });
          callbacks.onLogEntry({
            id: uid('log'),
            timestamp: formatLogTime(),
            level: 'INFO',
            subsystem: 'diff.engine',
            message: `[DEMO] Staged diff ${stagedDiff.id} for ${patch.filePath}`,
            isDemo: true,
          });
        }
      }, 420);

      schedule(() => {
        steps[1] = { ...steps[1], status: 'done', durationMs: 280 };
        steps[2] = { ...steps[2], status: 'active' };
        callbacks.onPlanUpdate([...steps]);
        callbacks.onModelStateChange(reviewerModel.id, { status: 'thinking' });
        callbacks.onTerminalEcho(
          `\r\n\x1b[36m[demo-sim]\x1b[0m $ tsc --noEmit && vitest run\r\n\x1b[32m✓\x1b[0m Simulated typecheck passed (0 errors)\r\n`
        );
        callbacks.onOutputLine({
          id: uid('out'),
          timestamp: formatTime(),
          channel: 'Validator',
          text: '[DEMO VALIDATOR] Simulated typecheck & lint checks passed.',
          tone: 'success',
        });
        callbacks.onTimelineEvent({
          id: uid('evt'),
          timestamp: formatTime(),
          kind: 'validation',
          agentName: reviewerModel.name,
          title: 'Validated simulated build & types',
          detail: '0 TypeScript errors in virtual workspace',
          status: 'success',
        });
      }, 880);

      schedule(() => {
        steps[2] = { ...steps[2], status: 'done', durationMs: 210 };
        steps[3] = { ...steps[3], status: 'done', durationMs: 140 };
        callbacks.onPlanUpdate([...steps]);
        callbacks.onModelStateChange(reviewerModel.id, { status: 'standby' });

        if (request.mode === 'build') {
          const updatedProblems: ProblemItem[] = [
            {
              id: uid('prob'),
              severity: 'info',
              filePath: stagedDiff?.filePath ?? 'src/App.tsx',
              line: 1,
              column: 1,
              code: 'YOK000',
              message:
                'Demo verification complete: inspect staged diff before final merge.',
              source: 'Simulated Debugger',
            },
          ];
          callbacks.onProblemsUpdate(updatedProblems);
          callbacks.onTimelineEvent({
            id: uid('evt'),
            timestamp: formatTime(),
            kind: 'debugging',
            agentName: 'YOK-Debugger (Demo)',
            title: 'Cleared baseline warning in simulated pass',
            detail: 'Diagnostics refreshed in Problems tab.',
            status: 'success',
          });
        }
      }, 1260);
    } else {
      schedule(() => {
        callbacks.onModelStateChange(activeModel.id, { status: 'streaming' });
        callbacks.onTimelineEvent({
          id: uid('evt'),
          timestamp: formatTime(),
          kind: 'system',
          agentName: activeModel.name,
          title: 'Generated simulated chat explanation',
          detail: `Context: ${request.activeFilePath ?? 'Workspace'}`,
          status: 'success',
        });
      }, 280);
    }

    // Stream markdown chunks smoothly
    schedule(() => {
      const fullText = buildResponseText(
        request,
        activeModel.name,
        stagedDiff
      );
      const chunks = fullText.match(/.{1,22}(\s|$)|\S+/g) ?? [fullText];
      let idx = 0;
      const startStreamMs = Date.now();

      const pump = () => {
        if (cancelled) return;
        if (idx < chunks.length) {
          callbacks.onTokenChunk(chunks[idx]);
          idx += 1;
          schedule(pump, 22);
        } else {
          const elapsed = Math.max(180, Date.now() - startStreamMs + 220);
          const promptTokens = 320 + Math.round(request.prompt.length * 1.4);
          const completionTokens = Math.round(fullText.length / 3.8);

          callbacks.onModelStateChange(activeModel.id, {
            status: 'idle',
            latencyMs: elapsed,
            tokensUsed: activeModel.tokensUsed + promptTokens + completionTokens,
            callsCount: activeModel.callsCount + 1,
          });
          callbacks.onTelemetryCall({
            id: uid('call'),
            timestamp: formatTime(),
            modelName: activeModel.name,
            mode: request.mode,
            promptTokens,
            completionTokens,
            latencyMs: elapsed,
            status: 'ok',
          });
          callbacks.onLogEntry({
            id: uid('log'),
            timestamp: formatLogTime(),
            level: 'INFO',
            subsystem: 'engine.complete',
            message: `[DEMO] Stream finished (${completionTokens} est. tokens, ${elapsed}ms)`,
            isDemo: true,
          });
          callbacks.onComplete({
            status: 'complete',
            diffId: stagedDiff?.id,
            tokenEstimate: promptTokens + completionTokens,
          });
        }
      };

      pump();
    }, request.mode === 'chat' ? 320 : 1320);

    return {
      cancel: () => {
        if (cancelled) return;
        cancelled = true;
        timers.forEach((t) => window.clearTimeout(t));
        callbacks.onModelStateChange(activeModel.id, { status: 'idle' });
        callbacks.onModelStateChange(plannerModel.id, { status: 'idle' });
        callbacks.onModelStateChange(reviewerModel.id, { status: 'standby' });
        callbacks.onLogEntry({
          id: uid('log'),
          timestamp: formatLogTime(),
          level: 'WARN',
          subsystem: 'engine.abort',
          message: '[DEMO] User stopped simulated generation stream.',
          isDemo: true,
        });
        callbacks.onOutputLine({
          id: uid('out'),
          timestamp: formatTime(),
          channel: 'Agent',
          text: '[DEMO] Generation stopped by user.',
          tone: 'warning',
        });
        callbacks.onComplete({ status: 'stopped', tokenEstimate: 0 });
      },
    };
  }
}

export const mockStudioEngine: StudioEngineService = new MockStudioEngine();
