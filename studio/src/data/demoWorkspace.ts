import type {
  AgentTimelineEvent,
  ChatSession,
  EngineLogEntry,
  FileTreeNode,
  MockDiffProposal,
  OutputLine,
  PlanStep,
  ProblemItem,
  SimulatedModel,
  StudioPreferences,
  TelemetrySnapshot,
  VirtualFile,
} from '../types/studio';

export const DEMO_WORKSPACE_NAME = 'yok-ai-demo-workspace';
export const DEMO_GIT_BRANCH = 'feat/studio-prototype';

export const DEFAULT_PREFERENCES: StudioPreferences = {
  theme: 'dark',
  explorerCollapsed: false,
  explorerWidth: 236,
  agentPanelCollapsed: false,
  agentPanelWidth: 296,
  bottomPanelCollapsed: false,
  bottomPanelHeight:
    typeof window !== 'undefined'
      ? Math.max(220, Math.round((window.innerHeight - 62) * 0.4))
      : 320,
  activeActivityView: 'explorer',
  activeBottomTab: 'chat',
  activeMode: 'build',
  selectedModelId: 'placeholder-coder',
  approvalScope: 'manual',
  showMinimap: false,
  wordWrap: true,
};

export const INITIAL_DEMO_FILES: Record<string, VirtualFile> = {
  'src/App.tsx': {
    path: 'src/App.tsx',
    name: 'App.tsx',
    language: 'typescript',
    isDemoSample: true,
    content: `import { useState } from 'react';
import { AgentRunner } from './engine/agentLoop';
import { MetricsCard } from './components/MetricsCard';

// DEMO WORKSPACE FILE — Simulated Studio Target
export function App() {
  const [status, setStatus] = useState<'idle' | 'running' | 'verified'>('idle');
  const [iterations, setIterations] = useState(0);

  async function handleRunCheck() {
    setStatus('running');
    const runner = new AgentRunner({ maxSteps: 4, strictValidation: true });
    const result = await runner.execute('Verify telemetry schema');
    setIterations(result.stepsCompleted);
    setStatus(result.passed ? 'verified' : 'idle');
  }

  return (
    <main className="studio-demo-shell">
      <header>
        <h1>Demo Agent Pipeline</h1>
        <span data-status={status}>{status.toUpperCase()}</span>
      </header>
      <MetricsCard
        label="Pipeline Iterations"
        value={iterations}
        accent="#2DD4BF"
      />
      <button onClick={handleRunCheck}>Run Simulated Check</button>
    </main>
  );
}
`,
    savedContent: `import { useState } from 'react';
import { AgentRunner } from './engine/agentLoop';
import { MetricsCard } from './components/MetricsCard';

// DEMO WORKSPACE FILE — Simulated Studio Target
export function App() {
  const [status, setStatus] = useState<'idle' | 'running' | 'verified'>('idle');
  const [iterations, setIterations] = useState(0);

  async function handleRunCheck() {
    setStatus('running');
    const runner = new AgentRunner({ maxSteps: 4, strictValidation: true });
    const result = await runner.execute('Verify telemetry schema');
    setIterations(result.stepsCompleted);
    setStatus(result.passed ? 'verified' : 'idle');
  }

  return (
    <main className="studio-demo-shell">
      <header>
        <h1>Demo Agent Pipeline</h1>
        <span data-status={status}>{status.toUpperCase()}</span>
      </header>
      <MetricsCard
        label="Pipeline Iterations"
        value={iterations}
        accent="#2DD4BF"
      />
      <button onClick={handleRunCheck}>Run Simulated Check</button>
    </main>
  );
}
`,
  },
  'src/engine/agentLoop.ts': {
    path: 'src/engine/agentLoop.ts',
    name: 'agentLoop.ts',
    language: 'typescript',
    isDemoSample: true,
    content: `export interface RunnerConfig {
  maxSteps: number;
  strictValidation: boolean;
  timeoutMs?: number;
}

export interface RunnerResult {
  passed: boolean;
  stepsCompleted: number;
  diagnostics: string[];
}

export class AgentRunner {
  private readonly config: RunnerConfig;

  constructor(config: RunnerConfig) {
    this.config = config;
  }

  async execute(goal: string): Promise<RunnerResult> {
    const diagnostics: string[] = [];
    if (!goal.trim()) {
      return { passed: false, stepsCompleted: 0, diagnostics: ['Empty goal'] };
    }

    // Simulated multi-step verification loop
    let steps = 0;
    while (steps < this.config.maxSteps) {
      steps += 1;
      diagnostics.push(\`Step \${steps}: validated contract for "\${goal}"\`);
    }

    return {
      passed: this.config.strictValidation ? diagnostics.length > 0 : true,
      stepsCompleted: steps,
      diagnostics,
    };
  }
}
`,
    savedContent: `export interface RunnerConfig {
  maxSteps: number;
  strictValidation: boolean;
  timeoutMs?: number;
}

export interface RunnerResult {
  passed: boolean;
  stepsCompleted: number;
  diagnostics: string[];
}

export class AgentRunner {
  private readonly config: RunnerConfig;

  constructor(config: RunnerConfig) {
    this.config = config;
  }

  async execute(goal: string): Promise<RunnerResult> {
    const diagnostics: string[] = [];
    if (!goal.trim()) {
      return { passed: false, stepsCompleted: 0, diagnostics: ['Empty goal'] };
    }

    // Simulated multi-step verification loop
    let steps = 0;
    while (steps < this.config.maxSteps) {
      steps += 1;
      diagnostics.push(\`Step \${steps}: validated contract for "\${goal}"\`);
    }

    return {
      passed: this.config.strictValidation ? diagnostics.length > 0 : true,
      stepsCompleted: steps,
      diagnostics,
    };
  }
}
`,
  },
  'src/components/MetricsCard.tsx': {
    path: 'src/components/MetricsCard.tsx',
    name: 'MetricsCard.tsx',
    language: 'typescript',
    isDemoSample: true,
    content: `interface MetricsCardProps {
  label: string;
  value: number | string;
  accent?: string;
  delta?: string;
}

export function MetricsCard({
  label,
  value,
  accent = '#2DD4BF',
  delta,
}: MetricsCardProps) {
  return (
    <section
      style={{
        border: '1px solid #28383F',
        background: '#151F28',
        borderRadius: 8,
        padding: '10px 12px',
      }}
    >
      <div style={{ color: '#94A3B8', fontSize: 11 }}>{label}</div>
      <div style={{ color: '#E8F0F3', fontSize: 20, fontWeight: 600 }}>
        {value}
      </div>
      {delta && <span style={{ color: accent, fontSize: 11 }}>{delta}</span>}
    </section>
  );
}
`,
    savedContent: `interface MetricsCardProps {
  label: string;
  value: number | string;
  accent?: string;
  delta?: string;
}

export function MetricsCard({
  label,
  value,
  accent = '#2DD4BF',
  delta,
}: MetricsCardProps) {
  return (
    <section
      style={{
        border: '1px solid #28383F',
        background: '#151F28',
        borderRadius: 8,
        padding: '10px 12px',
      }}
    >
      <div style={{ color: '#94A3B8', fontSize: 11 }}>{label}</div>
      <div style={{ color: '#E8F0F3', fontSize: 20, fontWeight: 600 }}>
        {value}
      </div>
      {delta && <span style={{ color: accent, fontSize: 11 }}>{delta}</span>}
    </section>
  );
}
`,
  },
  'backend/orchestrator.py': {
    path: 'backend/orchestrator.py',
    name: 'orchestrator.py',
    language: 'python',
    isDemoSample: true,
    content: `"""
Demo Python Backend Contract (Placeholder)
Replace MockStudioEngine in the UI with HTTP/SSE calls to this service later.
"""

from dataclasses import dataclass
from typing import Literal


AgentMode = Literal["chat", "plan", "build"]


@dataclass
class TaskRequest:
    prompt: str
    mode: AgentMode
    model_id: str
    auto_approve: bool = False


def plan_execution(request: TaskRequest) -> list[str]:
    if request.mode == "plan":
        return [
            "Inspect workspace AST",
            "Generate read-only architecture steps",
            "Estimate token budget",
        ]
    return [
        "Analyze context & constraints",
        "Propose scoped patch diff",
        "Run simulated static checks",
    ]
`,
    savedContent: `"""
Demo Python Backend Contract (Placeholder)
Replace MockStudioEngine in the UI with HTTP/SSE calls to this service later.
"""

from dataclasses import dataclass
from typing import Literal


AgentMode = Literal["chat", "plan", "build"]


@dataclass
class TaskRequest:
    prompt: str
    mode: AgentMode
    model_id: str
    auto_approve: bool = False


def plan_execution(request: TaskRequest) -> list[str]:
    if request.mode == "plan":
        return [
            "Inspect workspace AST",
            "Generate read-only architecture steps",
            "Estimate token budget",
        ]
    return [
        "Analyze context & constraints",
        "Propose scoped patch diff",
        "Run simulated static checks",
    ]
`,
  },
  'package.json': {
    path: 'package.json',
    name: 'package.json',
    language: 'json',
    isDemoSample: true,
    content: `{
  "name": "yok-ai-demo-workspace",
  "version": "2.0.0-demo",
  "private": true,
  "scripts": {
    "dev": "vite",
    "typecheck": "tsc --noEmit",
    "test": "vitest run"
  }
}
`,
    savedContent: `{
  "name": "yok-ai-demo-workspace",
  "version": "2.0.0-demo",
  "private": true,
  "scripts": {
    "dev": "vite",
    "typecheck": "tsc --noEmit",
    "test": "vitest run"
  }
}
`,
  },
  'README.md': {
    path: 'README.md',
    name: 'README.md',
    language: 'markdown',
    isDemoSample: true,
    content: `# YOK-AI Demo Workspace (Simulated)

This virtual workspace is part of the **YOK-AI 2.0 Studio** standalone UI prototype.

- All AI outputs, plans, diffs, terminal sessions, and telemetry are **demo simulations**.
- No real backend, Ollama runtime, or shell execution is attached.
- Edit any file in Monaco, test **Chat / Plan / Build** modes, or review proposed diffs in the Diff Reviewer.
`,
    savedContent: `# YOK-AI Demo Workspace (Simulated)

This virtual workspace is part of the **YOK-AI 2.0 Studio** standalone UI prototype.

- All AI outputs, plans, diffs, terminal sessions, and telemetry are **demo simulations**.
- No real backend, Ollama runtime, or shell execution is attached.
- Edit any file in Monaco, test **Chat / Plan / Build** modes, or review proposed diffs in the Diff Reviewer.
`,
  },
};

export function buildFileTree(files: Record<string, VirtualFile>): FileTreeNode[] {
  const root: FileTreeNode[] = [];

  const ensureFolder = (
    nodes: FileTreeNode[],
    name: string,
    fullPath: string
  ): FileTreeNode => {
    let existing = nodes.find((n) => n.type === 'folder' && n.path === fullPath);
    if (!existing) {
      existing = {
        id: `folder:${fullPath}`,
        name,
        path: fullPath,
        type: 'folder',
        children: [],
      };
      nodes.push(existing);
    }
    return existing;
  };

  const sortedPaths = Object.keys(files).sort((a, b) => a.localeCompare(b));
  for (const filePath of sortedPaths) {
    const file = files[filePath];
    const parts = filePath.split('/');
    let currentList = root;
    let accum = '';
    for (let i = 0; i < parts.length; i++) {
      const part = parts[i];
      accum = accum ? `${accum}/${part}` : part;
      if (i === parts.length - 1) {
        currentList.push({
          id: `file:${filePath}`,
          name: part,
          path: filePath,
          type: 'file',
          language: file.language,
        });
      } else {
        const folder = ensureFolder(currentList, part, accum);
        currentList = folder.children!;
      }
    }
  }

  const sortNodes = (nodes: FileTreeNode[]) => {
    nodes.sort((a, b) => {
      if (a.type !== b.type) return a.type === 'folder' ? -1 : 1;
      return a.name.localeCompare(b.name);
    });
    for (const n of nodes) {
      if (n.children) sortNodes(n.children);
    }
  };
  sortNodes(root);
  return root;
}

export const INITIAL_SIMULATED_MODELS: SimulatedModel[] = [
  {
    id: 'placeholder-planner',
    name: 'Planner Placeholder',
    role: 'Planner',
    providerLabel: 'Simulated',
    status: 'idle',
    latencyMs: 0,
    tokensUsed: 0,
    callsCount: 0,
    isDemo: true,
  },
  {
    id: 'placeholder-coder',
    name: 'Coder Placeholder',
    role: 'Coder',
    providerLabel: 'Simulated',
    status: 'idle',
    latencyMs: 0,
    tokensUsed: 0,
    callsCount: 0,
    isDemo: true,
  },
  {
    id: 'placeholder-reviewer',
    name: 'Reviewer Placeholder',
    role: 'Reviewer',
    providerLabel: 'Simulated',
    status: 'standby',
    latencyMs: 0,
    tokensUsed: 0,
    callsCount: 0,
    isDemo: true,
  },
];

export const INITIAL_PLAN_STEPS: PlanStep[] = [
  {
    id: 'step-1',
    title: 'Inspect workspace & typed contracts',
    detail: 'Read src/App.tsx and src/engine/agentLoop.ts (read-only scan)',
    phase: 'analyze',
    status: 'done',
    fileRef: 'src/App.tsx',
    durationMs: 180,
  },
  {
    id: 'step-2',
    title: 'Map execution telemetry & error paths',
    detail: 'Verify AgentRunner timeout & diagnostic propagation',
    phase: 'plan',
    status: 'done',
    fileRef: 'src/engine/agentLoop.ts',
    durationMs: 220,
  },
  {
    id: 'step-3',
    title: 'Prepare scoped patch for review',
    detail: 'Stage non-destructive diff with timeout guard',
    phase: 'code',
    status: 'pending',
    fileRef: 'src/engine/agentLoop.ts',
  },
  {
    id: 'step-4',
    title: 'Run simulated typecheck & validation',
    detail: 'Confirm zero regressions across virtual workspace',
    phase: 'validate',
    status: 'pending',
  },
];

export const INITIAL_TIMELINE_EVENTS: AgentTimelineEvent[] = [
  {
    id: 'evt-init-1',
    timestamp: '10:00:00',
    kind: 'system',
    agentName: 'Studio Engine',
    title: 'Initialized virtual workspace',
    detail: 'Loaded 6 sample files into browser memory.',
    status: 'success',
  },
  {
    id: 'evt-init-2',
    timestamp: '10:00:01',
    kind: 'planning',
    agentName: 'Planner Placeholder',
    title: 'Indexed workspace AST snapshot',
    detail: 'Identified TypeScript UI entrypoints and Python orchestrator contract.',
    status: 'success',
  },
];

export const INITIAL_PROBLEMS: ProblemItem[] = [
  {
    id: 'prob-1',
    severity: 'warning',
    filePath: 'src/engine/agentLoop.ts',
    line: 3,
    column: 3,
    code: 'YOK201',
    message: 'Demo hint: timeoutMs is declared on RunnerConfig but not enforced inside execute().',
    source: 'Simulated Analyzer',
  },
  {
    id: 'prob-2',
    severity: 'info',
    filePath: 'backend/orchestrator.py',
    line: 19,
    column: 1,
    code: 'YOK104',
    message: 'Demo contract: wire SSE streaming endpoint when connecting a real Python backend.',
    source: 'Contract Inspector',
  },
];

export const INITIAL_LOGS: EngineLogEntry[] = [
  {
    id: 'log-1',
    timestamp: '10:02:14.112',
    level: 'INFO',
    subsystem: 'studio.boot',
    message: 'YOK-AI 2.0 Studio prototype booted in Demo Simulation mode.',
    isDemo: true,
  },
  {
    id: 'log-2',
    timestamp: '10:02:14.245',
    level: 'DEBUG',
    subsystem: 'engine.mock',
    message: 'Registered 3 simulated model workers (Planner, Coder, Reviewer).',
    isDemo: true,
  },
  {
    id: 'log-3',
    timestamp: '10:02:15.004',
    level: 'INFO',
    subsystem: 'vfs.snapshot',
    message: 'Hydrated 6 demo files; LocalStorage persistence ready.',
    isDemo: true,
  },
];

export const INITIAL_OUTPUT_LINES: OutputLine[] = [
  {
    id: 'out-1',
    timestamp: '10:02:14',
    channel: 'Agent',
    text: '[DEMO ENGINE] Ready. Select Chat, Plan, or Build below to simulate an AI workflow.',
    tone: 'accent',
  },
  {
    id: 'out-2',
    timestamp: '10:02:15',
    channel: 'Validator',
    text: '[DEMO VALIDATOR] Baseline check: 0 errors, 1 warning, 1 info across 6 demo files.',
    tone: 'normal',
  },
];

export const INITIAL_DIFFS: MockDiffProposal[] = [];

export const INITIAL_TELEMETRY: TelemetrySnapshot = {
  totalPromptTokens: 0,
  totalCompletionTokens: 0,
  totalCalls: 0,
  avgLatencyMs: 0,
  estimatedCostLabel: 'Demo Simulation',
  callHistory: [],
};

export const INITIAL_SESSIONS: ChatSession[] = [
  {
    id: 'session-welcome',
    title: 'New Session',
    createdAt: '10:00:00',
    updatedAt: '10:00:00',
    messages: [],
  },
];
