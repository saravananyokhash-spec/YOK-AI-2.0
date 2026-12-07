export type AgentMode = 'chat' | 'plan' | 'build';

export type ThemeMode = 'dark' | 'light';

export type ActivityRailView =
  | 'explorer'
  | 'search'
  | 'diffs'
  | 'telemetry'
  | 'models';

export type BottomTabId = 'chat' | 'output' | 'terminal' | 'problems' | 'logs';

export type QuickActionId =
  | 'plan-task'
  | 'build-app'
  | 'fix-debug'
  | 'explain-ws'
  | 'add-feature'
  | 'run-task';

export type ApprovalScope = 'manual' | 'safe-auto';

export interface VirtualFile {
  path: string;
  name: string;
  language: string;
  content: string;
  savedContent: string;
  isDemoSample?: boolean;
}

export interface FileTreeNode {
  id: string;
  name: string;
  path: string;
  type: 'folder' | 'file';
  language?: string;
  children?: FileTreeNode[];
}

export interface SimulatedModel {
  id: string;
  name: string;
  role: string;
  providerLabel: string;
  status: 'idle' | 'thinking' | 'streaming' | 'standby';
  latencyMs: number;
  tokensUsed: number;
  callsCount: number;
  isDemo: boolean;
}

export interface PlanStep {
  id: string;
  title: string;
  detail: string;
  phase: 'analyze' | 'plan' | 'code' | 'validate' | 'debug';
  status: 'pending' | 'active' | 'done' | 'skipped' | 'error';
  fileRef?: string;
  durationMs?: number;
}

export interface AgentTimelineEvent {
  id: string;
  timestamp: string;
  kind: 'planning' | 'coding' | 'validation' | 'debugging' | 'system';
  agentName: string;
  title: string;
  detail: string;
  status: 'running' | 'success' | 'warning' | 'error';
}

export interface MockDiffProposal {
  id: string;
  filePath: string;
  title: string;
  summary: string;
  originalContent: string;
  proposedContent: string;
  commitState?: 'committed' | 'staged';
  status: 'committed' | 'pending' | 'accepted' | 'rejected';
  createdAt: string;
  createdByModel: string;
  additions: number;
  deletions: number;
}

export interface ProblemItem {
  id: string;
  severity: 'error' | 'warning' | 'info';
  filePath: string;
  line: number;
  column: number;
  code: string;
  message: string;
  source: string;
}

export interface EngineLogEntry {
  id: string;
  timestamp: string;
  level: 'INFO' | 'WARN' | 'DEBUG' | 'TRACE' | 'ERROR';
  subsystem: string;
  message: string;
  isDemo: boolean;
}

export interface OutputLine {
  id: string;
  timestamp: string;
  channel: 'Agent' | 'Validator' | 'Build' | 'System';
  text: string;
  tone?: 'normal' | 'accent' | 'success' | 'warning' | 'error';
}

export interface ChatAttachment {
  id: string;
  type: 'file' | 'snippet';
  label: string;
  path?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  mode: AgentMode;
  content: string;
  timestamp: string;
  modelId?: string;
  attachments?: ChatAttachment[];
  status?: 'streaming' | 'complete' | 'stopped' | 'error';
  diffId?: string;
  stepsSummary?: string[];
  tokenEstimate?: number;
  planPrompt?: string;
  planObjective?: string;
  planFiles?: string[];
}

export interface ChatSession {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessage[];
}

export interface TelemetrySnapshot {
  totalPromptTokens: number;
  totalCompletionTokens: number;
  totalCalls: number;
  avgLatencyMs: number;
  estimatedCostLabel: string;
  callHistory: Array<{
    id: string;
    timestamp: string;
    modelName: string;
    mode: AgentMode;
    promptTokens: number;
    completionTokens: number;
    latencyMs: number;
    status: 'ok' | 'stopped';
  }>;
}

export interface StudioPreferences {
  theme: ThemeMode;
  explorerCollapsed: boolean;
  explorerWidth: number;
  agentPanelCollapsed: boolean;
  agentPanelWidth: number;
  bottomPanelCollapsed: boolean;
  bottomPanelHeight: number;
  activeActivityView: ActivityRailView;
  activeBottomTab: BottomTabId;
  activeMode: AgentMode;
  selectedModelId: string;
  approvalScope: ApprovalScope;
  showMinimap: boolean;
  wordWrap: boolean;
}

export interface EngineRunRequest {
  prompt: string;
  mode: AgentMode;
  modelId: string;
  attachments: ChatAttachment[];
  approvalScope: ApprovalScope;
  activeFilePath: string | null;
  files: Record<string, VirtualFile>;
  quickAction?: QuickActionId;
}

export interface EngineCallbacks {
  onTokenChunk: (chunk: string) => void;
  onPlanUpdate: (steps: PlanStep[]) => void;
  onTimelineEvent: (event: AgentTimelineEvent) => void;
  onOutputLine: (line: OutputLine) => void;
  onLogEntry: (entry: EngineLogEntry) => void;
  onProblemsUpdate: (problems: ProblemItem[]) => void;
  onDiffProposed: (diff: MockDiffProposal) => void;
  onModelStateChange: (
    modelId: string,
    patch: Partial<SimulatedModel>
  ) => void;
  onTelemetryCall: (
    call: TelemetrySnapshot['callHistory'][number]
  ) => void;
  onTerminalEcho: (text: string) => void;
  onComplete: (finalMeta: {
    status: 'complete' | 'stopped';
    diffId?: string;
    tokenEstimate: number;
  }) => void;
}

/**
 * Contract for the Studio Engine Service.
 * A future Python/FastAPI or WebSocket backend can implement this exact interface.
 */
export interface StudioEngineService {
  readonly isSimulated: true;
  readonly engineLabel: string;
  getModels(): SimulatedModel[];
  runPrompt(
    request: EngineRunRequest,
    callbacks: EngineCallbacks
  ): { cancel: () => void };
}
