export interface StructuredAgentEvent {
  id: string;
  seq: number;
  timestamp: string;
  agent: string;
  event_type:
    | 'status'
    | 'chat_started'
    | 'chat_completed'
    | 'chat_cancelled'
    | 'chat_error'
    | 'file_read'
    | 'file_saved'
    | 'workspace_changed'
    | 'mode_unavailable'
    | 'plan_started'
    | 'plan_ready'
    | 'build_started'
    | 'role_routed'
    | 'orchestrator_dispatch'
    | 'planner_telemetry'
    | 'generation_telemetry'
    | 'tool_started'
    | 'tool_result'
    | 'approval_required'
    | 'approval_resolved'
    | 'file_diff'
    | 'terminal_line'
    | 'run_completed'
    | 'run_partial'
    | 'run_cancelled'
    | 'run_failed';
  summary: string;
  phase: string;
  detail?: string | null;
  data?: Record<string, unknown>;
}

export interface HealthResponse {
  status: 'ok';
  service: string;
  version: string;
  phase: string;
  workspace_path: string;
  ollama_url: string;
  configured_default_model: string;
}

export interface OllamaStatusResponse {
  connected: boolean;
  base_url: string;
  installed_models: string[];
  error?: string | null;
}

export interface ModelSummary {
  id: string;
  name: string;
  provider: string;
  is_cloud: boolean;
  installed: boolean;
  size_bytes?: number | null;
  modified_at?: string | null;
  roles: string[];
}

export interface RoleAssignmentInfo {
  provider: string;
  model: string;
  is_cloud: string;
  implemented?: string;
  implementation_level?: string;
  readiness_status?: string;
  config_enabled?: string;
  model_available?: string;
  cloud_policy?: string;
  execution_mechanism?: string;
  live_state?: string;
}

export interface RegisteredAgentStatusPayload {
  agent_id: string;
  name: string;
  role: string;
  kind: 'diagnostic' | 'production_specialist' | 'pipeline_worker';
  implemented: boolean;
  registered_in_default_registry: boolean;
  state: string;
  enabled: boolean;
  capabilities: string[];
  allowed_tools: string[];
  execution_mechanism: string;
}

export interface RoleCapabilityPayload {
  role: string;
  provider: string;
  model: string;
  role_source: string;
  model_source: string;
  is_cloud: boolean;
  implemented: boolean;
  implementation_level: 'implemented' | 'partial_cloud_only' | 'not_implemented';
  config_enabled: boolean;
  model_available?: boolean | null;
  global_cloud_enabled: boolean;
  effective_cloud_allowed: boolean;
  cloud_policy: string;
  execution_mechanism: string;
  live_state: 'idle' | 'executing';
  live_run_id?: string | null;
  readiness_status:
    | 'IMPLEMENTED'
    | 'CONFIGURED_ONLY'
    | 'DISABLED'
    | 'UNAVAILABLE'
    | 'NOT_IMPLEMENTED'
    | 'NOT_VERIFIED';
}

export interface LocalModelRoleGroupPayload {
  provider: string;
  model: string;
  installed?: boolean | null;
  roles: string[];
  implemented_roles: string[];
  configured_only_roles: string[];
}

export interface AgentsStatusResponse {
  cli_source_path: string;
  local_only_enforced: boolean;
  global_cloud_enabled: boolean;
  ollama_url: string;
  ollama_checked: boolean;
  ollama_connected: boolean;
  ollama_error?: string | null;
  installed_local_models: string[];
  registered_agents: RegisteredAgentStatusPayload[];
  roles: RoleCapabilityPayload[];
  local_model_groups: LocalModelRoleGroupPayload[];
  distinct_local_models_count: number;
  implemented_roles_count: number;
  operational_local_roles_count: number;
  active_run_id?: string | null;
  active_run_mode?: string | null;
  active_role?: string | null;
}

export interface ModelsResponse {
  models: ModelSummary[];
  default_model: string;
  configured_roles: Record<string, string>;
  role_assignments: Record<string, RoleAssignmentInfo>;
  ollama_connected: boolean;
  error?: string | null;
}

export interface WorkspaceInfoResponse {
  workspace_path: string;
  workspace_name: string;
  git_branch?: string | null;
  file_count: number;
}

export interface DirectoryEntry {
  name: string;
  path: string;
  kind: 'directory' | 'file';
  size_bytes?: number | null;
  language?: string | null;
}

export interface DirectoryListResponse {
  workspace_path: string;
  current_path: string;
  entries: DirectoryEntry[];
}

export interface BackendWorkspaceTreeNode {
  name: string;
  path: string;
  kind: 'directory' | 'file';
  language?: string | null;
  size_bytes?: number | null;
  children?: BackendWorkspaceTreeNode[] | null;
}

export interface WorkspaceTreeResponse {
  workspace_path: string;
  workspace_name: string;
  git_branch?: string | null;
  truncated: boolean;
  tree: BackendWorkspaceTreeNode[];
}

export interface FileReadResponse {
  path: string;
  content: string;
  size_bytes: number;
  sha256: string;
  language: string;
}

export interface FileSaveResponse {
  path: string;
  size_bytes: number;
  sha256: string;
  saved: boolean;
  created: boolean;
}

export interface ChatMessagePayload {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ChatRequestPayload {
  request_id: string;
  model?: string;
  messages: ChatMessagePayload[];
  attached_paths: string[];
  workspace_path?: string;
  temperature?: number;
  max_tokens?: number;
}

export interface ChatResponsePayload {
  request_id: string;
  model: string;
  message: ChatMessagePayload;
  thinking?: string | null;
  latency_seconds?: number | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
  events: StructuredAgentEvent[];
}

export interface CancelChatResponse {
  request_id: string;
  cancelled: boolean;
}

export interface PlanStepItem {
  id: string;
  title: string;
  detail: string;
  phase: 'analyze' | 'plan' | 'code' | 'validate' | 'debug';
  status: 'pending' | 'active' | 'done' | 'skipped' | 'error';
  file_ref?: string | null;
}

export interface PlanSummary {
  objective: string;
  technology_stack: string[];
  required_files: string[];
  required_directories: string[];
  entry_point?: string | null;
  steps: string[];
  verification_criteria: string[];
  inspected_files: string[];
  warnings: string[];
  checklist: PlanStepItem[];
  plan_markdown: string;
}

export interface RunStartResponse {
  run_id: string;
  mode: 'plan' | 'build';
  status: string;
  workspace_path: string;
  events_url: string;
}

export interface ApprovalRequestDetail {
  approval_id: string;
  run_id: string;
  operation: string;
  paths: string[];
  summary: string;
  created_at: string;
}

export interface ApprovalDecisionResponse {
  run_id: string;
  approval_id: string;
  approved: boolean;
  status: string;
}

export interface FileDiffSummary {
  id: string;
  file_path: string;
  title: string;
  summary: string;
  before_content: string;
  after_content: string;
  before_sha256?: string | null;
  after_sha256?: string | null;
  additions: number;
  deletions: number;
  commit_state: 'committed' | 'staged';
  status: 'committed' | 'pending' | 'accepted' | 'rejected';
}

export interface TerminalSessionSummary {
  session_id: string;
  title: string;
  workspace_path: string;
  workspace_name: string;
  shell: string;
  status: 'running' | 'exited';
  exit_code?: number | null;
  cols: number;
  rows: number;
  created_at: string;
  sandbox_notice: string;
}

export interface TerminalCreateResponse extends TerminalSessionSummary {
  ws_token: string;
  ws_path: string;
}

export interface TerminalListResponse {
  sessions: TerminalSessionSummary[];
  active_workspace_path: string;
}

export interface TerminalActionResponse {
  session_id: string;
  status: string;
  detail: string;
}

export interface RunCancelResponse {
  run_id: string;
  status: string;
  cancel_requested: boolean;
  message: string;
}

export interface RunStatusResponse {
  run_id: string;
  mode: 'plan' | 'build';
  status:
    | 'running'
    | 'waiting_approval'
    | 'stopping'
    | 'completed'
    | 'partial'
    | 'cancelled'
    | 'failed';
  workspace_path: string;
  verification_status?: string | null;
  final_message: string;
  cancel_requested: boolean;
  read_only_enforced: boolean;
  plan?: PlanSummary | null;
  delivery: Record<string, unknown>;
  routes: Array<Record<string, string>>;
  telemetry: Record<string, unknown>;
  diffs: FileDiffSummary[];
  pending_approval?: ApprovalRequestDetail | null;
  events: StructuredAgentEvent[];
}

export class StudioApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'StudioApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const headers = new Headers(options.headers ?? {});
  headers.set('X-YOK-Studio-Request', '1');
  if (options.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const res = await fetch(path, {
    ...options,
    headers,
  });

  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) {
        detail = body.detail;
      }
    } catch {
      // Keep HTTP status detail
    }
    throw new StudioApiError(res.status, detail);
  }

  return (await res.json()) as T;
}

export const studioApi = {
  getHealth: () => requestJson<HealthResponse>('/api/health'),

  getOllamaStatus: () =>
    requestJson<OllamaStatusResponse>('/api/ollama/status'),

  getModels: () => requestJson<ModelsResponse>('/api/models'),

  getAgents: () => requestJson<AgentsStatusResponse>('/api/agents'),

  getWorkspace: () => requestJson<WorkspaceInfoResponse>('/api/workspace'),

  selectWorkspace: (path: string) =>
    requestJson<WorkspaceInfoResponse>('/api/workspace/select', {
      method: 'POST',
      body: JSON.stringify({ path }),
    }),

  listDirectory: (path = '.') =>
    requestJson<DirectoryListResponse>(
      `/api/fs/list?path=${encodeURIComponent(path)}`
    ),

  getWorkspaceTree: () =>
    requestJson<WorkspaceTreeResponse>('/api/fs/tree'),

  readFile: (path: string) =>
    requestJson<FileReadResponse>(
      `/api/fs/file?path=${encodeURIComponent(path)}`
    ),

  saveFile: (params: {
    path: string;
    content: string;
    expectedSha256?: string;
    createIfMissing?: boolean;
  }) =>
    requestJson<FileSaveResponse>('/api/fs/file', {
      method: 'PUT',
      body: JSON.stringify({
        path: params.path,
        content: params.content,
        explicit_user_action: true,
        expected_sha256: params.expectedSha256 ?? null,
        create_if_missing: Boolean(params.createIfMissing),
      }),
    }),

  sendChat: (payload: ChatRequestPayload, signal?: AbortSignal) =>
    requestJson<ChatResponsePayload>('/api/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  cancelChat: (requestId: string) =>
    requestJson<CancelChatResponse>(
      `/api/chat/cancel/${encodeURIComponent(requestId)}`,
      { method: 'POST' }
    ),

  startPlan: (payload: { prompt: string; attached_paths: string[] }) =>
    requestJson<RunStartResponse>('/api/plan', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  startBuild: (payload: {
    prompt: string;
    approval_scope: 'manual' | 'safe-auto';
    max_steps?: number;
    quick?: boolean;
    unsaved_paths?: string[];
    original_objective?: string;
    approved_files?: string[];
  }) =>
    requestJson<RunStartResponse>('/api/build', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getRun: (runId: string) =>
    requestJson<RunStatusResponse>(`/api/runs/${encodeURIComponent(runId)}`),

  cancelRun: (runId: string) =>
    requestJson<RunCancelResponse>(
      `/api/runs/${encodeURIComponent(runId)}/cancel`,
      { method: 'POST' }
    ),

  listTerminals: () => requestJson<TerminalListResponse>('/api/terminals'),

  createTerminal: (payload?: { cols?: number; rows?: number; title?: string }) =>
    requestJson<TerminalCreateResponse>('/api/terminals', {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),

  resizeTerminal: (sessionId: string, cols: number, rows: number) =>
    requestJson<TerminalActionResponse>(
      `/api/terminals/${encodeURIComponent(sessionId)}/resize`,
      {
        method: 'POST',
        body: JSON.stringify({ cols, rows }),
      }
    ),

  interruptTerminal: (sessionId: string) =>
    requestJson<TerminalActionResponse>(
      `/api/terminals/${encodeURIComponent(sessionId)}/interrupt`,
      { method: 'POST' }
    ),

  closeTerminal: (sessionId: string) =>
    requestJson<TerminalActionResponse>(
      `/api/terminals/${encodeURIComponent(sessionId)}`,
      { method: 'DELETE' }
    ),

  buildTerminalWsUrl: (wsPath: string, wsToken: string) => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const sep = wsPath.includes('?') ? '&' : '?';
    return `${proto}//${window.location.host}${wsPath}${sep}token=${encodeURIComponent(wsToken)}`;
  },

  submitApproval: (runId: string, approvalId: string, approved: boolean) =>
    requestJson<ApprovalDecisionResponse>(
      `/api/runs/${encodeURIComponent(runId)}/approval`,
      {
        method: 'POST',
        body: JSON.stringify({ approval_id: approvalId, approved }),
      }
    ),

  async subscribeRunEvents(
    runId: string,
    onEvent: (evt: StructuredAgentEvent) => void,
    signal?: AbortSignal
  ): Promise<void> {
    const res = await fetch(
      `/api/runs/${encodeURIComponent(runId)}/events`,
      {
        headers: { 'X-YOK-Studio-Request': '1' },
        signal,
      }
    );
    if (!res.ok || !res.body) {
      throw new StudioApiError(res.status, `SSE connection failed (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? '';
      for (const block of blocks) {
        const lines = block.split(/\r?\n/);
        const dataLines: string[] = [];
        for (const line of lines) {
          if (line.startsWith('data:')) {
            dataLines.push(line.slice(5).trimStart());
          }
        }
        if (dataLines.length > 0) {
          try {
            const parsed = JSON.parse(dataLines.join('\n')) as StructuredAgentEvent;
            onEvent(parsed);
          } catch {
            // Ignore malformed keepalive or partial lines
          }
        }
      }
    }
  },
};
