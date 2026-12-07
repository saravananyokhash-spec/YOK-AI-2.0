import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import './App.css';
import { ActivityRail } from './components/ActivityRail';
import { AgentCollabPanel } from './components/AgentCollabPanel';
import { BottomPanel } from './components/BottomPanel';
import {
  CommandPalette,
  type PaletteCommand,
} from './components/CommandPalette';
import { EditorArea } from './components/EditorArea';
import { LeftSidebar } from './components/LeftSidebar';
import { StatusBar } from './components/StatusBar';
import type { TerminalPanelHandle } from './components/TerminalPanel';
import { TopBar } from './components/TopBar';
import { DEFAULT_PREFERENCES, INITIAL_SESSIONS } from './data/demoWorkspace';
import {
  type AgentsStatusResponse,
  type ApprovalRequestDetail,
  type BackendWorkspaceTreeNode,
  type ChatMessagePayload,
  type FileDiffSummary,
  type PlanSummary,
  type RoleAssignmentInfo,
  type StructuredAgentEvent,
  type WorkspaceInfoResponse,
  studioApi,
} from './services/studioApi';
import type {
  ActivityRailView,
  AgentMode,
  AgentTimelineEvent,
  ChatAttachment,
  ChatMessage,
  ChatSession,
  EngineLogEntry,
  FileTreeNode,
  MockDiffProposal,
  OutputLine,
  PlanStep,
  ProblemItem,
  QuickActionId,
  SimulatedModel,
  StudioPreferences,
  TelemetrySnapshot,
  VirtualFile,
} from './types/studio';
import {
  clearStudioStorage,
  loadFromStorage,
  saveToStorage,
} from './utils/storage';

const INITIAL_STUDIO_PREFERENCES: StudioPreferences = {
  ...DEFAULT_PREFERENCES,
  activeMode: 'chat',
  selectedModelId: '',
};

const EMPTY_TELEMETRY: TelemetrySnapshot = {
  totalPromptTokens: 0,
  totalCompletionTokens: 0,
  totalCalls: 0,
  avgLatencyMs: 0,
  estimatedCostLabel: 'Local Ollama ($0.00)',
  callHistory: [],
};

function inferLanguage(path: string): string {
  if (path.endsWith('.ts') || path.endsWith('.tsx')) return 'typescript';
  if (path.endsWith('.js') || path.endsWith('.jsx')) return 'javascript';
  if (path.endsWith('.py')) return 'python';
  if (path.endsWith('.json')) return 'json';
  if (path.endsWith('.toml')) return 'toml';
  if (path.endsWith('.md')) return 'markdown';
  if (path.endsWith('.css')) return 'css';
  if (path.endsWith('.html')) return 'html';
  return 'plaintext';
}

function nowTime(): string {
  return new Date().toTimeString().slice(0, 8);
}

function convertBackendTree(nodes: BackendWorkspaceTreeNode[]): FileTreeNode[] {
  return nodes.map((node) => ({
    id: node.path,
    name: node.name,
    path: node.path,
    type: node.kind === 'directory' ? 'folder' : 'file',
    children: node.children ? convertBackendTree(node.children) : undefined,
  }));
}

function flattenWorkspacePaths(nodes: BackendWorkspaceTreeNode[]): string[] {
  const out: string[] = [];
  const walk = (items: BackendWorkspaceTreeNode[]) => {
    for (const item of items) {
      if (item.kind === 'file') {
        out.push(item.path);
      } else if (item.children) {
        walk(item.children);
      }
    }
  };
  walk(nodes);
  return out.sort();
}

function mapStructuredEventToTimeline(
  evt: StructuredAgentEvent
): AgentTimelineEvent {
  const kind: AgentTimelineEvent['kind'] =
    evt.event_type === 'file_read' ||
    evt.event_type === 'file_saved' ||
    evt.event_type === 'file_diff' ||
    evt.event_type === 'tool_started' ||
    evt.event_type === 'tool_result'
      ? 'coding'
      : evt.event_type === 'plan_started' ||
          evt.event_type === 'plan_ready' ||
          evt.event_type === 'role_routed' ||
          evt.event_type === 'planner_telemetry'
        ? 'planning'
        : 'system';
  const status: AgentTimelineEvent['status'] =
    evt.event_type === 'chat_error' ||
    evt.event_type === 'chat_cancelled' ||
    evt.event_type === 'run_failed' ||
    evt.event_type === 'run_cancelled'
      ? 'error'
      : evt.event_type === 'mode_unavailable' ||
          evt.event_type === 'approval_required' ||
          evt.event_type === 'run_partial'
        ? 'warning'
        : 'success';
  return {
    id: evt.id,
    timestamp: evt.timestamp.slice(11, 19) || nowTime(),
    kind,
    agentName: evt.agent,
    title: evt.summary,
    detail: evt.detail ?? '',
    status,
  };
}

function mapDiffSummary(d: FileDiffSummary): MockDiffProposal {
  return {
    id: d.id,
    filePath: d.file_path,
    title: d.title,
    summary: d.summary,
    originalContent: d.before_content,
    proposedContent: d.after_content,
    commitState: d.commit_state,
    status: d.status,
    createdAt: nowTime(),
    createdByModel: 'YOK-AI Agent',
    additions: d.additions,
    deletions: d.deletions,
  };
}

function formatBuildSummaryMarkdown(
  verificationStatus: string | null | undefined,
  finalMessage: string,
  delivery: Record<string, unknown>,
  diffs: FileDiffSummary[]
): string {
  const lines: string[] = [];
  if (verificationStatus) {
    lines.push(`**Status:** \`${verificationStatus}\``);
  }
  if (finalMessage.trim()) {
    lines.push(finalMessage.trim());
  }
  const deliveryFiles = Array.isArray(delivery.files)
    ? (delivery.files as string[])
    : [];
  const changed =
    deliveryFiles.length > 0 ? deliveryFiles : diffs.map((d) => d.file_path);
  if (changed.length > 0) {
    lines.push(
      `**Modified / Generated Files:** ${changed.map((f) => `\`${f}\``).join(', ')}`
    );
  }
  if (typeof delivery.entry_point === 'string' && delivery.entry_point) {
    lines.push(`**Entry Point:** \`${delivery.entry_point}\``);
  }
  if (
    typeof delivery.manual_run_instructions === 'string' &&
    delivery.manual_run_instructions
  ) {
    lines.push(`**Manual Run:** \`${delivery.manual_run_instructions}\``);
  }
  if (typeof delivery.runtime_verification === 'string') {
    lines.push(`**Runtime Verification:** ${delivery.runtime_verification}`);
  }
  const warnings = Array.isArray(delivery.warnings)
    ? (delivery.warnings as string[])
    : [];
  if (warnings.length > 0) {
    lines.push(`**Warnings:** ${warnings.join('; ')}`);
  }
  return lines.join('\n\n') || 'Build execution finished.';
}

export function App() {
  const [preferences, setPreferences] = useState<StudioPreferences>(() =>
    loadFromStorage('studio_v2_preferences', INITIAL_STUDIO_PREFERENCES)
  );
  const [files, setFiles] = useState<Record<string, VirtualFile>>({});
  const [fileHashes, setFileHashes] = useState<Record<string, string>>({});
  const [openTabs, setOpenTabs] = useState<string[]>([]);
  const [activeFilePath, setActiveFilePath] = useState<string | null>(null);
  const [sessions, setSessions] = useState<ChatSession[]>(() =>
    loadFromStorage('studio_v2_sessions', INITIAL_SESSIONS)
  );
  const [activeSessionId, setActiveSessionId] = useState<string>(() =>
    loadFromStorage('studio_v2_activeSessionId', INITIAL_SESSIONS[0].id)
  );

  const [workspaceInfo, setWorkspaceInfo] = useState<WorkspaceInfoResponse>({
    workspace_path: '',
    workspace_name: 'Connecting...',
    git_branch: null,
    file_count: 0,
  });
  const [treeNodes, setTreeNodes] = useState<FileTreeNode[]>([]);
  const [workspacePaths, setWorkspacePaths] = useState<string[]>([]);
  const [backendConnected, setBackendConnected] = useState(false);
  const [ollamaConnected, setOllamaConnected] = useState(false);

  const [models, setModels] = useState<SimulatedModel[]>([]);
  const [roleAssignments, setRoleAssignments] = useState<
    Record<string, RoleAssignmentInfo>
  >({});
  const [agentStatus, setAgentStatus] = useState<AgentsStatusResponse | null>(
    null
  );
  const [executionStrategy, setExecutionStrategy] = useState<string | null>(
    null
  );
  const [activeRoleText, setActiveRoleText] = useState<string | null>(null);
  const [verificationStatus, setVerificationStatus] = useState<string | null>(
    null
  );
  const [planSteps, setPlanSteps] = useState<PlanStep[]>([]);
  const [timeline, setTimeline] = useState<AgentTimelineEvent[]>([]);
  const [problems] = useState<ProblemItem[]>([]);
  const [logs, setLogs] = useState<EngineLogEntry[]>([]);
  const [outputLines, setOutputLines] = useState<OutputLine[]>([]);
  const [diffs, setDiffs] = useState<MockDiffProposal[]>([]);
  const [activeDiffId, setActiveDiffId] = useState<string | null>(null);
  const [editorViewMode, setEditorViewMode] = useState<'code' | 'diff'>('code');
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>(EMPTY_TELEMETRY);
  const [cursorPos, setCursorPos] = useState({ line: 1, column: 1 });
  const [jumpToLine, setJumpToLine] = useState<{
    path: string;
    line: number;
    nonce: number;
  } | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isStopping, setIsStopping] = useState(false);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [pendingApproval, setPendingApproval] =
    useState<ApprovalRequestDetail | null>(null);

  const activeRunCancelRef = useRef<(() => void) | null>(null);
  const terminalPanelRef = useRef<TerminalPanelHandle | null>(null);
  const filesRef = useRef(files);
  const dragStateRef = useRef<{
    kind: 'explorer' | 'agent' | 'bottom' | null;
    startPos: number;
    startSize: number;
  }>({ kind: null, startPos: 0, startSize: 0 });

  useEffect(() => {
    filesRef.current = files;
  }, [files]);

  const appendLog = useCallback(
    (
      level: EngineLogEntry['level'],
      subsystem: string,
      message: string
    ) => {
      setLogs((prev) =>
        [
          {
            id: `log-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            timestamp: nowTime(),
            level,
            subsystem,
            message,
            isDemo: false,
          },
          ...prev,
        ].slice(0, 150)
      );
    },
    []
  );

  const appendOutput = useCallback(
    (
      channel: OutputLine['channel'],
      text: string,
      tone: OutputLine['tone'] = 'normal'
    ) => {
      setOutputLines((prev) =>
        [
          ...prev,
          {
            id: `out-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            timestamp: nowTime(),
            channel,
            text,
            tone,
          },
        ].slice(-120)
      );
    },
    []
  );

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', preferences.theme);
    saveToStorage('studio_v2_preferences', preferences);
  }, [preferences]);

  useEffect(() => {
    saveToStorage('studio_v2_sessions', sessions);
  }, [sessions]);

  useEffect(() => {
    saveToStorage('studio_v2_activeSessionId', activeSessionId);
  }, [activeSessionId]);

  const handleOpenFile = useCallback(
    async (path: string) => {
      setOpenTabs((prev) => (prev.includes(path) ? prev : [...prev, path]));
      setActiveFilePath(path);
      setEditorViewMode('code');

      if (filesRef.current[path]) {
        return;
      }

      try {
        const res = await studioApi.readFile(path);
        const name = res.path.split('/').pop() ?? res.path;
        setFiles((prev) => ({
          ...prev,
          [res.path]: {
            path: res.path,
            name,
            language: res.language || inferLanguage(res.path),
            content: res.content,
            savedContent: res.content,
            isDemoSample: false,
          },
        }));
        setFileHashes((prev) => ({ ...prev, [res.path]: res.sha256 }));
        appendLog('INFO', 'studio.fs', `Opened ${res.path} (${res.size_bytes} bytes)`);
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        appendLog('ERROR', 'studio.fs', `Failed to open ${path}: ${detail}`);
        appendOutput('System', `[FS ERROR] Cannot read ${path}: ${detail}`, 'error');
      }
    },
    [appendLog, appendOutput]
  );

  const loadBackendSnapshot = useCallback(
    async (openPreferredFile = false) => {
      try {
        const [health, modelsRes, agentsRes, wsInfo, treeRes] = await Promise.all([
          studioApi.getHealth(),
          studioApi.getModels(),
          studioApi.getAgents().catch(() => null),
          studioApi.getWorkspace(),
          studioApi.getWorkspaceTree(),
        ]);

        setBackendConnected(true);
        setOllamaConnected(modelsRes.ollama_connected);
        setWorkspaceInfo(wsInfo);
        setRoleAssignments(modelsRes.role_assignments ?? {});
        if (agentsRes) {
          setAgentStatus(agentsRes);
        }

        const convertedTree = convertBackendTree(treeRes.tree);
        const flatPaths = flattenWorkspacePaths(treeRes.tree);
        setTreeNodes(convertedTree);
        setWorkspacePaths(flatPaths);

        const mappedModels: SimulatedModel[] = modelsRes.models.map((m) => ({
          id: m.id,
          name: m.name,
          role: m.roles.length > 0 ? m.roles.join(', ') : 'local ollama',
          providerLabel: 'Ollama (local)',
          status: m.installed ? 'standby' : 'idle',
          latencyMs: 0,
          tokensUsed: 0,
          callsCount: 0,
          isDemo: false,
        }));
        setModels(mappedModels);

        setPreferences((prev) => {
          const validIds = mappedModels
            .filter((m) => m.status !== 'idle')
            .map((m) => m.id);
          const fallback =
            modelsRes.default_model ||
            validIds[0] ||
            mappedModels[0]?.id ||
            '';
          const nextModel =
            prev.selectedModelId && validIds.includes(prev.selectedModelId)
              ? prev.selectedModelId
              : fallback;
          return nextModel !== prev.selectedModelId
            ? { ...prev, selectedModelId: nextModel }
            : prev;
        });

        appendLog(
          'INFO',
          'studio.api',
          `Connected to ${health.service} v${health.version} (${wsInfo.workspace_name}, ${flatPaths.length} files)`
        );

        if (openPreferredFile && flatPaths.length > 0) {
          const preferredOrder = [
            'main.py',
            'app.py',
            'src/main.py',
            'index.html',
            'README.md',
          ];
          let initialCandidate: string | undefined;
          for (const cand of preferredOrder) {
            initialCandidate = flatPaths.find(
              (p) => p.toLowerCase() === cand.toLowerCase()
            );
            if (initialCandidate) break;
          }
          initialCandidate ??= flatPaths[0];
          if (initialCandidate) {
            void handleOpenFile(initialCandidate);
          }
        }
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        setBackendConnected(false);
        setOllamaConnected(false);
        appendLog('ERROR', 'studio.api', `Backend unavailable: ${detail}`);
        appendOutput('System', `[Studio API Error] ${detail}`, 'error');
      }
    },
    [appendLog, appendOutput, handleOpenFile]
  );

  // Safely reload workspace tree & clean open tabs while protecting unsaved edits
  const refreshWorkspaceSafely = useCallback(
    async (touchedPaths: string[] = []) => {
      await loadBackendSnapshot(false);
      const currentFiles = filesRef.current;
      const openKeys = Object.keys(currentFiles);
      const toCheck = Array.from(
        new Set([...openKeys, ...touchedPaths])
      ).filter((p) => Boolean(currentFiles[p]));

      for (const path of toCheck) {
        const vf = currentFiles[path];
        if (!vf) continue;
        const hasUnsavedUserEdits = vf.content !== vf.savedContent;
        if (hasUnsavedUserEdits) {
          appendLog(
            'WARN',
            'studio.fs',
            `Preserved unsaved editor changes in '${path}' after workspace update.`
          );
          appendOutput(
            'System',
            `[Conflict Guard] Preserved unsaved user edits in ${path}; revert tab to view disk version.`,
            'warning'
          );
          continue;
        }
        try {
          const fresh = await studioApi.readFile(path);
          setFiles((prev) => {
            const cur = prev[path];
            if (!cur || cur.content !== cur.savedContent) return prev;
            return {
              ...prev,
              [path]: {
                ...cur,
                content: fresh.content,
                savedContent: fresh.content,
                language: fresh.language || cur.language,
              },
            };
          });
          setFileHashes((prev) => ({ ...prev, [path]: fresh.sha256 }));
        } catch {
          // File may have been deleted or ignored cleanly
        }
      }
    },
    [appendLog, appendOutput, loadBackendSnapshot]
  );

  useEffect(() => {
    const id = window.setTimeout(() => {
      void loadBackendSnapshot(true);
    }, 0);
    return () => window.clearTimeout(id);
    // Run once on initial mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleRefreshTree = useCallback(async () => {
    await refreshWorkspaceSafely();
  }, [refreshWorkspaceSafely]);

  const handleSelectWorkspace = useCallback(
    async (path: string) => {
      try {
        const ws = await studioApi.selectWorkspace(path);
        setFiles({});
        setFileHashes({});
        setOpenTabs([]);
        setActiveFilePath(null);
        setDiffs([]);
        setActiveDiffId(null);
        setPlanSteps([]);
        setWorkspaceInfo(ws);
        setTimeline((prev) => [
          {
            id: `evt-ws-${Date.now()}`,
            timestamp: nowTime(),
            kind: 'system',
            agentName: 'Workspace Manager',
            title: `Switched workspace to ${ws.workspace_name}`,
            detail: ws.workspace_path,
            status: 'success',
          },
          ...prev,
        ]);
        await loadBackendSnapshot(true);
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        appendLog('ERROR', 'studio.workspace', detail);
        appendOutput('System', `[Workspace Error] ${detail}`, 'error');
      }
    },
    [appendLog, appendOutput, loadBackendSnapshot]
  );

  const handleCloseTab = useCallback(
    (path: string) => {
      setOpenTabs((prev) => {
        const next = prev.filter((t) => t !== path);
        if (activeFilePath === path) {
          setActiveFilePath(next.at(-1) ?? null);
        }
        return next;
      });
    },
    [activeFilePath]
  );

  const handleSaveFile = useCallback(
    async (path: string) => {
      const vf = files[path];
      if (!vf) return;
      try {
        const res = await studioApi.saveFile({
          path,
          content: vf.content,
          expectedSha256: fileHashes[path],
          createIfMissing: !fileHashes[path],
        });
        setFiles((prev) => {
          const cur = prev[path];
          if (!cur) return prev;
          return { ...prev, [path]: { ...cur, savedContent: vf.content } };
        });
        setFileHashes((prev) => ({ ...prev, [path]: res.sha256 }));
        appendLog(
          'INFO',
          'studio.fs',
          `Saved ${res.path} (sha256=${res.sha256.slice(0, 8)})`
        );
        appendOutput('System', `[Saved] ${res.path} written to disk.`, 'success');
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        appendLog('ERROR', 'studio.fs', `Save failed for ${path}: ${detail}`);
        appendOutput('System', `[Save Error] ${path}: ${detail}`, 'error');
      }
    },
    [files, fileHashes, appendLog, appendOutput]
  );

  const handleRunActiveFile = useCallback(
    async (path: string) => {
      const lower = path.toLowerCase();
      let cmd: string | null = null;
      if (lower.endsWith('.py') || lower.endsWith('.pyw')) {
        cmd = `python "${path}"`;
      } else if (
        lower.endsWith('.js') ||
        lower.endsWith('.mjs') ||
        lower.endsWith('.cjs')
      ) {
        cmd = `node "${path}"`;
      } else if (lower.endsWith('.ps1')) {
        const psRel = path.replace(/\//g, '\\');
        cmd = `& ".\\${psRel}"`;
      }
      if (!cmd) return;

      const vf = filesRef.current[path];
      if (vf && vf.content !== vf.savedContent) {
        await handleSaveFile(path);
      }

      setPreferences((p) => ({
        ...p,
        bottomPanelCollapsed: false,
        activeBottomTab: 'terminal',
      }));
      await terminalPanelRef.current?.runCommandInWorkspace(
        cmd,
        workspaceInfo.workspace_path
      );
    },
    [handleSaveFile, workspaceInfo.workspace_path]
  );

  const handleRevertFile = useCallback(async (path: string) => {
    try {
      const res = await studioApi.readFile(path);
      const name = res.path.split('/').pop() ?? res.path;
      setFiles((prev) => ({
        ...prev,
        [res.path]: {
          path: res.path,
          name,
          language: res.language || inferLanguage(res.path),
          content: res.content,
          savedContent: res.content,
          isDemoSample: false,
        },
      }));
      setFileHashes((prev) => ({ ...prev, [res.path]: res.sha256 }));
    } catch {
      setFiles((prev) => {
        const f = prev[path];
        if (!f) return prev;
        return { ...prev, [path]: { ...f, content: f.savedContent } };
      });
    }
  }, []);

  const handleCreateFile = useCallback(
    async (path: string) => {
      const clean = path.trim().replace(/^[/\\]+/, '');
      if (!clean) return;
      try {
        const res = await studioApi.saveFile({
          path: clean,
          content: '',
          createIfMissing: true,
        });
        const name = res.path.split('/').pop() ?? res.path;
        setFiles((prev) => ({
          ...prev,
          [res.path]: {
            path: res.path,
            name,
            language: inferLanguage(res.path),
            content: '',
            savedContent: '',
            isDemoSample: false,
          },
        }));
        setFileHashes((prev) => ({ ...prev, [res.path]: res.sha256 }));
        setOpenTabs((prev) =>
          prev.includes(res.path) ? prev : [...prev, res.path]
        );
        setActiveFilePath(res.path);
        setEditorViewMode('code');
        await loadBackendSnapshot(false);
        appendOutput('System', `[Created] ${res.path}`, 'success');
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        appendLog('ERROR', 'studio.fs', `Create failed for ${clean}: ${detail}`);
        appendOutput('System', `[Create Error] ${clean}: ${detail}`, 'error');
      }
    },
    [appendLog, appendOutput, loadBackendSnapshot]
  );

  // Only staged candidates may be accepted/rejected; committed changes remain read-only
  const handleAcceptDiff = useCallback((_diffId: string) => {}, []);
  const handleRejectDiff = useCallback((_diffId: string) => {}, []);

  // Global keyboard shortcuts (Ctrl+K, Ctrl+S)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
        e.preventDefault();
        if (activeFilePath) void handleSaveFile(activeFilePath);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeFilePath, handleSaveFile]);

  // Panel resize mouse handlers
  useEffect(() => {
    const onMouseMove = (e: MouseEvent) => {
      const st = dragStateRef.current;
      if (!st.kind) return;
      if (st.kind === 'explorer') {
        const next = Math.min(
          420,
          Math.max(180, st.startSize + (e.clientX - st.startPos))
        );
        setPreferences((p) => ({ ...p, explorerWidth: next }));
      } else if (st.kind === 'agent') {
        const next = Math.min(
          480,
          Math.max(240, st.startSize - (e.clientX - st.startPos))
        );
        setPreferences((p) => ({ ...p, agentPanelWidth: next }));
      } else if (st.kind === 'bottom') {
        const next = Math.min(
          Math.max(150, window.innerHeight * 0.65),
          Math.max(150, st.startSize - (e.clientY - st.startPos))
        );
        setPreferences((p) => ({ ...p, bottomPanelHeight: next }));
      }
    };

    const onMouseUp = () => {
      dragStateRef.current.kind = null;
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };

    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup', onMouseUp);
    return () => {
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
    };
  }, []);

  const startResize = (
    kind: 'explorer' | 'agent' | 'bottom',
    clientPos: number,
    currentSize: number
  ) => {
    dragStateRef.current = { kind, startPos: clientPos, startSize: currentSize };
    document.body.style.cursor = kind === 'bottom' ? 'row-resize' : 'col-resize';
    document.body.style.userSelect = 'none';
  };

  const recordTelemetryCall = useCallback(
    (
      id: string,
      modelName: string,
      mode: AgentMode,
      promptTokens: number,
      completionTokens: number,
      latencyMs: number,
      status: 'ok' | 'stopped'
    ) => {
      setTelemetry((prev) => {
        const nextCalls = prev.totalCalls + 1;
        const nextHistory = [
          {
            id,
            timestamp: nowTime(),
            modelName,
            mode,
            promptTokens,
            completionTokens,
            latencyMs,
            status,
          },
          ...prev.callHistory,
        ].slice(0, 30);
        const avgLatencyMs = Math.round(
          nextHistory.reduce((acc, c) => acc + c.latencyMs, 0) /
            nextHistory.length
        );
        return {
          ...prev,
          totalPromptTokens: prev.totalPromptTokens + promptTokens,
          totalCompletionTokens:
            prev.totalCompletionTokens + completionTokens,
          totalCalls: nextCalls,
          avgLatencyMs,
          callHistory: nextHistory,
        };
      });
    },
    []
  );

  const handleRunModeExecution = useCallback(
    async (
      mode: 'plan' | 'build',
      prompt: string,
      attachedPaths: string[],
      sessionId: string,
      assistantMsgId: string,
      buildOptions?: {
        approvedFiles?: string[];
        originalObjective?: string;
      }
    ) => {
      const sseController = new AbortController();
      let currentRunId = '';
      setExecutionStrategy(null);
      setActiveRoleText(null);
      setVerificationStatus(mode === 'plan' ? 'PLANNING' : 'RUNNING');
      if (mode === 'build' && !buildOptions?.approvedFiles?.length) {
        setPlanSteps([]);
      }

      try {
        const startRes =
          mode === 'plan'
            ? await studioApi.startPlan({
                prompt,
                attached_paths: attachedPaths,
              })
            : await studioApi.startBuild({
                prompt,
                approval_scope: preferences.approvalScope,
                unsaved_paths: Object.values(filesRef.current)
                  .filter((f) => f.content !== f.savedContent)
                  .map((f) => f.path),
                approved_files: buildOptions?.approvedFiles,
                original_objective: buildOptions?.originalObjective,
              });

        currentRunId = startRes.run_id;
        setActiveRunId(currentRunId);

        activeRunCancelRef.current = () => {
          setIsStopping(true);
          void studioApi.cancelRun(currentRunId).catch(() => {});
        };

        await studioApi.subscribeRunEvents(
          currentRunId,
          (evt) => {
            setTimeline((prev) =>
              [mapStructuredEventToTimeline(evt), ...prev].slice(0, 80)
            );
            const data = evt.data ?? {};

            if (evt.event_type === 'role_routed') {
              const r = String(data.role ?? '');
              const mdl = String(data.model ?? '');
              if (r) setActiveRoleText(`${r} (${mdl})`);
            }

            if (evt.event_type === 'orchestrator_dispatch') {
              const strat = String(data.strategy ?? 'COHERENT');
              const dispatches = Number(data.dispatch_count ?? 1);
              setExecutionStrategy(`${strat} (${dispatches} dispatch)`);
            }

            if (evt.event_type === 'tool_started' && mode === 'build') {
              const toolName = String(data.tool ?? 'tool');
              const relPath = String(data.path ?? '');
              setPlanSteps((prev) => [
                ...prev.slice(-24),
                {
                  id: evt.id,
                  title: relPath ? `${toolName}: ${relPath}` : toolName,
                  detail: `Step ${String(data.step ?? '?')}`,
                  phase: 'code',
                  status: 'active',
                  fileRef: relPath || undefined,
                },
              ]);
            }

            if (evt.event_type === 'terminal_line' && typeof data.line === 'string') {
              appendOutput('Agent', data.line, 'normal');
            }

            if (evt.event_type === 'tool_result') {
              const ok = Boolean(data.success);
              if (mode === 'build') {
                setPlanSteps((prev) => {
                  const idx = [...prev]
                    .reverse()
                    .findIndex((s) => s.status === 'active');
                  if (idx === -1) return prev;
                  const targetIdx = prev.length - 1 - idx;
                  return prev.map((s, i) =>
                    i === targetIdx
                      ? { ...s, status: ok ? 'done' : 'error' }
                      : s
                  );
                });
              }
              appendLog(
                ok ? 'INFO' : 'WARN',
                'studio.tools',
                evt.summary
              );
            }

            if (evt.event_type === 'planner_telemetry') {
              const comp = Number(data.actual_completion_tokens ?? 0);
              const mdl = String(data.model ?? roleAssignments.architect?.model ?? 'qwen3:4b');
              if (comp > 0) {
                recordTelemetryCall(evt.id, mdl, mode, 0, comp, 0, 'ok');
              }
            }

            if (evt.event_type === 'generation_telemetry') {
              const pTok = Number(data.prompt_tokens ?? 0);
              const cTok = Number(data.completion_tokens ?? 0);
              const roleName = String(data.role ?? 'developer');
              const mdl =
                roleAssignments[roleName]?.model ??
                preferences.selectedModelId ??
                'ollama';
              if (pTok > 0 || cTok > 0) {
                recordTelemetryCall(evt.id, mdl, mode, pTok, cTok, 0, 'ok');
              }
            }

            if (evt.event_type === 'approval_required') {
              setPendingApproval(data as unknown as ApprovalRequestDetail);
              appendOutput('Agent', `[Approval Required] ${evt.summary}`, 'warning');
            }

            if (evt.event_type === 'approval_resolved') {
              setPendingApproval(null);
              appendOutput(
                'Agent',
                evt.summary,
                data.approved ? 'success' : 'warning'
              );
            }

            if (evt.event_type === 'plan_ready' && data.plan) {
              const planObj = data.plan as unknown as PlanSummary;
              if (Array.isArray(planObj.checklist)) {
                setPlanSteps(planObj.checklist);
              }
            }

            if (evt.event_type === 'file_diff') {
              const mapped = mapDiffSummary(data as unknown as FileDiffSummary);
              setDiffs((prev) => [mapped, ...prev]);
              setActiveDiffId(mapped.id);
            }
          },
          sseController.signal
        );

        const finalSnap = await studioApi.getRun(currentRunId);
        setActiveRoleText(null);
        setVerificationStatus(
          finalSnap.verification_status ?? finalSnap.status.toUpperCase()
        );

        if (mode === 'plan') {
          if (finalSnap.plan) {
            setPlanSteps(finalSnap.plan.checklist ?? []);
          }
          const finalStatus =
            finalSnap.status === 'cancelled'
              ? 'stopped'
              : finalSnap.status === 'failed'
                ? 'error'
                : 'complete';
          setSessions((prev) =>
            prev.map((s) =>
              s.id === sessionId
                ? {
                    ...s,
                    messages: s.messages.map((m) =>
                      m.id === assistantMsgId
                        ? {
                            ...m,
                            content:
                              finalSnap.plan?.plan_markdown ||
                              finalSnap.final_message ||
                              'Planning finished.',
                            status: finalStatus,
                            planPrompt:
                              finalSnap.status === 'completed' ? prompt : undefined,
                            planObjective: finalSnap.plan?.objective,
                            planFiles: finalSnap.plan?.required_files,
                          }
                        : m
                    ),
                  }
                : s
            )
          );
          return;
        }

        // Build finished: update real diffs & refresh explorer/clean tabs safely
        const mappedDiffs = finalSnap.diffs.map(mapDiffSummary);
        if (mappedDiffs.length > 0) {
          setDiffs((prev) => {
            const ids = new Set(mappedDiffs.map((d) => d.id));
            return [...mappedDiffs, ...prev.filter((d) => !ids.has(d.id))];
          });
          setActiveDiffId(mappedDiffs[0].id);
        }

        const touched = finalSnap.diffs.map((d) => d.file_path);
        await refreshWorkspaceSafely(touched);

        const msgStatus =
          finalSnap.status === 'cancelled'
            ? 'stopped'
            : finalSnap.status === 'failed'
              ? 'error'
              : 'complete';

        const mdContent = formatBuildSummaryMarkdown(
          finalSnap.verification_status,
          finalSnap.final_message,
          finalSnap.delivery,
          finalSnap.diffs
        );

        setSessions((prev) =>
          prev.map((s) =>
            s.id === sessionId
              ? {
                  ...s,
                  messages: s.messages.map((m) =>
                    m.id === assistantMsgId
                      ? {
                          ...m,
                          content: mdContent,
                          status: msgStatus,
                          diffId: mappedDiffs[0]?.id,
                        }
                      : m
                  ),
                }
              : s
          )
        );
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        appendLog('ERROR', `studio.${mode}`, detail);
        appendOutput('Agent', `[${mode.toUpperCase()} Error] ${detail}`, 'error');
        setSessions((prev) =>
          prev.map((s) =>
            s.id === sessionId
              ? {
                  ...s,
                  messages: s.messages.map((m) =>
                    m.id === assistantMsgId
                      ? {
                          ...m,
                          content: `**${mode.toUpperCase()} Error:** ${detail}`,
                          status: 'error',
                        }
                      : m
                  ),
                }
              : s
          )
        );
      } finally {
        setIsStreaming(false);
        setIsStopping(false);
        setActiveRunId(null);
        setActiveRoleText(null);
        setPendingApproval(null);
        activeRunCancelRef.current = null;
        void studioApi
          .getAgents()
          .then((res) => setAgentStatus(res))
          .catch(() => {});
      }
    },
    [
      preferences.approvalScope,
      preferences.selectedModelId,
      roleAssignments,
      appendLog,
      appendOutput,
      recordTelemetryCall,
      refreshWorkspaceSafely,
    ]
  );

  const handleSendPrompt = useCallback(
    async (
      prompt: string,
      attachments: ChatAttachment[],
      _quickAction?: QuickActionId,
      modeOverride?: AgentMode,
      buildOptions?: {
        approvedFiles?: string[];
        originalObjective?: string;
      }
    ) => {
      if (isStreaming) return;

      const effectiveMode = modeOverride ?? preferences.activeMode;

      const userMsg: ChatMessage = {
        id: `msg-u-${Date.now()}`,
        role: 'user',
        mode: effectiveMode,
        content: prompt,
        timestamp: nowTime(),
        attachments,
        status: 'complete',
      };

      const assistantMsgId = `msg-a-${Date.now() + 1}`;
      const assistantMsg: ChatMessage = {
        id: assistantMsgId,
        role: 'assistant',
        mode: effectiveMode,
        content: '',
        timestamp: nowTime(),
        modelId:
          effectiveMode === 'chat'
            ? preferences.selectedModelId
            : effectiveMode === 'plan'
              ? roleAssignments.architect?.model
              : roleAssignments.developer?.model,
        status: 'streaming',
      };

      const priorSession = sessions.find((s) => s.id === activeSessionId);
      const historyPayload: ChatMessagePayload[] = [
        ...(priorSession?.messages ?? [])
          .filter(
            (m) =>
              (m.role === 'user' || m.role === 'assistant') &&
              m.status === 'complete' &&
              m.content.trim().length > 0
          )
          .slice(-12)
          .map((m) => ({
            role: m.role as 'user' | 'assistant',
            content: m.content,
          })),
        { role: 'user', content: prompt },
      ];

      setSessions((prev) =>
        prev.map((s) =>
          s.id === activeSessionId
            ? {
                ...s,
                title:
                  s.messages.length === 0
                    ? prompt.slice(0, 34) + (prompt.length > 34 ? '...' : '')
                    : s.title,
                updatedAt: nowTime(),
                messages: [...s.messages, userMsg, assistantMsg],
              }
            : s
        )
      );

      setIsStreaming(true);
      setIsStopping(false);

      const attachedPaths = Array.from(
        new Set(
          attachments
            .map((a) => a.path)
            .filter((p): p is string => Boolean(p))
        )
      );

      if (effectiveMode === 'plan' || effectiveMode === 'build') {
        await handleRunModeExecution(
          effectiveMode,
          prompt,
          attachedPaths,
          activeSessionId,
          assistantMsgId,
          buildOptions
        );
        return;
      }

      // Read-only local Chat mode
      const requestId = `chat-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      const controller = new AbortController();
      activeRunCancelRef.current = () => {
        setIsStopping(true);
        controller.abort();
        void studioApi.cancelChat(requestId).catch(() => {});
      };

      setModels((prev) =>
        prev.map((m) =>
          m.id === preferences.selectedModelId ? { ...m, status: 'streaming' } : m
        )
      );

      try {
        const res = await studioApi.sendChat(
          {
            request_id: requestId,
            model: preferences.selectedModelId || undefined,
            messages: historyPayload,
            attached_paths: attachedPaths,
            workspace_path: workspaceInfo.workspace_path || undefined,
          },
          controller.signal
        );

        const mappedEvents = res.events.map(mapStructuredEventToTimeline);
        if (mappedEvents.length > 0) {
          setTimeline((prev) => [...mappedEvents.reverse(), ...prev].slice(0, 80));
        }

        const promptTokens = res.prompt_tokens ?? 0;
        const completionTokens = res.completion_tokens ?? 0;
        const latencyMs = Math.round((res.latency_seconds ?? 0) * 1000);
        const totalTokens = res.total_tokens ?? promptTokens + completionTokens;

        recordTelemetryCall(
          requestId,
          res.model,
          'chat',
          promptTokens,
          completionTokens,
          latencyMs,
          'ok'
        );

        appendLog(
          'INFO',
          'studio.chat',
          `Model ${res.model} replied (${totalTokens} tokens, ${latencyMs}ms)`
        );

        setSessions((prev) =>
          prev.map((s) =>
            s.id === activeSessionId
              ? {
                  ...s,
                  messages: s.messages.map((m) =>
                    m.id === assistantMsgId
                      ? {
                          ...m,
                          content: res.message.content,
                          modelId: res.model,
                          status: 'complete',
                          tokenEstimate: totalTokens || undefined,
                        }
                      : m
                  ),
                }
              : s
          )
        );
      } catch (err) {
        const aborted =
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === 'AbortError');
        const detail = err instanceof Error ? err.message : String(err);

        if (aborted) {
          appendLog('WARN', 'studio.chat', 'Chat request cancelled by user.');
          setSessions((prev) =>
            prev.map((s) =>
              s.id === activeSessionId
                ? {
                    ...s,
                    messages: s.messages.map((m) =>
                      m.id === assistantMsgId
                        ? {
                            ...m,
                            content:
                              m.content || '*Request cancelled by user.*',
                            status: 'stopped',
                          }
                        : m
                    ),
                  }
                : s
            )
          );
        } else {
          appendLog('ERROR', 'studio.chat', `Chat error: ${detail}`);
          appendOutput('Agent', `[Chat Error] ${detail}`, 'error');
          setSessions((prev) =>
            prev.map((s) =>
              s.id === activeSessionId
                ? {
                    ...s,
                    messages: s.messages.map((m) =>
                      m.id === assistantMsgId
                        ? {
                            ...m,
                            content: `**Local Ollama Error:** ${detail}`,
                            status: 'error',
                          }
                        : m
                    ),
                  }
                : s
            )
          );
        }
      } finally {
        setIsStreaming(false);
        setIsStopping(false);
        activeRunCancelRef.current = null;
        setModels((prev) =>
          prev.map((m) =>
            m.id === preferences.selectedModelId && m.status === 'streaming'
              ? { ...m, status: 'standby' }
              : m
          )
        );
      }
    },
    [
      isStreaming,
      preferences.activeMode,
      preferences.selectedModelId,
      roleAssignments,
      sessions,
      activeSessionId,
      workspaceInfo.workspace_path,
      handleRunModeExecution,
      recordTelemetryCall,
      appendLog,
      appendOutput,
    ]
  );

  const handleBuildFromPlan = useCallback(
    (
      planPrompt: string,
      approvedFiles?: string[],
      originalObjective?: string
    ) => {
      if (isStreaming) return;
      setPreferences((p) => ({ ...p, activeMode: 'build' }));
      void handleSendPrompt(planPrompt, [], undefined, 'build', {
        approvedFiles,
        originalObjective,
      });
    },
    [isStreaming, handleSendPrompt]
  );

  const handleApprovalDecision = useCallback(
    async (approvalId: string, approved: boolean) => {
      if (!activeRunId) return;
      try {
        await studioApi.submitApproval(activeRunId, approvalId, approved);
        setPendingApproval(null);
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        appendOutput('Agent', `[Approval Error] ${detail}`, 'error');
      }
    },
    [activeRunId, appendOutput]
  );

  const handleStopStreaming = useCallback(() => {
    activeRunCancelRef.current?.();
  }, []);

  const handleResetWorkspace = useCallback(() => {
    activeRunCancelRef.current?.();
    clearStudioStorage();
    setPreferences(INITIAL_STUDIO_PREFERENCES);
    setFiles({});
    setFileHashes({});
    setOpenTabs([]);
    setActiveFilePath(null);
    setDiffs([]);
    setActiveDiffId(null);
    setPlanSteps([]);
    setSessions(INITIAL_SESSIONS);
    setActiveSessionId(INITIAL_SESSIONS[0].id);
    setTelemetry(EMPTY_TELEMETRY);
    setEditorViewMode('code');
    void loadBackendSnapshot(true);
  }, [loadBackendSnapshot]);

  const activeDiff = useMemo(
    () => diffs.find((d) => d.id === activeDiffId) ?? null,
    [diffs, activeDiffId]
  );

  const stagedDiffCount = useMemo(
    () =>
      diffs.filter((d) => d.commitState === 'staged' && d.status === 'pending')
        .length,
    [diffs]
  );

  const hasPendingDiff = useCallback(
    (diffId?: string) =>
      Boolean(
        diffId &&
          diffs.some(
            (d) =>
              d.id === diffId &&
              d.commitState === 'staged' &&
              d.status === 'pending'
          )
      ),
    [diffs]
  );

  const paletteCommands: PaletteCommand[] = useMemo(() => {
    const fileCmds: PaletteCommand[] = workspacePaths
      .slice(0, 80)
      .map((path) => ({
        id: `open:${path}`,
        category: 'File',
        label: `Open ${path}`,
        run: () => void handleOpenFile(path),
      }));

    const modeCmds: PaletteCommand[] = (['chat', 'plan', 'build'] as AgentMode[]).map(
      (mode) => ({
        id: `mode:${mode}`,
        category: 'Mode',
        label: `Switch to ${mode.toUpperCase()} mode`,
        run: () =>
          setPreferences((p) => ({
            ...p,
            activeMode: mode,
            bottomPanelCollapsed: false,
            activeBottomTab: 'chat',
          })),
      })
    );

    const uiCmds: PaletteCommand[] = [
      {
        id: 'toggle-theme',
        category: 'View',
        label: `Switch to ${preferences.theme === 'dark' ? 'Light' : 'Dark'} Theme`,
        run: () =>
          setPreferences((p) => ({
            ...p,
            theme: p.theme === 'dark' ? 'light' : 'dark',
          })),
      },
      {
        id: 'refresh-workspace',
        category: 'Workspace',
        label: 'Refresh Workspace Tree & Ollama Status',
        run: () => void handleRefreshTree(),
      },
      {
        id: 'toggle-explorer',
        category: 'Layout',
        label: 'Toggle Left Workspace Explorer',
        run: () =>
          setPreferences((p) => ({
            ...p,
            explorerCollapsed: !p.explorerCollapsed,
          })),
      },
      {
        id: 'toggle-agent-panel',
        category: 'Layout',
        label: 'Toggle Right Agent Collaboration Panel',
        run: () =>
          setPreferences((p) => ({
            ...p,
            agentPanelCollapsed: !p.agentPanelCollapsed,
          })),
      },
      {
        id: 'toggle-bottom',
        category: 'Layout',
        label: 'Toggle Bottom Dock Panel',
        run: () =>
          setPreferences((p) => ({
            ...p,
            bottomPanelCollapsed: !p.bottomPanelCollapsed,
          })),
      },
      {
        id: 'open-terminal',
        category: 'Dock',
        label: 'Focus PowerShell Terminal',
        run: () =>
          setPreferences((p) => ({
            ...p,
            bottomPanelCollapsed: false,
            activeBottomTab: 'terminal',
          })),
      },
      {
        id: 'new-terminal',
        category: 'Terminal',
        label: 'New PowerShell Terminal in Active Workspace',
        run: () => {
          setPreferences((p) => ({
            ...p,
            bottomPanelCollapsed: false,
            activeBottomTab: 'terminal',
          }));
          void terminalPanelRef.current?.createSessionInCurrentWorkspace();
        },
      },
      {
        id: 'run-active-file',
        category: 'Terminal',
        label: 'Run Active File in Terminal',
        run: () => {
          if (activeFilePath) {
            void handleRunActiveFile(activeFilePath);
          }
        },
      },
      {
        id: 'reset-studio',
        category: 'Workspace',
        label: 'Reset Studio Session State',
        run: handleResetWorkspace,
      },
    ];

    return [...uiCmds, ...modeCmds, ...fileCmds];
  }, [
    workspacePaths,
    preferences.theme,
    activeFilePath,
    handleOpenFile,
    handleRefreshTree,
    handleResetWorkspace,
    handleRunActiveFile,
  ]);

  const handleSelectRailView = (view: ActivityRailView) => {
    setPreferences((p) => {
      if (!p.explorerCollapsed && p.activeActivityView === view) {
        return { ...p, explorerCollapsed: true };
      }
      return { ...p, explorerCollapsed: false, activeActivityView: view };
    });
  };

  return (
    <div className="studio-shell">
      <TopBar
        preferences={preferences}
        isStreaming={isStreaming}
        isStopping={isStopping}
        hasPendingApproval={Boolean(pendingApproval)}
        backendConnected={backendConnected}
        ollamaConnected={ollamaConnected}
        onToggleTheme={() =>
          setPreferences((p) => ({
            ...p,
            theme: p.theme === 'dark' ? 'light' : 'dark',
          }))
        }
        onToggleExplorer={() =>
          setPreferences((p) => ({
            ...p,
            explorerCollapsed: !p.explorerCollapsed,
          }))
        }
        onToggleAgentPanel={() =>
          setPreferences((p) => ({
            ...p,
            agentPanelCollapsed: !p.agentPanelCollapsed,
          }))
        }
        onToggleBottomPanel={() =>
          setPreferences((p) => ({
            ...p,
            bottomPanelCollapsed: !p.bottomPanelCollapsed,
          }))
        }
        onOpenCommandPalette={() => setPaletteOpen(true)}
        onSaveActiveFile={() => {
          if (activeFilePath) void handleSaveFile(activeFilePath);
        }}
        onNewDemoFile={() =>
          void handleCreateFile(`untitled_${Date.now().toString(36).slice(-4)}.md`)
        }
        onResetWorkspace={handleResetWorkspace}
      />

      <main className="studio-body">
        <div className="upper-workspace">
          <ActivityRail
            activeView={preferences.activeActivityView}
            collapsed={preferences.explorerCollapsed}
            pendingDiffCount={stagedDiffCount > 0 ? stagedDiffCount : diffs.length}
            onSelectView={handleSelectRailView}
            onOpenCommandPalette={() => setPaletteOpen(true)}
          />

          {!preferences.explorerCollapsed && (
            <>
              <LeftSidebar
                key={workspaceInfo.workspace_path || 'default-ws'}
                width={preferences.explorerWidth}
                activeView={preferences.activeActivityView}
                files={files}
                treeNodes={treeNodes}
                workspacePath={workspaceInfo.workspace_path}
                activeFilePath={activeFilePath}
                diffs={diffs}
                activeDiffId={activeDiffId}
                telemetry={telemetry}
                models={models}
                roleAssignments={roleAssignments}
                onOpenFile={(p) => void handleOpenFile(p)}
                onCreateFile={(p) => void handleCreateFile(p)}
                onSelectWorkspace={(p) => void handleSelectWorkspace(p)}
                onRefreshTree={() => void handleRefreshTree()}
                onSelectDiff={(id) => {
                  setActiveDiffId(id);
                  setEditorViewMode('diff');
                }}
                onCollapse={() =>
                  setPreferences((p) => ({ ...p, explorerCollapsed: true }))
                }
              />
              <div
                className="resizer-v"
                onMouseDown={(e) =>
                  startResize('explorer', e.clientX, preferences.explorerWidth)
                }
              />
            </>
          )}

          <EditorArea
            files={files}
            openTabs={openTabs}
            activeFilePath={activeFilePath}
            theme={preferences.theme}
            wordWrap={preferences.wordWrap}
            showMinimap={preferences.showMinimap}
            activeDiff={activeDiff}
            viewMode={editorViewMode}
            jumpToLine={jumpToLine}
            onSelectTab={(path) => setActiveFilePath(path)}
            onCloseTab={handleCloseTab}
            onUpdateFileContent={(path, content) =>
              setFiles((prev) =>
                prev[path]
                  ? { ...prev, [path]: { ...prev[path], content } }
                  : prev
              )
            }
            onSaveFile={(p) => void handleSaveFile(p)}
            onRevertFile={(p) => void handleRevertFile(p)}
            onCursorChange={setCursorPos}
            onSwitchViewMode={setEditorViewMode}
            onAcceptDiff={handleAcceptDiff}
            onRejectDiff={handleRejectDiff}
            onRunActiveFile={(p) => void handleRunActiveFile(p)}
          />

          {!preferences.agentPanelCollapsed && (
            <>
              <div
                className="resizer-v"
                onMouseDown={(e) =>
                  startResize('agent', e.clientX, preferences.agentPanelWidth)
                }
              />
              <AgentCollabPanel
                width={preferences.agentPanelWidth}
                models={models}
                roleAssignments={roleAssignments}
                agentStatus={agentStatus}
                executionStrategy={executionStrategy}
                activeRoleText={activeRoleText}
                verificationStatus={verificationStatus}
                planSteps={planSteps}
                timeline={timeline}
                telemetry={telemetry}
                onOpenFile={(p) => void handleOpenFile(p)}
                onCollapse={() =>
                  setPreferences((p) => ({ ...p, agentPanelCollapsed: true }))
                }
              />
            </>
          )}
        </div>

        {!preferences.bottomPanelCollapsed && (
          <div
            className="resizer-h"
            onMouseDown={(e) =>
              startResize('bottom', e.clientY, preferences.bottomPanelHeight)
            }
          />
        )}

        <BottomPanel
          height={preferences.bottomPanelHeight}
          collapsed={preferences.bottomPanelCollapsed}
          activeTab={preferences.activeBottomTab}
          theme={preferences.theme}
          workspaceName={workspaceInfo.workspace_name}
          workspacePath={workspaceInfo.workspace_path}
          workspacePaths={workspacePaths}
          backendConnected={backendConnected}
          sessions={sessions}
          activeSessionId={activeSessionId}
          activeMode={preferences.activeMode}
          selectedModelId={preferences.selectedModelId}
          approvalScope={preferences.approvalScope}
          models={models}
          roleAssignments={roleAssignments}
          pendingApproval={pendingApproval}
          isStopping={isStopping}
          files={files}
          wordWrap={preferences.wordWrap}
          showMinimap={preferences.showMinimap}
          isStreaming={isStreaming}
          hasPendingDiff={hasPendingDiff}
          outputLines={outputLines}
          problems={problems}
          logs={logs}
          terminalRef={terminalPanelRef}
          onWorkspaceActivity={() => void handleRefreshTree()}
          onSelectTab={(tab) =>
            setPreferences((p) => ({ ...p, activeBottomTab: tab }))
          }
          onToggleCollapse={() =>
            setPreferences((p) => ({
              ...p,
              bottomPanelCollapsed: !p.bottomPanelCollapsed,
            }))
          }
          onSelectSession={setActiveSessionId}
          onNewSession={() => {
            const next: ChatSession = {
              id: `session-${Date.now().toString(36)}`,
              title: `Session ${sessions.length + 1}`,
              createdAt: nowTime(),
              updatedAt: nowTime(),
              messages: [],
            };
            setSessions((prev) => [next, ...prev]);
            setActiveSessionId(next.id);
          }}
          onClearSession={() => {
            setSessions((prev) =>
              prev.map((s) =>
                s.id === activeSessionId
                  ? { ...s, messages: [], updatedAt: nowTime() }
                  : s
              )
            );
          }}
          onToggleWordWrap={() =>
            setPreferences((p) => ({ ...p, wordWrap: !p.wordWrap }))
          }
          onToggleMinimap={() =>
            setPreferences((p) => ({ ...p, showMinimap: !p.showMinimap }))
          }
          onChangeMode={(mode) =>
            setPreferences((p) => ({ ...p, activeMode: mode }))
          }
          onChangeModel={(modelId) =>
            setPreferences((p) => ({ ...p, selectedModelId: modelId }))
          }
          onToggleApprovalScope={() =>
            setPreferences((p) => ({
              ...p,
              approvalScope:
                p.approvalScope === 'manual' ? 'safe-auto' : 'manual',
            }))
          }
          onSendPrompt={(prompt, atts, qa, modeOv) =>
            void handleSendPrompt(prompt, atts, qa, modeOv)
          }
          onBuildFromPlan={handleBuildFromPlan}
          onApprovalDecision={(id, ok) => void handleApprovalDecision(id, ok)}
          onStopStreaming={handleStopStreaming}
          onOpenDiff={(diffId) => {
            setActiveDiffId(diffId);
            setEditorViewMode('diff');
          }}
          onJumpToProblem={(path, line) => {
            void handleOpenFile(path);
            setJumpToLine({ path, line, nonce: Date.now() });
          }}
        />
      </main>

      <StatusBar
        workspaceName={workspaceInfo.workspace_name}
        gitBranch={workspaceInfo.git_branch ?? null}
        backendConnected={backendConnected}
        ollamaConnected={ollamaConnected}
        activeFilePath={activeFilePath}
        cursorPos={cursorPos}
        problems={problems}
        activeMode={preferences.activeMode}
        onOpenProblems={() =>
          setPreferences((p) => ({
            ...p,
            bottomPanelCollapsed: false,
            activeBottomTab: 'problems',
          }))
        }
      />

      <CommandPalette
        open={paletteOpen}
        commands={paletteCommands}
        onClose={() => setPaletteOpen(false)}
      />
    </div>
  );
}

export default App;
