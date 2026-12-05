import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Info,
  MessageSquare,
  ScrollText,
  Terminal as TerminalIcon,
  XCircle,
} from 'lucide-react';
import { useState } from 'react';
import type {
  ApprovalRequestDetail,
  RoleAssignmentInfo,
} from '../services/studioApi';
import type {
  AgentMode,
  ApprovalScope,
  BottomTabId,
  ChatAttachment,
  ChatSession,
  EngineLogEntry,
  OutputLine,
  ProblemItem,
  QuickActionId,
  SimulatedModel,
  ThemeMode,
  VirtualFile,
} from '../types/studio';
import { ChatPanel } from './ChatPanel';
import { TerminalPanel } from './TerminalPanel';

interface BottomPanelProps {
  height: number;
  collapsed: boolean;
  activeTab: BottomTabId;
  theme: ThemeMode;
  workspaceName: string;
  gitBranch: string | null;
  workspacePaths: string[];
  backendConnected: boolean;
  ollamaConnected: boolean;
  onReadFile: (path: string) => Promise<string | null>;
  sessions: ChatSession[];
  activeSessionId: string;
  activeMode: AgentMode;
  selectedModelId: string;
  approvalScope: ApprovalScope;
  models: SimulatedModel[];
  roleAssignments?: Record<string, RoleAssignmentInfo>;
  pendingApproval?: ApprovalRequestDetail | null;
  isStopping?: boolean;
  files: Record<string, VirtualFile>;
  wordWrap: boolean;
  showMinimap: boolean;
  isStreaming: boolean;
  hasPendingDiff: (diffId?: string) => boolean;
  outputLines: OutputLine[];
  problems: ProblemItem[];
  logs: EngineLogEntry[];
  terminalFeed: string[];
  onSelectTab: (tab: BottomTabId) => void;
  onToggleCollapse: () => void;
  onSelectSession: (id: string) => void;
  onNewSession: () => void;
  onClearSession: () => void;
  onToggleWordWrap: () => void;
  onToggleMinimap: () => void;
  onChangeMode: (mode: AgentMode) => void;
  onChangeModel: (modelId: string) => void;
  onToggleApprovalScope: () => void;
  onSendPrompt: (
    prompt: string,
    attachments: ChatAttachment[],
    quickAction?: QuickActionId,
    modeOverride?: AgentMode
  ) => void;
  onBuildFromPlan?: (planPrompt: string) => void;
  onApprovalDecision?: (approvalId: string, approved: boolean) => void;
  onStopStreaming: () => void;
  onOpenDiff: (diffId: string) => void;
  onJumpToProblem: (path: string, line: number) => void;
}

export function BottomPanel({
  height,
  collapsed,
  activeTab,
  theme,
  workspaceName,
  gitBranch,
  workspacePaths,
  backendConnected,
  ollamaConnected,
  onReadFile,
  sessions,
  activeSessionId,
  activeMode,
  selectedModelId,
  approvalScope,
  models,
  roleAssignments,
  pendingApproval,
  isStopping,
  files,
  wordWrap,
  showMinimap,
  isStreaming,
  hasPendingDiff,
  outputLines,
  problems,
  logs,
  terminalFeed,
  onSelectTab,
  onToggleCollapse,
  onSelectSession,
  onNewSession,
  onClearSession,
  onToggleWordWrap,
  onToggleMinimap,
  onChangeMode,
  onChangeModel,
  onToggleApprovalScope,
  onSendPrompt,
  onBuildFromPlan,
  onApprovalDecision,
  onStopStreaming,
  onOpenDiff,
  onJumpToProblem,
}: BottomPanelProps) {
  const [logLevelFilter, setLogLevelFilter] = useState<string>('ALL');

  const filteredLogs =
    logLevelFilter === 'ALL'
      ? logs
      : logs.filter((l) => l.level === logLevelFilter);

  const tabs: Array<{
    id: BottomTabId;
    label: string;
    icon: typeof MessageSquare;
    count?: number;
  }> = [
    { id: 'chat', label: 'Chat', icon: MessageSquare },
    { id: 'output', label: 'Output', icon: TerminalIcon },
    { id: 'terminal', label: 'Terminal', icon: TerminalIcon },
    { id: 'problems', label: 'Problems', icon: AlertTriangle, count: problems.length },
    { id: 'logs', label: 'Logs', icon: ScrollText },
  ];

  return (
    <section
      className="bottom-panel"
      style={{ height: collapsed ? 32 : height }}
      aria-label="Bottom Workspace Dock"
    >
      <div className="bottom-tabs-bar">
        <div className="bottom-tabs-list" role="tablist">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`bottom-tab ${active ? 'active' : ''}`}
                onClick={() => {
                  onSelectTab(tab.id);
                  if (collapsed) onToggleCollapse();
                }}
              >
                <Icon size={12} />
                <span>{tab.label}</span>
                {tab.count !== undefined && tab.count > 0 && (
                  <span className="count-pill">{tab.count}</span>
                )}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleCollapse}
          title={collapsed ? 'Expand bottom panel' : 'Collapse bottom panel'}
        >
          {collapsed ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        </button>
      </div>

      {!collapsed && (
        <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
          {activeTab === 'chat' && (
            <ChatPanel
              sessions={sessions}
              activeSessionId={activeSessionId}
              activeMode={activeMode}
              selectedModelId={selectedModelId}
              approvalScope={approvalScope}
              models={models}
              roleAssignments={roleAssignments}
              pendingApproval={pendingApproval}
              isStopping={isStopping}
              files={files}
              workspacePaths={workspacePaths}
              wordWrap={wordWrap}
              showMinimap={showMinimap}
              isStreaming={isStreaming}
              hasPendingDiff={hasPendingDiff}
              onSelectSession={onSelectSession}
              onNewSession={onNewSession}
              onClearSession={onClearSession}
              onToggleWordWrap={onToggleWordWrap}
              onToggleMinimap={onToggleMinimap}
              onChangeMode={onChangeMode}
              onChangeModel={onChangeModel}
              onToggleApprovalScope={onToggleApprovalScope}
              onSendPrompt={onSendPrompt}
              onBuildFromPlan={onBuildFromPlan}
              onApprovalDecision={onApprovalDecision}
              onStopStreaming={onStopStreaming}
              onOpenDiff={onOpenDiff}
            />
          )}

          {activeTab === 'output' && (
            <div
              className="panel-scroll mono"
              style={{ fontSize: 12, padding: '8px 14px' }}
            >
              {outputLines.map((line) => {
                const color =
                  line.tone === 'accent'
                    ? 'var(--accent)'
                    : line.tone === 'success'
                      ? 'var(--status-success)'
                      : line.tone === 'warning'
                        ? 'var(--status-warning)'
                        : line.tone === 'error'
                          ? 'var(--status-error)'
                          : 'var(--text-primary)';
                return (
                  <div key={line.id} style={{ padding: '2px 0', color }}>
                    <span style={{ color: 'var(--text-dim)', marginRight: 8 }}>
                      [{line.timestamp}] [{line.channel}]
                    </span>
                    <span>{line.text}</span>
                  </div>
                );
              })}
            </div>
          )}

          <div
            style={{
              flex: 1,
              minHeight: 0,
              display: activeTab === 'terminal' ? 'block' : 'none',
            }}
          >
            <TerminalPanel
              theme={theme}
              workspaceName={workspaceName}
              gitBranch={gitBranch}
              workspacePaths={workspacePaths}
              backendConnected={backendConnected}
              ollamaConnected={ollamaConnected}
              configuredModel={selectedModelId}
              onReadFile={onReadFile}
              files={files}
              externalFeed={terminalFeed}
              visible={activeTab === 'terminal' && !collapsed}
            />
          </div>

          {activeTab === 'problems' && (
            <div className="panel-scroll" style={{ padding: '6px 12px' }}>
              {problems.length === 0 ? (
                <div style={{ fontSize: 12, color: 'var(--text-muted)', padding: 8 }}>
                  No problems detected.
                </div>
              ) : (
                problems.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className="tree-row"
                    style={{ height: 28, padding: '0 8px' }}
                    onClick={() => onJumpToProblem(p.filePath, p.line)}
                  >
                    {p.severity === 'error' ? (
                      <XCircle size={13} style={{ color: 'var(--status-error)', flexShrink: 0 }} />
                    ) : p.severity === 'warning' ? (
                      <AlertTriangle size={13} style={{ color: 'var(--status-warning)', flexShrink: 0 }} />
                    ) : (
                      <Info size={13} style={{ color: 'var(--status-info)', flexShrink: 0 }} />
                    )}
                    <span style={{ fontWeight: 500 }}>{p.message}</span>
                    <span style={{ marginLeft: 'auto', color: 'var(--text-dim)', fontSize: 11 }}>
                      {p.filePath}:{p.line}:{p.column}
                    </span>
                  </button>
                ))
              )}
            </div>
          )}

          {activeTab === 'logs' && (
            <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '5px 14px',
                  borderBottom: '1px solid var(--border-subtle)',
                }}
              >
                <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Engine Logs
                </span>
                <select
                  className="studio-select"
                  value={logLevelFilter}
                  onChange={(e) => setLogLevelFilter(e.target.value)}
                >
                  <option value="ALL">All Levels</option>
                  <option value="INFO">INFO</option>
                  <option value="DEBUG">DEBUG</option>
                  <option value="WARN">WARN</option>
                  <option value="ERROR">ERROR</option>
                </select>
              </div>
              <div className="panel-scroll mono" style={{ fontSize: 11.5, padding: '6px 14px' }}>
                {filteredLogs.map((log) => (
                  <div key={log.id} style={{ padding: '2px 0' }}>
                    <span style={{ color: 'var(--text-dim)' }}>{log.timestamp} </span>
                    <span
                      style={{
                        color:
                          log.level === 'WARN'
                            ? 'var(--status-warning)'
                            : log.level === 'ERROR'
                              ? 'var(--status-error)'
                              : log.level === 'DEBUG'
                                ? 'var(--accent)'
                                : 'var(--status-info)',
                        fontWeight: 600,
                      }}
                    >
                      [{log.level}]
                    </span>{' '}
                    <span style={{ color: 'var(--text-muted)' }}>{log.subsystem}:</span>{' '}
                    <span>{log.message}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
