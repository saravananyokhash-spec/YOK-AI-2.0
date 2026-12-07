import {
  Bug,
  Compass,
  GitCompare,
  Hammer,
  MessageSquare,
  Paperclip,
  Send,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  X,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type {
  ApprovalRequestDetail,
  RoleAssignmentInfo,
} from '../services/studioApi';
import type {
  AgentMode,
  ApprovalScope,
  ChatAttachment,
  ChatSession,
  QuickActionId,
  SimulatedModel,
  VirtualFile,
} from '../types/studio';
import { MarkdownRenderer } from './MarkdownRenderer';

interface ChatPanelProps {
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
  workspacePaths: string[];
  wordWrap: boolean;
  showMinimap: boolean;
  isStreaming: boolean;
  hasPendingDiff: (diffId?: string) => boolean;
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
  onBuildFromPlan?: (
    planPrompt: string,
    approvedFiles?: string[],
    originalObjective?: string
  ) => void;
  onApprovalDecision?: (approvalId: string, approved: boolean) => void;
  onStopStreaming: () => void;
  onOpenDiff: (diffId: string) => void;
}

const QUICK_ACTIONS: Array<{
  id: QuickActionId;
  label: string;
  description: string;
  mode: AgentMode;
  prompt: string;
  icon: typeof Hammer;
}> = [
  {
    id: 'plan-task',
    label: 'Plan Implementation',
    description: 'Inspect the current workspace read-only and create a structured plan.',
    mode: 'plan',
    prompt:
      'Inspect the current workspace and produce a structured implementation plan.',
    icon: Compass,
  },
  {
    id: 'build-app',
    label: 'Build an App',
    description: 'Generate multi-file application code in the active workspace.',
    mode: 'build',
    prompt:
      'Create a clean Python or web application in this workspace based on my requirements.',
    icon: Sparkles,
  },
  {
    id: 'fix-debug',
    label: 'Fix / Debug Error',
    description: 'Diagnose and repair an error in existing workspace files.',
    mode: 'build',
    prompt:
      'Inspect the workspace source files, diagnose any error or failing behavior, and repair it cleanly.',
    icon: Bug,
  },
  {
    id: 'explain-ws',
    label: 'Explain Workspace',
    description: 'Ask read-only questions about architecture and source files.',
    mode: 'chat',
    prompt:
      'Summarize the purpose and key modules of the current workspace based on attached or visible files.',
    icon: MessageSquare,
  },
];

export function ChatPanel({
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
  workspacePaths,
  wordWrap,
  showMinimap,
  isStreaming,
  hasPendingDiff: _hasPendingDiff,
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
}: ChatPanelProps) {
  const [draft, setDraft] = useState('');
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
  const [attachMenuOpen, setAttachMenuOpen] = useState(false);
  const [settingsMenuOpen, setSettingsMenuOpen] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const attachRef = useRef<HTMLDivElement>(null);
  const settingsRef = useRef<HTMLDivElement>(null);

  const activeSession =
    sessions.find((s) => s.id === activeSessionId) ?? sessions[0];
  const messages = activeSession?.messages ?? [];
  const messageCount = messages.length;
  const lastMessageContent = messages.at(-1)?.content ?? '';

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messageCount, lastMessageContent]);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      const target = e.target as Node;
      if (attachRef.current && !attachRef.current.contains(target)) {
        setAttachMenuOpen(false);
      }
      if (settingsRef.current && !settingsRef.current.contains(target)) {
        setSettingsMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, []);

  const handleSubmit = () => {
    const text = draft.trim();
    if (!text || isStreaming) return;
    onSendPrompt(text, attachments);
    setDraft('');
    setAttachments([]);
  };

  const handleQuickAction = (action: (typeof QUICK_ACTIONS)[number]) => {
    if (isStreaming) return;
    onChangeMode(action.mode);
    onSendPrompt(action.prompt, attachments, action.id, action.mode);
    setAttachments([]);
  };

  const addFileAttachment = (path: string) => {
    if (attachments.some((a) => a.path === path)) {
      setAttachMenuOpen(false);
      return;
    }
    setAttachments((prev) => [
      ...prev,
      { id: `att-${path}`, type: 'file', label: path, path },
    ]);
    setAttachMenuOpen(false);
  };

  return (
    <div className="chat-layout">
      {/* Conversation Feed or Empty Quick-Action Cards */}
      <div className="chat-messages-scroll">
        {messages.length === 0 ? (
          <div className="empty-chat-state">
            <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
              Start a conversation or choose a quick action:
            </div>
            <div className="quick-cards-grid">
              {QUICK_ACTIONS.map((qa) => {
                const Icon = qa.icon;
                return (
                  <button
                    key={qa.id}
                    type="button"
                    className="quick-action-card"
                    disabled={isStreaming}
                    onClick={() => handleQuickAction(qa)}
                  >
                    <Icon
                      size={14}
                      style={{ color: 'var(--accent)', marginTop: 2, flexShrink: 0 }}
                    />
                    <div>
                      <div style={{ fontSize: 12, fontWeight: 600 }}>
                        {qa.label}
                      </div>
                      <div
                        style={{
                          fontSize: 11,
                          color: 'var(--text-muted)',
                          marginTop: 2,
                        }}
                      >
                        {qa.description}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div key={msg.id} className={`chat-bubble ${msg.role}`}>
              <div className="chat-bubble-meta">
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <strong style={{ color: 'var(--text-primary)' }}>
                    {msg.role === 'user' ? 'You' : 'Assistant'}
                  </strong>
                  <span style={{ textTransform: 'capitalize' }}>· {msg.mode}</span>
                  {msg.status === 'streaming' && (
                    <span style={{ color: 'var(--accent)' }}>streaming</span>
                  )}
                  {msg.status === 'stopped' && (
                    <span style={{ color: 'var(--status-error)' }}>stopped</span>
                  )}
                </div>
                <span>{msg.timestamp}</span>
              </div>

              {msg.attachments && msg.attachments.length > 0 && (
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 6 }}>
                  {msg.attachments.map((att) => (
                    <span
                      key={att.id}
                      className="mono"
                      style={{
                        fontSize: 11,
                        color: 'var(--accent)',
                        background: 'var(--accent-muted)',
                        padding: '1px 6px',
                        borderRadius: 4,
                      }}
                    >
                      {att.label}
                    </span>
                  ))}
                </div>
              )}

              <MarkdownRenderer
                content={
                  msg.content ||
                  (msg.status === 'streaming' ? '*Running local inference...*' : '')
                }
              />

              {msg.planPrompt && onBuildFromPlan && (
                <div style={{ marginTop: 8, display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={isStreaming}
                    onClick={() => {
                      onChangeMode('plan');
                      setDraft(
                        `Revise the implementation plan for "${msg.planPrompt}": `
                      );
                    }}
                  >
                    <Compass size={12} /> Revise Plan
                  </button>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={isStreaming}
                    onClick={() =>
                      onBuildFromPlan(
                        msg.planObjective ?? msg.planPrompt!,
                        msg.planFiles ?? [],
                        msg.planPrompt!
                      )
                    }
                  >
                    <Hammer size={12} /> Approve &amp; Build
                  </button>
                </div>
              )}

              {msg.diffId && (
                <div style={{ marginTop: 8 }}>
                  <button
                    type="button"
                    className="btn-secondary"
                    style={{
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent)',
                    }}
                    onClick={() => onOpenDiff(msg.diffId!)}
                  >
                    <GitCompare size={12} /> View File Diff
                  </button>
                </div>
              )}
            </div>
          ))
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Prompt Composer (#1C2933) with Embedded Mode Selector & Compact Advanced Menu */}
      <div className="composer-wrap">
        <div className="composer-box">
          {attachments.length > 0 && (
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {attachments.map((att) => (
                <span
                  key={att.id}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 5,
                    padding: '1px 6px',
                    borderRadius: 4,
                    fontSize: 11,
                    background: 'var(--accent-muted)',
                    color: 'var(--accent)',
                  }}
                >
                  {att.label}
                  <button
                    type="button"
                    onClick={() =>
                      setAttachments((prev) =>
                        prev.filter((a) => a.id !== att.id)
                      )
                    }
                    style={{
                      border: 'none',
                      background: 'transparent',
                      padding: 0,
                      cursor: 'pointer',
                      display: 'inline-flex',
                    }}
                    title="Remove attachment"
                  >
                    <X size={11} />
                  </button>
                </span>
              ))}
            </div>
          )}

          {pendingApproval && onApprovalDecision && (
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 8,
                fontSize: 11.5,
                color: 'var(--text-primary)',
                background: 'var(--bg-elevated)',
                border: '1px solid var(--accent-border)',
                borderRadius: 5,
                padding: '6px 9px',
                marginBottom: 4,
                flexWrap: 'wrap',
              }}
            >
              <div style={{ minWidth: 0, flex: 1 }}>
                <div style={{ fontWeight: 600, color: 'var(--accent)' }}>
                  Approval Required · {pendingApproval.operation}
                </div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  {pendingApproval.summary}
                </div>
              </div>
              <div style={{ display: 'flex', gap: 6, flexShrink: 0 }}>
                <button
                  type="button"
                  className="btn-danger"
                  onClick={() =>
                    onApprovalDecision(pendingApproval.approval_id, false)
                  }
                >
                  Deny
                </button>
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() =>
                    onApprovalDecision(pendingApproval.approval_id, true)
                  }
                >
                  <ShieldCheck size={11} /> Approve
                </button>
              </div>
            </div>
          )}

          <textarea
            className="composer-textarea"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            placeholder={
              activeMode === 'chat'
                ? 'Ask local Ollama about workspace files or architecture (read-only)...'
                : activeMode === 'plan'
                  ? 'Describe a task to generate a read-only architectural plan...'
                  : 'Describe what to build, enhance, or repair in the active workspace...'
            }
          />

          <div className="composer-controls">
            <div className="composer-left-controls">
              {/* Mode selector inside prompt composer */}
              <div className="mode-segmented" role="tablist" aria-label="Agent Mode">
                <button
                  type="button"
                  className={`mode-btn ${activeMode === 'chat' ? 'active' : ''}`}
                  onClick={() => onChangeMode('chat')}
                  title="Conversation & explanation"
                >
                  <MessageSquare size={11} /> Chat
                </button>
                <button
                  type="button"
                  className={`mode-btn ${activeMode === 'plan' ? 'active' : ''}`}
                  onClick={() => onChangeMode('plan')}
                  title="Read-only workspace inspection & structured planner"
                >
                  <Compass size={11} /> Plan
                </button>
                <button
                  type="button"
                  className={`mode-btn ${activeMode === 'build' ? 'active' : ''}`}
                  onClick={() => onChangeMode('build')}
                  title="Multi-model generation, enhancement & repair"
                >
                  <Hammer size={11} /> Build
                </button>
              </div>

              {/* Attachment control */}
              <div ref={attachRef} style={{ position: 'relative' }}>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setAttachMenuOpen((v) => !v)}
                  title="Attach read-only workspace file context"
                >
                  <Paperclip size={11} /> Attach
                </button>
                {attachMenuOpen && (
                  <div
                    className="menu-popover"
                    style={{
                      bottom: 'calc(100% + 6px)',
                      top: 'auto',
                      minWidth: 240,
                      maxHeight: 240,
                      overflowY: 'auto',
                    }}
                  >
                    {Array.from(
                      new Set([...Object.keys(files), ...workspacePaths])
                    )
                      .sort()
                      .slice(0, 60)
                      .map((path) => (
                        <button
                          key={path}
                          type="button"
                          className="menu-item"
                          onClick={() => addFileAttachment(path)}
                        >
                          <span>{path}</span>
                        </button>
                      ))}
                  </div>
                )}
              </div>

              {/* Model selector for Chat or active role info for Plan/Build */}
              {activeMode === 'chat' ? (
                <select
                  className="studio-select"
                  value={selectedModelId}
                  onChange={(e) => onChangeModel(e.target.value)}
                  aria-label="Select chat model"
                >
                  {models.length === 0 ? (
                    <option value="">No local Ollama models</option>
                  ) : (
                    models
                      .filter((m) => m.status !== 'idle')
                      .map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name}
                        </option>
                      ))
                  )}
                </select>
              ) : (
                <span
                  className="studio-select"
                  style={{ display: 'inline-flex', alignItems: 'center', color: 'var(--text-muted)', cursor: 'default' }}
                  title="Configured role routing (requirements / architect / developer / debugger)"
                >
                  {activeMode === 'plan'
                    ? `Architect: ${roleAssignments?.architect?.model ?? 'qwen3:4b'}`
                    : `Dev: ${roleAssignments?.developer?.model ?? 'qwen2.5-coder:7b'}`}
                </span>
              )}

              {/* Auto-approve shown only in Build mode */}
              {activeMode === 'build' && (
                <button
                  type="button"
                  className="btn-secondary"
                  style={{
                    borderColor:
                      approvalScope === 'safe-auto'
                        ? 'var(--accent-border)'
                        : 'var(--border)',
                    color:
                      approvalScope === 'safe-auto'
                        ? 'var(--accent)'
                        : 'var(--text-muted)',
                  }}
                  onClick={onToggleApprovalScope}
                  title="Toggle auto-approve for safe edits"
                >
                  <ShieldCheck size={11} />
                  {approvalScope === 'safe-auto' ? 'Auto-Approve' : 'Manual Review'}
                </button>
              )}
            </div>

            <div className="composer-right-controls">
              {/* Advanced settings hidden inside compact menu */}
              <div ref={settingsRef} style={{ position: 'relative' }}>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setSettingsMenuOpen((v) => !v)}
                  title="Conversation & editor settings"
                >
                  <SlidersHorizontal size={13} />
                </button>
                {settingsMenuOpen && (
                  <div
                    className="menu-popover"
                    style={{
                      bottom: 'calc(100% + 6px)',
                      top: 'auto',
                      right: 0,
                      left: 'auto',
                      minWidth: 220,
                    }}
                  >
                    <div style={{ padding: '4px 8px 6px' }}>
                      <div
                        style={{
                          fontSize: 10.5,
                          color: 'var(--text-dim)',
                          marginBottom: 4,
                        }}
                      >
                        Conversation
                      </div>
                      <select
                        className="studio-select"
                        style={{ width: '100%' }}
                        value={activeSession?.id ?? ''}
                        onChange={(e) => {
                          onSelectSession(e.target.value);
                          setSettingsMenuOpen(false);
                        }}
                      >
                        {sessions.map((s) => (
                          <option key={s.id} value={s.id}>
                            {s.title}
                          </option>
                        ))}
                      </select>
                    </div>
                    <button
                      type="button"
                      className="menu-item"
                      onClick={() => {
                        onNewSession();
                        setSettingsMenuOpen(false);
                      }}
                    >
                      <span>New Conversation</span>
                    </button>
                    <button
                      type="button"
                      className="menu-item"
                      onClick={() => {
                        onClearSession();
                        setSettingsMenuOpen(false);
                      }}
                    >
                      <span>Clear Messages</span>
                    </button>
                    <button
                      type="button"
                      className="menu-item"
                      onClick={() => {
                        onToggleWordWrap();
                        setSettingsMenuOpen(false);
                      }}
                    >
                      <span>Editor Word Wrap</span>
                      <span className="menu-shortcut">
                        {wordWrap ? 'On' : 'Off'}
                      </span>
                    </button>
                    <button
                      type="button"
                      className="menu-item"
                      onClick={() => {
                        onToggleMinimap();
                        setSettingsMenuOpen(false);
                      }}
                    >
                      <span>Editor Minimap</span>
                      <span className="menu-shortcut">
                        {showMinimap ? 'On' : 'Off'}
                      </span>
                    </button>

                    <div
                      style={{
                        borderTop: '1px solid var(--border-subtle)',
                        marginTop: 6,
                        padding: '6px 8px 4px',
                      }}
                    >
                      <div
                        style={{
                          fontSize: 10.5,
                          color: 'var(--text-dim)',
                          marginBottom: 4,
                        }}
                      >
                        Installed Ollama Inventory ({models.filter((m) => m.status !== 'idle').length})
                      </div>
                      <div style={{ maxHeight: 110, overflowY: 'auto' }}>
                        {models.length === 0 ? (
                          <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                            No Ollama models discovered
                          </div>
                        ) : (
                          models.map((m) => (
                            <div
                              key={m.id}
                              style={{
                                display: 'flex',
                                justifyContent: 'space-between',
                                alignItems: 'center',
                                gap: 6,
                                fontSize: 10.5,
                                padding: '2px 0',
                                color:
                                  m.status === 'idle'
                                    ? 'var(--text-dim)'
                                    : 'var(--text-primary)',
                              }}
                            >
                              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                {m.name}
                              </span>
                              <span style={{ color: 'var(--text-dim)', flexShrink: 0 }}>
                                {m.status === 'idle' ? 'missing' : 'installed'}
                              </span>
                            </div>
                          ))
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {isStreaming ? (
                <button
                  type="button"
                  className="btn-danger"
                  disabled={Boolean(isStopping)}
                  onClick={onStopStreaming}
                >
                  <Square size={11} /> {isStopping ? 'Stopping...' : 'Stop'}
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-primary"
                  disabled={!draft.trim()}
                  onClick={handleSubmit}
                >
                  <Send size={11} /> Send
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
