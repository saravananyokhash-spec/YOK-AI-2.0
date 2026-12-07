import { FitAddon } from '@xterm/addon-fit';
import { Terminal } from '@xterm/xterm';
import '@xterm/xterm/css/xterm.css';
import {
  Eraser,
  Plus,
  ShieldAlert,
  Square,
  Terminal as TerminalIcon,
  Trash2,
} from 'lucide-react';
import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react';
import {
  type TerminalSessionSummary,
  studioApi,
} from '../services/studioApi';
import type { ThemeMode } from '../types/studio';

export interface TerminalPanelHandle {
  createSessionInCurrentWorkspace: () => Promise<string | null>;
  runCommandInWorkspace: (command: string, targetWorkspacePath: string) => Promise<void>;
}

interface TerminalPanelProps {
  theme: ThemeMode;
  workspaceName: string;
  workspacePath: string;
  backendConnected: boolean;
  visible: boolean;
  onWorkspaceActivity?: () => void;
}

interface ManagedSession {
  meta: TerminalSessionSummary;
  wsPath: string;
  wsToken: string;
  connectionState: 'connecting' | 'connected' | 'disconnected' | 'exited';
}

interface TerminalRuntime {
  term: Terminal;
  fit: FitAddon;
  ws: WebSocket | null;
  container: HTMLDivElement | null;
  resizeObserver: ResizeObserver | null;
  disposeData: { dispose: () => void } | null;
  pendingCommands: string[];
}

function buildXtermTheme(theme: ThemeMode) {
  return theme === 'dark'
    ? {
        background: '#0B1218',
        foreground: '#E8F0F3',
        cursor: '#2DD4BF',
        selectionBackground: '#2DD4BF33',
        cyan: '#2DD4BF',
        green: '#34D399',
        yellow: '#FBBF24',
        red: '#F87171',
        brightBlack: '#64748B',
      }
    : {
        background: '#FFFFFF',
        foreground: '#0F172A',
        cursor: '#0D9488',
        selectionBackground: '#0D948833',
        cyan: '#0D9488',
        green: '#059669',
        yellow: '#D97706',
        red: '#DC2626',
      };
}

export const TerminalPanel = forwardRef<TerminalPanelHandle, TerminalPanelProps>(
  function TerminalPanel(
    {
      theme,
      workspaceName,
      workspacePath,
      backendConnected,
      visible,
      onWorkspaceActivity,
    },
    ref
  ) {
    const [sessions, setSessions] = useState<ManagedSession[]>([]);
    const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
    const [creating, setCreating] = useState(false);
    const [lastError, setLastError] = useState<string | null>(null);

    const runtimesRef = useRef<Map<string, TerminalRuntime>>(new Map());
    const sessionsRef = useRef<ManagedSession[]>([]);
    const activeIdRef = useRef<string | null>(null);
    const autoInitAttemptedRef = useRef(false);
    const activityTimerRef = useRef<number | null>(null);
    const onWorkspaceActivityRef = useRef(onWorkspaceActivity);

    useEffect(() => {
      sessionsRef.current = sessions;
    }, [sessions]);

    useEffect(() => {
      activeIdRef.current = activeSessionId;
    }, [activeSessionId]);

    useEffect(() => {
      onWorkspaceActivityRef.current = onWorkspaceActivity;
    }, [onWorkspaceActivity]);

    const scheduleWorkspaceSync = useCallback(() => {
      if (activityTimerRef.current !== null) {
        window.clearTimeout(activityTimerRef.current);
      }
      activityTimerRef.current = window.setTimeout(() => {
        activityTimerRef.current = null;
        onWorkspaceActivityRef.current?.();
      }, 650);
    }, []);

    const disposeRuntime = useCallback((sessionId: string) => {
      const rt = runtimesRef.current.get(sessionId);
      if (!rt) return;
      runtimesRef.current.delete(sessionId);
      rt.resizeObserver?.disconnect();
      rt.disposeData?.dispose();
      if (rt.ws && rt.ws.readyState < WebSocket.CLOSING) {
        rt.ws.close();
      }
      rt.term.dispose();
    }, []);

    useEffect(() => {
      const xtermTheme = buildXtermTheme(theme);
      for (const rt of runtimesRef.current.values()) {
        rt.term.options.theme = xtermTheme;
      }
    }, [theme]);

    const fitAndNotify = useCallback((sessionId: string) => {
      const rt = runtimesRef.current.get(sessionId);
      if (!rt || !rt.container) return;
      if (rt.container.clientWidth < 40 || rt.container.clientHeight < 20) return;
      try {
        rt.fit.fit();
        if (rt.ws && rt.ws.readyState === WebSocket.OPEN) {
          rt.ws.send(
            JSON.stringify({
              type: 'resize',
              cols: rt.term.cols,
              rows: rt.term.rows,
            })
          );
        }
      } catch {
        // Ignore fit races while panel unmounts or collapses
      }
    }, []);

    const mountSessionHost = useCallback(
      (sessionId: string, hostEl: HTMLDivElement | null) => {
        if (!hostEl) return;
        const existing = runtimesRef.current.get(sessionId);
        if (existing) {
          if (existing.container !== hostEl) {
            existing.container = hostEl;
            fitAndNotify(sessionId);
          }
          return;
        }

        const session = sessionsRef.current.find((s) => s.meta.session_id === sessionId);
        if (!session) return;

        const term = new Terminal({
          cursorBlink: true,
          fontSize: 12,
          scrollback: 5000,
          fontFamily: "'JetBrains Mono', 'Cascadia Code', Consolas, monospace",
          theme: buildXtermTheme(theme),
        });
        const fit = new FitAddon();
        term.loadAddon(fit);
        term.open(hostEl);

        term.attachCustomKeyEventHandler((ev: KeyboardEvent) => {
          if (ev.type !== 'keydown') return true;
          const key = ev.key.toLowerCase();
          if (ev.ctrlKey && !ev.altKey && key === 'c') {
            if (term.hasSelection()) {
              const selected = term.getSelection();
              if (selected && navigator.clipboard) {
                void navigator.clipboard.writeText(selected);
              }
              term.clearSelection();
              return false;
            }
            return true;
          }
          if (ev.ctrlKey && ev.shiftKey && !ev.altKey && key === 'c') {
            if (term.hasSelection() && navigator.clipboard) {
              void navigator.clipboard.writeText(term.getSelection());
            }
            return false;
          }
          if (ev.ctrlKey && ev.shiftKey && !ev.altKey && key === 'v') {
            if (navigator.clipboard) {
              void navigator.clipboard.readText().then((clip) => {
                if (clip && rt.ws && rt.ws.readyState === WebSocket.OPEN) {
                  rt.ws.send(JSON.stringify({ type: 'input', data: clip }));
                }
              });
            }
            return false;
          }
          return true;
        });

        const wsUrl = studioApi.buildTerminalWsUrl(session.wsPath, session.wsToken);
        const ws = new WebSocket(wsUrl);

        const rt: TerminalRuntime = {
          term,
          fit,
          ws,
          container: hostEl,
          resizeObserver: null,
          disposeData: null,
          pendingCommands: [],
        };
        runtimesRef.current.set(sessionId, rt);

        ws.onopen = () => {
          setSessions((prev) =>
            prev.map((s) =>
              s.meta.session_id === sessionId
                ? { ...s, connectionState: 'connected' }
                : s
            )
          );
          fitAndNotify(sessionId);
          term.focus();
          while (rt.pendingCommands.length > 0 && ws.readyState === WebSocket.OPEN) {
            const cmd = rt.pendingCommands.shift();
            if (cmd) {
              ws.send(JSON.stringify({ type: 'input', data: cmd }));
            }
          }
        };

        ws.onmessage = (event) => {
          try {
            const msg = JSON.parse(String(event.data)) as {
              type?: string;
              data?: string;
              status?: 'running' | 'exited';
              exit_code?: number | null;
              detail?: string;
            };
            if (msg.type === 'output' && typeof msg.data === 'string') {
              term.write(msg.data);
            } else if (msg.type === 'status' && msg.status) {
              const nextStatus = msg.status;
              setSessions((prev) =>
                prev.map((s) =>
                  s.meta.session_id === sessionId
                    ? {
                        ...s,
                        meta: {
                          ...s.meta,
                          status: nextStatus,
                          exit_code: msg.exit_code ?? s.meta.exit_code,
                        },
                        connectionState:
                          nextStatus === 'exited' ? 'exited' : s.connectionState,
                      }
                    : s
                )
              );
              if (nextStatus === 'exited') {
                term.writeln(
                  `\r\n\x1b[90m[PowerShell exited with code ${msg.exit_code ?? 0}]\x1b[0m`
                );
                scheduleWorkspaceSync();
              }
            } else if (msg.type === 'error' && msg.detail) {
              setLastError(msg.detail);
              term.writeln(`\r\n\x1b[31m[Terminal error] ${msg.detail}\x1b[0m`);
            }
          } catch {
            // Ignore unexpected frames cleanly
          }
        };

        ws.onerror = () => {
          setSessions((prev) =>
            prev.map((s) =>
              s.meta.session_id === sessionId && s.connectionState !== 'exited'
                ? { ...s, connectionState: 'disconnected' }
                : s
            )
          );
        };

        ws.onclose = () => {
          setSessions((prev) =>
            prev.map((s) =>
              s.meta.session_id === sessionId
                ? {
                    ...s,
                    connectionState:
                      s.meta.status === 'exited' ? 'exited' : 'disconnected',
                  }
                : s
            )
          );
        };

        rt.disposeData = term.onData((data) => {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'input', data }));
            if (data.includes('\r')) {
              scheduleWorkspaceSync();
            }
          }
        });

        const ro = new ResizeObserver(() => fitAndNotify(sessionId));
        ro.observe(hostEl);
        rt.resizeObserver = ro;
        window.setTimeout(() => fitAndNotify(sessionId), 20);
      },
      [fitAndNotify, scheduleWorkspaceSync, theme]
    );

    const createNewSession = useCallback(async (): Promise<string | null> => {
      if (!backendConnected) {
        setLastError('Studio backend offline — cannot open PowerShell session.');
        return null;
      }
      setCreating(true);
      setLastError(null);
      try {
        const currentRt = activeIdRef.current
          ? runtimesRef.current.get(activeIdRef.current)
          : undefined;
        const cols = currentRt?.term.cols && currentRt.term.cols >= 20 ? currentRt.term.cols : 100;
        const rows = currentRt?.term.rows && currentRt.term.rows >= 5 ? currentRt.term.rows : 24;
        const created = await studioApi.createTerminal({ cols, rows });
        const managed: ManagedSession = {
          meta: created,
          wsPath: created.ws_path,
          wsToken: created.ws_token,
          connectionState: 'connecting',
        };
        setSessions((prev) => [...prev, managed]);
        setActiveSessionId(created.session_id);
        return created.session_id;
      } catch (err) {
        setLastError(err instanceof Error ? err.message : String(err));
        return null;
      } finally {
        setCreating(false);
      }
    }, [backendConnected]);

    useEffect(() => {
      if (
        visible &&
        backendConnected &&
        sessions.length === 0 &&
        !creating &&
        !autoInitAttemptedRef.current
      ) {
        autoInitAttemptedRef.current = true;
        void createNewSession();
      }
    }, [backendConnected, creating, createNewSession, sessions.length, visible]);

    useEffect(() => {
      if (visible && activeSessionId) {
        window.setTimeout(() => {
          fitAndNotify(activeSessionId);
          runtimesRef.current.get(activeSessionId)?.term.focus();
        }, 30);
      }
    }, [visible, activeSessionId, fitAndNotify]);

    useEffect(() => {
      const runtimes = runtimesRef.current;
      return () => {
        if (activityTimerRef.current !== null) {
          window.clearTimeout(activityTimerRef.current);
        }
        for (const sid of Array.from(runtimes.keys())) {
          disposeRuntime(sid);
        }
      };
    }, [disposeRuntime]);

    const handleInterrupt = async () => {
      if (!activeSessionId) return;
      const rt = runtimesRef.current.get(activeSessionId);
      if (rt?.ws && rt.ws.readyState === WebSocket.OPEN) {
        rt.ws.send(JSON.stringify({ type: 'interrupt' }));
        rt.term.focus();
        return;
      }
      try {
        await studioApi.interruptTerminal(activeSessionId);
      } catch (err) {
        setLastError(err instanceof Error ? err.message : String(err));
      }
    };

    const handleClear = () => {
      if (!activeSessionId) return;
      const rt = runtimesRef.current.get(activeSessionId);
      rt?.term.clear();
      rt?.term.focus();
    };

    const handleCloseSession = async () => {
      if (!activeSessionId) return;
      const targetId = activeSessionId;
      disposeRuntime(targetId);
      try {
        await studioApi.closeTerminal(targetId);
      } catch {
        // Session may already be closed
      }
      setSessions((prev) => {
        const remaining = prev.filter((s) => s.meta.session_id !== targetId);
        setActiveSessionId((cur) =>
          cur === targetId ? (remaining[remaining.length - 1]?.meta.session_id ?? null) : cur
        );
        return remaining;
      });
    };

    useImperativeHandle(
      ref,
      () => ({
        createSessionInCurrentWorkspace: createNewSession,
        runCommandInWorkspace: async (command: string, targetWorkspacePath: string) => {
          const matching = sessionsRef.current.find(
            (s) =>
              s.meta.status === 'running' &&
              s.meta.workspace_path === targetWorkspacePath &&
              s.connectionState === 'connected'
          );
          let targetId = matching?.meta.session_id ?? null;
          if (!targetId) {
            targetId = await createNewSession();
          } else {
            setActiveSessionId(targetId);
          }
          if (!targetId) return;

          const line = command.endsWith('\r') ? command : `${command}\r`;
          const sendOrQueue = () => {
            const rt = runtimesRef.current.get(targetId);
            if (!rt) {
              window.setTimeout(sendOrQueue, 40);
              return;
            }
            if (rt.ws && rt.ws.readyState === WebSocket.OPEN) {
              rt.ws.send(JSON.stringify({ type: 'input', data: line }));
              rt.term.focus();
              scheduleWorkspaceSync();
            } else {
              rt.pendingCommands.push(line);
            }
          };
          sendOrQueue();
        },
      }),
      [createNewSession, scheduleWorkspaceSync]
    );

    const activeSession =
      sessions.find((s) => s.meta.session_id === activeSessionId) ?? null;

    const connLabel = !backendConnected
      ? 'Offline'
      : !activeSession
        ? 'No Session'
        : activeSession.connectionState === 'connected'
          ? 'Connected'
          : activeSession.connectionState === 'connecting'
            ? 'Connecting'
            : activeSession.connectionState === 'exited'
              ? `Exited (${activeSession.meta.exit_code ?? 0})`
              : 'Disconnected';

    const connColor =
      activeSession?.connectionState === 'connected' && backendConnected
        ? 'var(--status-success)'
        : activeSession?.connectionState === 'connecting'
          ? 'var(--status-warning)'
          : 'var(--status-error)';

    return (
      <div className="native-terminal-shell">
        <div className="native-terminal-toolbar">
          <div className="native-terminal-controls">
            <span className="terminal-status-pill" title={lastError ?? undefined}>
              <span
                className="status-dot"
                style={{ background: connColor, width: 7, height: 7 }}
              />
              <span>{connLabel}</span>
            </span>

            <select
              className="studio-select"
              aria-label="Terminal Session Selector"
              value={activeSessionId ?? ''}
              onChange={(e) => setActiveSessionId(e.target.value || null)}
              disabled={sessions.length === 0}
            >
              {sessions.length === 0 ? (
                <option value="">No active PowerShell</option>
              ) : (
                sessions.map((s) => (
                  <option key={s.meta.session_id} value={s.meta.session_id}>
                    {s.meta.title} · {s.meta.workspace_name} ({s.meta.status})
                  </option>
                ))
              )}
            </select>

            <button
              type="button"
              className="btn-secondary terminal-btn"
              onClick={() => void createNewSession()}
              disabled={!backendConnected || creating}
              title={`Open new PowerShell terminal in active workspace (${workspaceName}: ${workspacePath})`}
            >
              <Plus size={11} /> New ({workspaceName || 'ws'})
            </button>

            <button
              type="button"
              className="btn-secondary terminal-btn"
              onClick={() => void handleInterrupt()}
              disabled={!activeSession || activeSession.meta.status !== 'running'}
              title="Send Ctrl+C interrupt signal"
            >
              <Square size={10} /> Ctrl+C
            </button>

            <button
              type="button"
              className="btn-secondary terminal-btn"
              onClick={handleClear}
              disabled={!activeSession}
              title="Clear terminal display"
            >
              <Eraser size={11} /> Clear
            </button>

            <button
              type="button"
              className="btn-secondary terminal-btn"
              onClick={() => void handleCloseSession()}
              disabled={!activeSession}
              title="Terminate and close terminal session"
            >
              <Trash2 size={11} /> Close
            </button>
          </div>

          <div
            className="terminal-sandbox-badge"
            title="Manual terminal runs commands under the current Windows user's permissions and is not an OS sandbox."
          >
            <ShieldAlert size={11} style={{ color: 'var(--status-warning)' }} />
            <span>
              Manual PowerShell · User Permissions (No OS Sandbox)
              {activeSession ? ` · ${activeSession.meta.workspace_path}` : ''}
            </span>
          </div>
        </div>

        {lastError && (
          <div className="terminal-error-banner">
            <span>{lastError}</span>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setLastError(null)}
              title="Dismiss"
            >
              ×
            </button>
          </div>
        )}

        <div className="native-terminal-viewports">
          {sessions.length === 0 ? (
            <div className="native-terminal-empty">
              <TerminalIcon size={20} style={{ color: 'var(--accent)' }} />
              <div style={{ fontWeight: 500 }}>
                {backendConnected
                  ? 'No active Windows PowerShell terminal session'
                  : 'Connect to the local Studio backend to start PowerShell'}
              </div>
              <button
                type="button"
                className="btn-primary"
                onClick={() => void createNewSession()}
                disabled={!backendConnected || creating}
              >
                <Plus size={12} /> Open PowerShell in {workspaceName || 'workspace'}
              </button>
            </div>
          ) : (
            sessions.map((s) => {
              const isActive = s.meta.session_id === activeSessionId;
              return (
                <div
                  key={s.meta.session_id}
                  ref={(el) => mountSessionHost(s.meta.session_id, el)}
                  style={{
                    width: '100%',
                    height: '100%',
                    display: isActive ? 'block' : 'none',
                  }}
                />
              );
            })
          )}
        </div>
      </div>
    );
  }
);
