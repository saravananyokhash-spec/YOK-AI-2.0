import { Bot, Command, Moon, Sun } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { StudioPreferences } from '../types/studio';

interface TopBarProps {
  preferences: StudioPreferences;
  isStreaming: boolean;
  isStopping?: boolean;
  hasPendingApproval?: boolean;
  backendConnected: boolean;
  ollamaConnected: boolean;
  onToggleTheme: () => void;
  onToggleExplorer: () => void;
  onToggleAgentPanel: () => void;
  onToggleBottomPanel: () => void;
  onOpenCommandPalette: () => void;
  onSaveActiveFile: () => void;
  onNewDemoFile: () => void;
  onResetWorkspace: () => void;
}

export function TopBar({
  preferences,
  isStreaming,
  isStopping,
  hasPendingApproval,
  backendConnected,
  ollamaConnected,
  onToggleTheme,
  onToggleExplorer,
  onToggleAgentPanel,
  onToggleBottomPanel,
  onOpenCommandPalette,
  onSaveActiveFile,
  onNewDemoFile,
  onResetWorkspace,
}: TopBarProps) {
  const [openMenu, setOpenMenu] = useState<'file' | 'view' | null>(null);
  const stripRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (stripRef.current && !stripRef.current.contains(e.target as Node)) {
        setOpenMenu(null);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, []);

  return (
    <header className="topbar">
      <div className="topbar-left" ref={stripRef}>
        <div className="brand-mark">
          <div className="brand-logo-box">
            <Bot size={13} />
          </div>
          <span>YOK-AI Studio</span>
        </div>

        <nav className="menu-strip" aria-label="Studio Menu">
          <div className="menu-dropdown-wrap">
            <button
              type="button"
              className={`menu-btn ${openMenu === 'file' ? 'open' : ''}`}
              onClick={() => setOpenMenu(openMenu === 'file' ? null : 'file')}
            >
              File
            </button>
            {openMenu === 'file' && (
              <div className="menu-popover">
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onNewDemoFile();
                    setOpenMenu(null);
                  }}
                >
                  <span>New File</span>
                </button>
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onSaveActiveFile();
                    setOpenMenu(null);
                  }}
                >
                  <span>Save Active File</span>
                  <span className="menu-shortcut">Ctrl+S</span>
                </button>
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onResetWorkspace();
                    setOpenMenu(null);
                  }}
                >
                  <span>Reset Workspace</span>
                </button>
              </div>
            )}
          </div>

          <div className="menu-dropdown-wrap">
            <button
              type="button"
              className={`menu-btn ${openMenu === 'view' ? 'open' : ''}`}
              onClick={() => setOpenMenu(openMenu === 'view' ? null : 'view')}
            >
              View
            </button>
            {openMenu === 'view' && (
              <div className="menu-popover">
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onOpenCommandPalette();
                    setOpenMenu(null);
                  }}
                >
                  <span>Command Palette</span>
                  <span className="menu-shortcut">Ctrl+K</span>
                </button>
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onToggleExplorer();
                    setOpenMenu(null);
                  }}
                >
                  <span>
                    {preferences.explorerCollapsed ? 'Show' : 'Hide'} Explorer
                  </span>
                </button>
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onToggleAgentPanel();
                    setOpenMenu(null);
                  }}
                >
                  <span>
                    {preferences.agentPanelCollapsed ? 'Show' : 'Hide'} Agent
                    Panel
                  </span>
                </button>
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onToggleBottomPanel();
                    setOpenMenu(null);
                  }}
                >
                  <span>
                    {preferences.bottomPanelCollapsed ? 'Show' : 'Hide'} Bottom
                    Panel
                  </span>
                </button>
              </div>
            )}
          </div>
        </nav>
      </div>

      <div className="topbar-center">
        <button
          type="button"
          className="cmd-trigger-btn"
          onClick={onOpenCommandPalette}
          title="Command Palette (Ctrl+K)"
        >
          <Command size={12} />
          <span>Search commands & files...</span>
          <span className="kbd-chip">Ctrl+K</span>
        </button>
      </div>

      <div className="topbar-right">
        <div
          className="global-demo-pill"
          title={
            !backendConnected
              ? 'Studio API backend disconnected'
              : ollamaConnected
                ? 'Connected to local FastAPI Studio API & local Ollama'
                : 'Connected to local FastAPI Studio API (Ollama unreachable)'
          }
        >
          <span
            className={`pulse-dot ${isStreaming ? 'running' : ''}`}
            style={{
              background: !backendConnected
                ? 'var(--status-error)'
                : ollamaConnected
                  ? 'var(--status-success)'
                  : 'var(--status-warning)',
            }}
          />
          <span>
            {isStopping
              ? 'Stopping Run...'
              : hasPendingApproval
                ? 'Awaiting Approval'
                : isStreaming
                  ? `Running · ${preferences.activeMode.toUpperCase()}`
                  : !backendConnected
                    ? 'Backend Offline'
                    : ollamaConnected
                      ? 'Local Ollama Ready'
                      : 'Ollama Offline'}
          </span>
        </div>

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          title={`Switch to ${preferences.theme === 'dark' ? 'light' : 'dark'} theme`}
        >
          {preferences.theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
        </button>
      </div>
    </header>
  );
}
