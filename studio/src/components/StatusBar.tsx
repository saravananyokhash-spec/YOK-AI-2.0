import { AlertTriangle, FolderGit2, GitBranch, XCircle } from 'lucide-react';
import type { AgentMode, ProblemItem } from '../types/studio';

interface StatusBarProps {
  workspaceName: string;
  gitBranch: string | null;
  backendConnected: boolean;
  ollamaConnected: boolean;
  activeFilePath: string | null;
  cursorPos: { line: number; column: number };
  problems: ProblemItem[];
  activeMode: AgentMode;
  onOpenProblems: () => void;
}

export function StatusBar({
  workspaceName,
  gitBranch,
  backendConnected,
  ollamaConnected,
  activeFilePath,
  cursorPos,
  problems,
  activeMode,
  onOpenProblems,
}: StatusBarProps) {
  const errorCount = problems.filter((p) => p.severity === 'error').length;
  const warnCount = problems.filter((p) => p.severity === 'warning').length;

  return (
    <footer className="statusbar">
      <div className="statusbar-group">
        <span className="statusbar-item">
          <FolderGit2 size={12} style={{ color: 'var(--accent)' }} />
          <span>{workspaceName || 'No workspace'}</span>
        </span>

        <span className="statusbar-item">
          <GitBranch size={12} />
          <span>{gitBranch || 'no git'}</span>
        </span>

        <span
          className="statusbar-item"
          style={{
            color: !backendConnected
              ? 'var(--status-error)'
              : ollamaConnected
                ? 'var(--status-success)'
                : 'var(--status-warning)',
          }}
        >
          <span>
            {!backendConnected
              ? 'API Offline'
              : ollamaConnected
                ? 'Ollama Ready'
                : 'Ollama Offline'}
          </span>
        </span>

        <button
          type="button"
          className="statusbar-item"
          onClick={onOpenProblems}
          style={{
            border: 'none',
            background: 'transparent',
            padding: 0,
            cursor: 'pointer',
          }}
          title="Open Problems panel"
        >
          <XCircle
            size={12}
            style={{ color: errorCount > 0 ? 'var(--status-error)' : undefined }}
          />
          <span>{errorCount}</span>
          <AlertTriangle
            size={12}
            style={{
              marginLeft: 4,
              color: warnCount > 0 ? 'var(--status-warning)' : undefined,
            }}
          />
          <span>{warnCount}</span>
        </button>
      </div>

      <div className="statusbar-group">
        {activeFilePath && (
          <span className="statusbar-item">
            Ln {cursorPos.line}, Col {cursorPos.column}
          </span>
        )}
        <span className="statusbar-item">UTF-8</span>
        <span className="statusbar-item" style={{ textTransform: 'capitalize' }}>
          {activeMode}
        </span>
      </div>
    </footer>
  );
}
