import Editor, { loader, type OnMount } from '@monaco-editor/react';
import * as monaco from 'monaco-editor';
import {
  Check,
  ChevronRight,
  Code2,
  FileCode2,
  GitCompare,
  Play,
  RotateCcw,
  Save,
  X,
} from 'lucide-react';
import { useEffect, useMemo, useRef } from 'react';
import type {
  MockDiffProposal,
  ThemeMode,
  VirtualFile,
} from '../types/studio';
import { computeLineDiff } from '../utils/diff';

loader.config({ monaco });

interface EditorAreaProps {
  files: Record<string, VirtualFile>;
  openTabs: string[];
  activeFilePath: string | null;
  theme: ThemeMode;
  wordWrap: boolean;
  showMinimap: boolean;
  activeDiff: MockDiffProposal | null;
  viewMode: 'code' | 'diff';
  jumpToLine: { path: string; line: number; nonce: number } | null;
  onSelectTab: (path: string) => void;
  onCloseTab: (path: string) => void;
  onUpdateFileContent: (path: string, content: string) => void;
  onSaveFile: (path: string) => void;
  onRevertFile: (path: string) => void;
  onCursorChange: (pos: { line: number; column: number }) => void;
  onSwitchViewMode: (mode: 'code' | 'diff') => void;
  onAcceptDiff: (diffId: string) => void;
  onRejectDiff: (diffId: string) => void;
  onRunActiveFile?: (path: string) => void;
}

const RUNNABLE_EXTENSIONS = ['.py', '.pyw', '.js', '.mjs', '.cjs', '.ps1'];

function isRunnableFile(path: string): boolean {
  const lower = path.toLowerCase();
  return RUNNABLE_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

export function EditorArea({
  files,
  openTabs,
  activeFilePath,
  theme,
  wordWrap,
  showMinimap,
  activeDiff,
  viewMode,
  jumpToLine,
  onSelectTab,
  onCloseTab,
  onUpdateFileContent,
  onSaveFile,
  onRevertFile,
  onCursorChange,
  onSwitchViewMode,
  onAcceptDiff,
  onRejectDiff,
  onRunActiveFile,
}: EditorAreaProps) {
  const editorRef = useRef<monaco.editor.IStandaloneCodeEditor | null>(null);
  const monacoDefinedRef = useRef(false);

  const activeFile = activeFilePath ? files[activeFilePath] : null;
  const isDirty = activeFile
    ? activeFile.content !== activeFile.savedContent
    : false;

  const hasDiffSelected = Boolean(activeDiff);
  const canApproveStaged = Boolean(
    activeDiff &&
      activeDiff.commitState === 'staged' &&
      activeDiff.status === 'pending'
  );
  const showDiffView = viewMode === 'diff' && hasDiffSelected && activeDiff;

  const computedDiff = useMemo(() => {
    if (!activeDiff) return null;
    return computeLineDiff(
      activeDiff.originalContent,
      activeDiff.proposedContent
    );
  }, [activeDiff]);

  useEffect(() => {
    if (
      jumpToLine &&
      editorRef.current &&
      jumpToLine.path === activeFilePath &&
      !showDiffView
    ) {
      editorRef.current.revealLineInCenter(jumpToLine.line);
      editorRef.current.setPosition({
        lineNumber: jumpToLine.line,
        column: 1,
      });
      editorRef.current.focus();
    }
  }, [jumpToLine, activeFilePath, showDiffView]);

  const handleBeforeMount = (monacoInstance: typeof monaco) => {
    if (monacoDefinedRef.current) return;
    monacoDefinedRef.current = true;

    monacoInstance.editor.defineTheme('yok-dark', {
      base: 'vs-dark',
      inherit: true,
      rules: [
        { token: 'comment', foreground: '64748B', fontStyle: 'italic' },
        { token: 'keyword', foreground: '2DD4BF' },
        { token: 'string', foreground: 'A7F3D0' },
        { token: 'number', foreground: 'FBBF24' },
        { token: 'type', foreground: '7DD3FC' },
      ],
      colors: {
        'editor.background': '#0B1218',
        'editor.foreground': '#E8F0F3',
        'editorLineNumber.foreground': '#475569',
        'editorLineNumber.activeForeground': '#2DD4BF',
        'editor.lineHighlightBackground': '#131D25',
        'editor.selectionBackground': '#2DD4BF2A',
        'editorCursor.foreground': '#2DD4BF',
        'editorWidget.background': '#17222B',
        'editorWidget.border': '#30404A',
      },
    });

    monacoInstance.editor.defineTheme('yok-light', {
      base: 'vs',
      inherit: true,
      rules: [
        { token: 'comment', foreground: '64748B', fontStyle: 'italic' },
        { token: 'keyword', foreground: '0D9488' },
      ],
      colors: {
        'editor.background': '#FFFFFF',
        'editor.foreground': '#0F172A',
        'editorLineNumber.activeForeground': '#0D9488',
        'editor.lineHighlightBackground': '#F1F5F9',
        'editorCursor.foreground': '#0D9488',
      },
    });
  };

  const handleMount: OnMount = (editor) => {
    editorRef.current = editor;
    editor.onDidChangeCursorPosition((e) => {
      onCursorChange({
        line: e.position.lineNumber,
        column: e.position.column,
      });
    });
  };

  const pathSegments = activeFilePath ? activeFilePath.split('/') : [];

  return (
    <section className="editor-stage" aria-label="Code Editor">
      <div className="editor-tabs-bar">
        <div className="editor-tabs-list">
          {openTabs.map((path) => {
            const file = files[path];
            if (!file) return null;
            const dirty = file.content !== file.savedContent;
            const active = !showDiffView && activeFilePath === path;
            return (
              <div
                key={path}
                role="tab"
                tabIndex={0}
                aria-selected={active}
                className={`editor-tab ${active ? 'active' : ''}`}
                onClick={() => {
                  onSwitchViewMode('code');
                  onSelectTab(path);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    onSwitchViewMode('code');
                    onSelectTab(path);
                  }
                }}
              >
                <FileCode2 size={12} style={{ color: 'var(--accent)' }} />
                <span>{file.name}</span>
                {dirty && <span className="dirty-dot" title="Unsaved" />}
                <span
                  role="button"
                  aria-label={`Close ${file.name}`}
                  className="tab-close"
                  onClick={(e) => {
                    e.stopPropagation();
                    onCloseTab(path);
                  }}
                >
                  <X size={11} />
                </span>
              </div>
            );
          })}

          {hasDiffSelected && activeDiff && (
            <button
              type="button"
              className={`editor-tab ${showDiffView ? 'active' : ''}`}
              onClick={() => onSwitchViewMode('diff')}
            >
              <GitCompare size={12} style={{ color: 'var(--accent)' }} />
              <span>
                {canApproveStaged ? 'Pending Diff' : 'Diff'}:{' '}
                {activeDiff.filePath.split('/').pop()}
              </span>
            </button>
          )}
        </div>

        <div className="editor-toolbar-actions">
          {hasDiffSelected && (
            <button
              type="button"
              className="btn-secondary"
              style={{ height: 22 }}
              onClick={() =>
                onSwitchViewMode(showDiffView ? 'code' : 'diff')
              }
            >
              {showDiffView ? (
                <>
                  <Code2 size={11} /> Code
                </>
              ) : (
                <>
                  <GitCompare size={11} /> View Diff
                </>
              )}
            </button>
          )}
          {!showDiffView && activeFile && isDirty && (
            <>
              <button
                type="button"
                className="btn-secondary"
                style={{ height: 22 }}
                onClick={() => onRevertFile(activeFile.path)}
                title="Revert unsaved edits"
              >
                <RotateCcw size={11} /> Revert
              </button>
              <button
                type="button"
                className="btn-primary"
                style={{ height: 22 }}
                onClick={() => onSaveFile(activeFile.path)}
                title="Save (Ctrl+S)"
              >
                <Save size={11} /> Save
              </button>
            </>
          )}
          {!showDiffView && activeFile && onRunActiveFile && isRunnableFile(activeFile.path) && (
            <button
              type="button"
              className="btn-secondary"
              style={{ height: 22 }}
              onClick={() => onRunActiveFile(activeFile.path)}
              title="Run active file in integrated PowerShell terminal"
            >
              <Play size={11} /> Run
            </button>
          )}
        </div>
      </div>

      <div className="breadcrumbs-bar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          {showDiffView && activeDiff ? (
            <span>
              Diff Review · <strong>{activeDiff.filePath}</strong>
            </span>
          ) : pathSegments.length > 0 ? (
            pathSegments.map((seg, i) => (
              <span
                key={`${seg}-${i}`}
                style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
              >
                {i > 0 && (
                  <ChevronRight size={11} style={{ color: 'var(--text-dim)' }} />
                )}
                <span
                  style={{
                    color:
                      i === pathSegments.length - 1
                        ? 'var(--text-primary)'
                        : 'var(--text-dim)',
                  }}
                >
                  {seg}
                </span>
              </span>
            ))
          ) : (
            <span>No file selected</span>
          )}
        </div>
      </div>

      <div className="editor-mount">
        {showDiffView && activeDiff && computedDiff ? (
          <div className="diff-view-shell">
            <div className="diff-banner">
              <div>
                <div style={{ fontWeight: 600, fontSize: 12.5 }}>
                  {activeDiff.title}
                </div>
                <div
                  style={{
                    fontSize: 11.5,
                    color: 'var(--text-muted)',
                    marginTop: 2,
                  }}
                >
                  {activeDiff.summary} ·{' '}
                  <span style={{ color: 'var(--status-success)' }}>
                    +{computedDiff.additions}
                  </span>{' '}
                  <span style={{ color: 'var(--status-error)' }}>
                    -{computedDiff.deletions}
                  </span>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                {canApproveStaged ? (
                  <>
                    <button
                      type="button"
                      className="btn-danger"
                      onClick={() => onRejectDiff(activeDiff.id)}
                    >
                      <X size={12} /> Reject
                    </button>
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={() => onAcceptDiff(activeDiff.id)}
                    >
                      <Check size={12} /> Accept Patch
                    </button>
                  </>
                ) : (
                  <span
                    style={{
                      fontSize: 11,
                      padding: '2px 8px',
                      borderRadius: 4,
                      border: '1px solid var(--border)',
                      color: 'var(--status-success)',
                      background: 'var(--bg-input)',
                    }}
                  >
                    Committed to Disk (Read-Only Diff)
                  </span>
                )}
              </div>
            </div>

            <div className="diff-code-scroll">
              {computedDiff.lines.map((line, idx) => (
                <div key={idx} className={`diff-line ${line.type}`}>
                  <span className="diff-ln">{line.oldLineNumber ?? ''}</span>
                  <span className="diff-ln">{line.newLineNumber ?? ''}</span>
                  <span>
                    {line.type === 'add'
                      ? '+'
                      : line.type === 'remove'
                        ? '-'
                        : ' '}
                  </span>
                  <span>{line.text}</span>
                </div>
              ))}
            </div>
          </div>
        ) : activeFile ? (
          <Editor
            height="100%"
            path={activeFile.path}
            language={activeFile.language}
            value={activeFile.content}
            theme={theme === 'dark' ? 'yok-dark' : 'yok-light'}
            beforeMount={handleBeforeMount}
            onMount={handleMount}
            onChange={(val) => onUpdateFileContent(activeFile.path, val ?? '')}
            options={{
              fontSize: 13,
              fontFamily:
                "'JetBrains Mono', 'Cascadia Code', Consolas, monospace",
              minimap: { enabled: showMinimap },
              wordWrap: wordWrap ? 'on' : 'off',
              smoothScrolling: true,
              scrollBeyondLastLine: false,
              padding: { top: 10, bottom: 10 },
              renderLineHighlight: 'line',
              tabSize: 2,
              automaticLayout: true,
            }}
          />
        ) : (
          <div
            style={{
              height: '100%',
              display: 'grid',
              placeItems: 'center',
              color: 'var(--text-muted)',
              fontSize: 12.5,
            }}
          >
            Select a file from Explorer or press Ctrl+K.
          </div>
        )}
      </div>
    </section>
  );
}
