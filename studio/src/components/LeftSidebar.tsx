import {
  ChevronDown,
  ChevronRight,
  FileCode2,
  FileJson,
  FilePlus2,
  FileText,
  Folder,
  FolderOpen,
  GitCompare,
  PanelLeftClose,
  RefreshCw,
  Search,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import { buildFileTree } from '../data/demoWorkspace';
import type { RoleAssignmentInfo } from '../services/studioApi';
import type {
  ActivityRailView,
  FileTreeNode,
  MockDiffProposal,
  SimulatedModel,
  TelemetrySnapshot,
  VirtualFile,
} from '../types/studio';

interface LeftSidebarProps {
  width: number;
  activeView: ActivityRailView;
  files: Record<string, VirtualFile>;
  treeNodes?: FileTreeNode[];
  workspacePath?: string;
  activeFilePath: string | null;
  diffs: MockDiffProposal[];
  activeDiffId: string | null;
  telemetry: TelemetrySnapshot;
  models: SimulatedModel[];
  roleAssignments?: Record<string, RoleAssignmentInfo>;
  onOpenFile: (path: string) => void;
  onCreateFile: (path: string) => void;
  onSelectWorkspace?: (path: string) => void;
  onRefreshTree?: () => void;
  onSelectDiff: (diffId: string) => void;
  onCollapse: () => void;
}

function getFileIcon(name: string) {
  if (name.endsWith('.json')) {
    return <FileJson size={13} style={{ color: '#fbbf24', flexShrink: 0 }} />;
  }
  if (name.endsWith('.md')) {
    return <FileText size={13} style={{ color: '#94a3b8', flexShrink: 0 }} />;
  }
  return <FileCode2 size={13} style={{ color: 'var(--accent)', flexShrink: 0 }} />;
}

export function LeftSidebar({
  width,
  activeView,
  files,
  treeNodes,
  workspacePath,
  activeFilePath,
  diffs,
  activeDiffId,
  telemetry,
  models,
  roleAssignments,
  onOpenFile,
  onCreateFile,
  onSelectWorkspace,
  onRefreshTree,
  onSelectDiff,
  onCollapse,
}: LeftSidebarProps) {
  const [expandedFolders, setExpandedFolders] = useState<
    Record<string, boolean>
  >({
    src: true,
  });
  const [searchQuery, setSearchQuery] = useState('');
  const [creatingFile, setCreatingFile] = useState(false);
  const [newFilePath, setNewFilePath] = useState('notes_studio.md');
  const [wsInput, setWsInput] = useState(workspacePath ?? '');

  const tree = useMemo(
    () => (treeNodes && treeNodes.length > 0 ? treeNodes : buildFileTree(files)),
    [treeNodes, files]
  );

  const flatTreePaths = useMemo(() => {
    const out: string[] = [];
    const walk = (nodes: FileTreeNode[]) => {
      for (const n of nodes) {
        if (n.type === 'file') out.push(n.path);
        else if (n.children) walk(n.children);
      }
    };
    walk(tree);
    return out;
  }, [tree]);

  const searchMatches = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return [];
    const results: Array<{ path: string; line: number; preview: string }> = [];
    const matchedOpen = new Set<string>();
    for (const file of Object.values(files)) {
      const lines = file.content.split('\n');
      lines.forEach((lineText, idx) => {
        if (lineText.toLowerCase().includes(q)) {
          matchedOpen.add(file.path);
          results.push({
            path: file.path,
            line: idx + 1,
            preview: lineText.trim(),
          });
        }
      });
    }
    for (const p of flatTreePaths) {
      if (p.toLowerCase().includes(q) && !matchedOpen.has(p)) {
        results.push({
          path: p,
          line: 1,
          preview: `(file) ${p}`,
        });
      }
    }
    return results.slice(0, 40);
  }, [files, flatTreePaths, searchQuery]);

  const toggleFolder = (path: string) => {
    setExpandedFolders((prev) => ({ ...prev, [path]: !prev[path] }));
  };

  const renderNodes = (nodes: FileTreeNode[], depth: number) => {
    return nodes.map((node) => {
      if (node.type === 'folder') {
        const isOpen = expandedFolders[node.path] ?? false;
        return (
          <div key={node.id}>
            <button
              type="button"
              className="tree-row"
              style={{ paddingLeft: 6 + depth * 12 }}
              onClick={() => toggleFolder(node.path)}
            >
              {isOpen ? (
                <ChevronDown size={13} style={{ color: 'var(--text-dim)', flexShrink: 0 }} />
              ) : (
                <ChevronRight size={13} style={{ color: 'var(--text-dim)', flexShrink: 0 }} />
              )}
              {isOpen ? (
                <FolderOpen size={13} style={{ color: 'var(--accent)', flexShrink: 0 }} />
              ) : (
                <Folder size={13} style={{ color: 'var(--text-muted)', flexShrink: 0 }} />
              )}
              <span className="tree-label">{node.name}</span>
            </button>
            {isOpen && node.children && renderNodes(node.children, depth + 1)}
          </div>
        );
      }

      const vf = files[node.path];
      const isDirty = vf ? vf.content !== vf.savedContent : false;
      const isActive = activeFilePath === node.path;

      return (
        <button
          key={node.id}
          type="button"
          className={`tree-row ${isActive ? 'active' : ''}`}
          style={{ paddingLeft: 22 + depth * 12 }}
          onClick={() => onOpenFile(node.path)}
        >
          {getFileIcon(node.name)}
          <span className="tree-label">{node.name}</span>
          {isDirty && <span className="dirty-dot" title="Unsaved changes" />}
        </button>
      );
    });
  };

  const viewTitles: Record<ActivityRailView, string> = {
    explorer: 'Explorer',
    search: 'Search',
    diffs: 'Pending Diffs',
    telemetry: 'Telemetry',
    models: 'Models',
  };

  return (
    <aside className="sidebar-panel" style={{ width }}>
      <div className="panel-header">
        <span>{viewTitles[activeView]}</span>
        <div className="panel-header-actions">
          {activeView === 'explorer' && onRefreshTree && (
            <button
              type="button"
              className="icon-btn"
              onClick={onRefreshTree}
              title="Refresh workspace tree"
            >
              <RefreshCw size={12} />
            </button>
          )}
          {activeView === 'explorer' && (
            <button
              type="button"
              className="icon-btn"
              onClick={() => setCreatingFile((v) => !v)}
              title="New file"
            >
              <FilePlus2 size={13} />
            </button>
          )}
          <button
            type="button"
            className="icon-btn"
            onClick={onCollapse}
            title="Collapse sidebar"
          >
            <PanelLeftClose size={13} />
          </button>
        </div>
      </div>

      <div className="panel-scroll">
        {activeView === 'explorer' && (
          <>
            {onSelectWorkspace && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const clean = wsInput.trim();
                  if (clean) onSelectWorkspace(clean);
                }}
                style={{
                  display: 'flex',
                  gap: 4,
                  marginBottom: 8,
                  padding: '3px 5px',
                  borderRadius: 5,
                  border: '1px solid var(--border)',
                  background: 'var(--bg-input)',
                }}
                title="Active local workspace path"
              >
                <input
                  value={wsInput}
                  onChange={(e) => setWsInput(e.target.value)}
                  placeholder="Workspace path..."
                  style={{
                    flex: 1,
                    minWidth: 0,
                    border: 'none',
                    outline: 'none',
                    background: 'transparent',
                    color: 'var(--text-primary)',
                    fontSize: 11,
                  }}
                />
                <button type="submit" className="btn-secondary" style={{ padding: '1px 6px', fontSize: 10.5 }}>
                  Open
                </button>
              </form>
            )}
            {creatingFile && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const clean = newFilePath.trim().replace(/^\/+/, '');
                  if (clean) {
                    onCreateFile(clean);
                    setCreatingFile(false);
                  }
                }}
                style={{
                  display: 'flex',
                  gap: 4,
                  marginBottom: 8,
                  padding: 4,
                  borderRadius: 5,
                  border: '1px solid var(--border)',
                  background: 'var(--bg-input)',
                }}
              >
                <input
                  value={newFilePath}
                  onChange={(e) => setNewFilePath(e.target.value)}
                  placeholder="src/newFile.ts"
                  autoFocus
                  style={{
                    flex: 1,
                    minWidth: 0,
                    border: 'none',
                    outline: 'none',
                    background: 'transparent',
                    fontSize: 11.5,
                  }}
                />
                <button type="submit" className="btn-primary" style={{ height: 22, padding: '0 7px' }}>
                  Add
                </button>
              </form>
            )}
            {renderNodes(tree, 0)}
          </>
        )}

        {activeView === 'search' && (
          <div>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                padding: '4px 8px',
                borderRadius: 5,
                border: '1px solid var(--border)',
                background: 'var(--bg-input)',
                marginBottom: 8,
              }}
            >
              <Search size={13} style={{ color: 'var(--text-dim)' }} />
              <input
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search workspace..."
                style={{
                  flex: 1,
                  minWidth: 0,
                  border: 'none',
                  outline: 'none',
                  background: 'transparent',
                  fontSize: 12,
                }}
              />
            </div>
            {searchQuery.trim() === '' ? (
              <p style={{ fontSize: 11.5, color: 'var(--text-muted)', padding: '0 4px' }}>
                Type to search across open workspace files.
              </p>
            ) : searchMatches.length === 0 ? (
              <p style={{ fontSize: 11.5, color: 'var(--text-muted)', padding: '0 4px' }}>
                No matches found.
              </p>
            ) : (
              searchMatches.map((m, idx) => (
                <button
                  key={`${m.path}-${m.line}-${idx}`}
                  type="button"
                  className="flat-row"
                  style={{
                    width: '100%',
                    textAlign: 'left',
                    cursor: 'pointer',
                    border: 'none',
                    borderBottom: '1px solid var(--border-subtle)',
                    background: 'transparent',
                  }}
                  onClick={() => onOpenFile(m.path)}
                >
                  <div style={{ fontSize: 11, color: 'var(--accent)' }}>
                    {m.path}:{m.line}
                  </div>
                  <div
                    className="mono"
                    style={{
                      fontSize: 11,
                      color: 'var(--text-muted)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {m.preview}
                  </div>
                </button>
              ))
            )}
          </div>
        )}

        {activeView === 'diffs' && (
          <div>
            {diffs.length === 0 ? (
              <p style={{ fontSize: 11.5, color: 'var(--text-muted)', padding: '4px 2px' }}>
                No file changes recorded yet. Run Build mode to inspect real file diffs.
              </p>
            ) : (
              diffs.map((d) => {
                const isStagedPending =
                  d.commitState === 'staged' && d.status === 'pending';
                return (
                  <button
                    key={d.id}
                    type="button"
                    className="flat-row"
                    style={{
                      width: '100%',
                      textAlign: 'left',
                      cursor: 'pointer',
                      border: 'none',
                      borderBottom: '1px solid var(--border-subtle)',
                      background:
                        activeDiffId === d.id ? 'var(--bg-active)' : 'transparent',
                    }}
                    onClick={() => onSelectDiff(d.id)}
                  >
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 5,
                        fontSize: 11.5,
                        fontWeight: 600,
                      }}
                    >
                      <span style={{ display: 'flex', alignItems: 'center', gap: 5, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        <GitCompare size={12} style={{ color: 'var(--accent)', flexShrink: 0 }} />
                        {d.filePath}
                      </span>
                      <span
                        style={{
                          fontSize: 9.5,
                          padding: '1px 5px',
                          borderRadius: 4,
                          border: '1px solid var(--border)',
                          color: isStagedPending
                            ? 'var(--status-warning)'
                            : 'var(--status-success)',
                          flexShrink: 0,
                        }}
                      >
                        {isStagedPending ? 'Pending' : 'Committed'}
                      </span>
                    </div>
                    <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
                      {d.title}
                    </div>
                    <div style={{ fontSize: 10.5, marginTop: 3, color: 'var(--text-dim)' }}>
                      <span style={{ color: 'var(--status-success)' }}>+{d.additions}</span>{' '}
                      <span style={{ color: 'var(--status-error)' }}>-{d.deletions}</span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        )}

        {activeView === 'telemetry' && (
          <div>
            <div className="flat-row">
              <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                Total Tokens
              </div>
              <div style={{ fontSize: 16, fontWeight: 600, marginTop: 2 }}>
                {(
                  telemetry.totalPromptTokens + telemetry.totalCompletionTokens
                ).toLocaleString()}
              </div>
            </div>
            <div className="flat-row">
              <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                Model Calls
              </div>
              <div style={{ fontSize: 15, fontWeight: 600, marginTop: 2 }}>
                {telemetry.totalCalls} calls · {telemetry.avgLatencyMs}ms avg
              </div>
            </div>
          </div>
        )}

        {activeView === 'models' && (
          <div>
            {roleAssignments && Object.keys(roleAssignments).length > 0 ? (
              Object.entries(roleAssignments).map(([roleName, info]) => {
                const isCloud = info.is_cloud === 'true';
                const isUnimplemented = info.implemented === 'false';
                const isInstalled = models.some(
                  (m) => m.id === info.model && m.status !== 'idle'
                );
                const note = isCloud
                  ? '(cloud prohibited)'
                  : isUnimplemented
                    ? '(configured only)'
                    : isInstalled
                      ? ''
                      : '(missing)';
                return (
                  <div
                    key={roleName}
                    className="compact-model-row"
                    title={info.execution_mechanism ?? `${roleName}: ${info.model}`}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                      <span
                        className={`status-dot ${
                          isCloud || isUnimplemented
                            ? 'idle'
                            : isInstalled
                              ? 'standby'
                              : 'idle'
                        }`}
                      />
                      <span
                        style={{
                          fontSize: 11.5,
                          fontWeight: 500,
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {info.model}
                      </span>
                    </div>
                    <span style={{ fontSize: 10.5, color: 'var(--text-dim)', flexShrink: 0 }}>
                      {roleName} {note}
                    </span>
                  </div>
                );
              })
            ) : (
              models.map((m) => (
                <div key={m.id} className="compact-model-row">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                    <span className={`status-dot ${m.status}`} />
                    <span style={{ fontSize: 11.5, fontWeight: 500 }}>{m.name}</span>
                  </div>
                  <span style={{ fontSize: 10.5, color: 'var(--text-dim)' }}>
                    {m.role}
                  </span>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
