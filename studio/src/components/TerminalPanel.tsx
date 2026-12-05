import { FitAddon } from '@xterm/addon-fit';
import { Terminal } from '@xterm/xterm';
import '@xterm/xterm/css/xterm.css';
import { useEffect, useRef } from 'react';
import type { ThemeMode, VirtualFile } from '../types/studio';

interface TerminalPanelProps {
  theme: ThemeMode;
  workspaceName: string;
  gitBranch: string | null;
  workspacePaths: string[];
  backendConnected: boolean;
  ollamaConnected: boolean;
  configuredModel: string;
  onReadFile: (path: string) => Promise<string | null>;
  files: Record<string, VirtualFile>;
  externalFeed: string[];
  visible: boolean;
}

export function TerminalPanel({
  theme,
  workspaceName,
  gitBranch,
  workspacePaths,
  backendConnected,
  ollamaConnected,
  configuredModel,
  onReadFile,
  files,
  externalFeed,
  visible,
}: TerminalPanelProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const termRef = useRef<Terminal | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const filesRef = useRef(files);
  const statusRef = useRef({
    workspaceName,
    gitBranch,
    workspacePaths,
    backendConnected,
    ollamaConnected,
    configuredModel,
    onReadFile,
  });
  const fedCountRef = useRef(0);

  useEffect(() => {
    filesRef.current = files;
  }, [files]);

  useEffect(() => {
    statusRef.current = {
      workspaceName,
      gitBranch,
      workspacePaths,
      backendConnected,
      ollamaConnected,
      configuredModel,
      onReadFile,
    };
  }, [
    workspaceName,
    gitBranch,
    workspacePaths,
    backendConnected,
    ollamaConnected,
    configuredModel,
    onReadFile,
  ]);

  useEffect(() => {
    if (!containerRef.current) return;

    const term = new Terminal({
      cursorBlink: true,
      fontSize: 12,
      fontFamily: "'JetBrains Mono', 'Cascadia Code', Consolas, monospace",
      convertEol: true,
      theme:
        theme === 'dark'
          ? {
              background: '#0B1218',
              foreground: '#E8F0F3',
              cursor: '#2DD4BF',
              selectionBackground: '#2DD4BF33',
              cyan: '#2DD4BF',
              green: '#34D399',
              yellow: '#FBBF24',
              red: '#F87171',
            }
          : {
              background: '#FFFFFF',
              foreground: '#0F172A',
              cursor: '#0D9488',
              selectionBackground: '#0D948833',
            },
    });

    const fitAddon = new FitAddon();
    term.loadAddon(fitAddon);
    term.open(containerRef.current);
    fitAddon.fit();

    termRef.current = term;
    fitRef.current = fitAddon;

    const getPrompt = () =>
      `\r\n\x1b[36myok-studio\x1b[0m:\x1b[90m~/${statusRef.current.workspaceName || 'workspace'}\x1b[0m$ `;

    term.writeln(
      '\x1b[36mYOK-AI 2.0 Studio — Interactive Workspace CLI View (No Shell Execution)\x1b[0m'
    );
    term.writeln(
      'Inspect authorized workspace files & backend status. Type \x1b[33mhelp\x1b[0m for commands.'
    );
    term.write(getPrompt());

    let buffer = '';

    const runCommand = async (raw: string) => {
      const cmd = raw.trim();
      const snap = statusRef.current;
      if (!cmd) {
        term.write(getPrompt());
        return;
      }

      const [bin, ...args] = cmd.split(/\s+/);
      if (bin === 'help') {
        term.writeln('Available safe Studio commands (no OS shell execution):');
        term.writeln('  help              Show this command list');
        term.writeln('  ls                List authorized workspace files');
        term.writeln('  cat <path>        Print a workspace file');
        term.writeln('  git status        Show git branch and unsaved editor tabs');
        term.writeln('  yok status        Show Studio API & Ollama status');
        term.writeln('  clear             Clear terminal buffer');
      } else if (bin === 'clear') {
        term.clear();
      } else if (bin === 'ls') {
        const allPaths = Array.from(
          new Set([
            ...snap.workspacePaths,
            ...Object.keys(filesRef.current),
          ])
        ).sort();
        if (allPaths.length === 0) {
          term.writeln('  (no indexed workspace files)');
        } else {
          allPaths.slice(0, 120).forEach((p) => term.writeln(`  ${p}`));
          if (allPaths.length > 120) {
            term.writeln(`  ... (${allPaths.length - 120} more files)`);
          }
        }
      } else if (bin === 'cat') {
        const target = args[0];
        if (!target) {
          term.writeln('\x1b[31mcat: missing file path\x1b[0m');
        } else {
          const loaded = filesRef.current[target];
          if (loaded) {
            term.writeln(loaded.content);
          } else {
            const diskText = await snap.onReadFile(target);
            if (diskText === null) {
              term.writeln(
                `\x1b[31mcat: ${target}: Cannot read file or unauthorized path\x1b[0m`
              );
            } else {
              term.writeln(diskText);
            }
          }
        }
      } else if (cmd === 'git status') {
        term.writeln(
          `On branch ${snap.gitBranch ?? '(none)'} in ${snap.workspaceName}`
        );
        const modified = Object.values(filesRef.current).filter(
          (f) => f.content !== f.savedContent
        );
        if (modified.length === 0) {
          term.writeln('No unsaved editor changes.');
        } else {
          modified.forEach((f) =>
            term.writeln(`  \x1b[33munsaved in editor: ${f.path}\x1b[0m`)
          );
        }
      } else if (cmd === 'yok status') {
        term.writeln(
          `Studio API: ${snap.backendConnected ? 'Connected' : 'Disconnected'}`
        );
        term.writeln(
          `Ollama:     ${snap.ollamaConnected ? 'Connected' : 'Unreachable'}`
        );
        term.writeln(`Model:      ${snap.configuredModel || '(none selected)'}`);
        term.writeln(`Workspace:  ${snap.workspaceName}`);
      } else {
        term.writeln(
          `\x1b[90m[studio-cli] Command "${cmd}" is not enabled (shell execution disabled in Phase 1). Try "help".\x1b[0m`
        );
      }

      term.write(getPrompt());
    };

    const disp = term.onData((data) => {
      if (data === '\r') {
        term.writeln('');
        const nextCmd = buffer;
        buffer = '';
        void runCommand(nextCmd);
      } else if (data === '\u007f') {
        if (buffer.length > 0) {
          buffer = buffer.slice(0, -1);
          term.write('\b \b');
        }
      } else if (data >= ' ') {
        buffer += data;
        term.write(data);
      }
    });

    const onResize = () => fitAddon.fit();
    window.addEventListener('resize', onResize);

    return () => {
      window.removeEventListener('resize', onResize);
      disp.dispose();
      term.dispose();
      termRef.current = null;
      fitRef.current = null;
      fedCountRef.current = 0;
    };
  }, [theme]);

  useEffect(() => {
    if (visible && fitRef.current) {
      window.setTimeout(() => fitRef.current?.fit(), 30);
    }
  }, [visible]);

  useEffect(() => {
    if (!termRef.current) return;
    while (fedCountRef.current < externalFeed.length) {
      termRef.current.write(externalFeed[fedCountRef.current]);
      fedCountRef.current += 1;
    }
  }, [externalFeed]);

  return (
    <div
      style={{
        height: '100%',
        width: '100%',
        padding: '6px 8px',
        background: theme === 'dark' ? '#0B1218' : '#FFFFFF',
      }}
    >
      <div ref={containerRef} style={{ height: '100%', width: '100%' }} />
    </div>
  );
}
