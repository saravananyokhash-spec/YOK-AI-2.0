import { Check, Copy } from 'lucide-react';
import { Fragment, useState, type ReactNode } from 'react';

interface MarkdownRendererProps {
  content: string;
}

function renderInline(text: string): ReactNode[] {
  const tokens = text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g);
  return tokens.map((tok, i) => {
    if (!tok) return null;
    if (tok.startsWith('`') && tok.endsWith('`') && tok.length >= 2) {
      return <code key={i}>{tok.slice(1, -1)}</code>;
    }
    if (tok.startsWith('**') && tok.endsWith('**') && tok.length >= 4) {
      return <strong key={i}>{tok.slice(2, -2)}</strong>;
    }
    if (tok.startsWith('*') && tok.endsWith('*') && tok.length >= 2) {
      return <em key={i}>{tok.slice(1, -1)}</em>;
    }
    return <Fragment key={i}>{tok}</Fragment>;
  });
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard?.writeText(code).catch(() => {});
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1400);
  };

  return (
    <div className="md-code-block">
      <div className="md-code-header">
        <span className="mono">{lang || 'text'}</span>
        <button
          type="button"
          className="icon-btn"
          style={{ width: 'auto', padding: '0 6px', height: 20, fontSize: 10.5, gap: 4 }}
          onClick={handleCopy}
          title="Copy code"
        >
          {copied ? <Check size={11} /> : <Copy size={11} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="mono">{code}</pre>
    </div>
  );
}

export function MarkdownRenderer({ content }: MarkdownRendererProps) {
  const segments = content.split(/(```[\s\S]*?```)/g);

  const renderTextBlock = (block: string, blockKey: number) => {
    const lines = block.split('\n');
    const elements: ReactNode[] = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      if (!trimmed) {
        i++;
        continue;
      }

      // Headings
      const headingMatch = /^(#{1,4})\s+(.*)$/.exec(trimmed);
      if (headingMatch) {
        const level = headingMatch[1].length;
        const text = renderInline(headingMatch[2]);
        if (level === 1) elements.push(<h1 key={`${blockKey}-${i}`}>{text}</h1>);
        else if (level === 2) elements.push(<h2 key={`${blockKey}-${i}`}>{text}</h2>);
        else if (level === 3) elements.push(<h3 key={`${blockKey}-${i}`}>{text}</h3>);
        else elements.push(<h4 key={`${blockKey}-${i}`}>{text}</h4>);
        i++;
        continue;
      }

      // Blockquote
      if (trimmed.startsWith('>')) {
        const quoteLines: string[] = [];
        while (i < lines.length && lines[i].trim().startsWith('>')) {
          quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
          i++;
        }
        elements.push(
          <blockquote key={`${blockKey}-q-${i}`}>
            {renderInline(quoteLines.join(' '))}
          </blockquote>
        );
        continue;
      }

      // Markdown Table
      if (
        trimmed.startsWith('|') &&
        i + 1 < lines.length &&
        /^\|[\s:|-]+\|?$/.test(lines[i + 1].trim())
      ) {
        const parseRow = (r: string) =>
          r
            .trim()
            .replace(/^\|/, '')
            .replace(/\|$/, '')
            .split('|')
            .map((c) => c.trim());
        const headers = parseRow(lines[i]);
        i += 2;
        const rows: string[][] = [];
        while (i < lines.length && lines[i].trim().startsWith('|')) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        elements.push(
          <table className="md-table" key={`${blockKey}-t-${i}`}>
            <thead>
              <tr>
                {headers.map((h, hi) => (
                  <th key={hi}>{renderInline(h)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, ri) => (
                <tr key={ri}>
                  {row.map((cell, ci) => (
                    <td key={ci}>{renderInline(cell)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        );
        continue;
      }

      // Unordered list
      if (/^[-*]\s+/.test(trimmed)) {
        const items: string[] = [];
        while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
          items.push(lines[i].trim().replace(/^[-*]\s+/, ''));
          i++;
        }
        elements.push(
          <ul key={`${blockKey}-ul-${i}`}>
            {items.map((item, idx) => (
              <li key={idx}>{renderInline(item)}</li>
            ))}
          </ul>
        );
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(trimmed)) {
        const items: string[] = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
          i++;
        }
        elements.push(
          <ol key={`${blockKey}-ol-${i}`}>
            {items.map((item, idx) => (
              <li key={idx}>{renderInline(item)}</li>
            ))}
          </ol>
        );
        continue;
      }

      // Paragraph
      const paraLines: string[] = [trimmed];
      i++;
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{1,4}\s|>|[-*]\s|\d+\.\s|\|)/.test(lines[i].trim())
      ) {
        paraLines.push(lines[i].trim());
        i++;
      }
      elements.push(
        <p key={`${blockKey}-p-${i}`}>{renderInline(paraLines.join(' '))}</p>
      );
    }

    return elements;
  };

  return (
    <div className="md-body">
      {segments.map((seg, idx) => {
        if (seg.startsWith('```') && seg.endsWith('```')) {
          const inner = seg.slice(3, -3);
          const nlIdx = inner.indexOf('\n');
          const lang = nlIdx === -1 ? '' : inner.slice(0, nlIdx).trim();
          const code = nlIdx === -1 ? inner : inner.slice(nlIdx + 1).replace(/\n$/, '');
          return <CodeBlock key={idx} lang={lang} code={code} />;
        }
        return <Fragment key={idx}>{renderTextBlock(seg, idx)}</Fragment>;
      })}
    </div>
  );
}
