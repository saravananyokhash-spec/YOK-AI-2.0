export interface DiffLine {
  type: 'context' | 'add' | 'remove';
  oldLineNumber: number | null;
  newLineNumber: number | null;
  text: string;
}

/**
 * Simple LCS-based line diff for clean inline/split review of mock patches.
 */
export function computeLineDiff(
  originalText: string,
  proposedText: string
): { lines: DiffLine[]; additions: number; deletions: number } {
  const a = originalText.split('\n');
  const b = proposedText.split('\n');
  const m = a.length;
  const n = b.length;

  const dp: number[][] = Array.from({ length: m + 1 }, () =>
    new Array<number>(n + 1).fill(0)
  );

  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const lines: DiffLine[] = [];
  let i = 0;
  let j = 0;
  let oldLn = 1;
  let newLn = 1;
  let additions = 0;
  let deletions = 0;

  while (i < m && j < n) {
    if (a[i] === b[j]) {
      lines.push({
        type: 'context',
        oldLineNumber: oldLn++,
        newLineNumber: newLn++,
        text: a[i],
      });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      lines.push({
        type: 'remove',
        oldLineNumber: oldLn++,
        newLineNumber: null,
        text: a[i],
      });
      deletions++;
      i++;
    } else {
      lines.push({
        type: 'add',
        oldLineNumber: null,
        newLineNumber: newLn++,
        text: b[j],
      });
      additions++;
      j++;
    }
  }

  while (i < m) {
    lines.push({
      type: 'remove',
      oldLineNumber: oldLn++,
      newLineNumber: null,
      text: a[i++],
    });
    deletions++;
  }

  while (j < n) {
    lines.push({
      type: 'add',
      oldLineNumber: null,
      newLineNumber: newLn++,
      text: b[j++],
    });
    additions++;
  }

  return { lines, additions, deletions };
}
