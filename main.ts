// Nonogram solver: exact DP line deduction, fixed-point propagation, full
// probing, depth-first search. Pure and deterministic: work is counted in
// line solves only, never in wall time; no randomness, no clock, no network.
// Reads MAKEFUN_INPUT_DIR/<id>/puzzle.txt, writes
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt for each id.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states.
const U = 0; // unknown
const B = 1; // black / filled (#)
const W = 2; // white / empty (.)

// Deterministic work budget per puzzle, counted in line solves. The two
// smaller tiers are decided by probing plus search, so they get room; the
// 60-70 tier is not decided by this search at any feasible budget (its
// lines leave almost nothing forced), so it gets a token search instead of
// eating the 60 s wall the whole set shares.
const BUDGET_SMALL = 150000;
const BUDGET_BIG = 30000;
const BIG_CELLS = 2500;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const readClue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(readClue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(readClue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function blocksOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === B) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function gridOk(p, g) {
  const { width, height } = p;
  for (let y = 0; y < height; y++) {
    if (!sameClue(blocksOf(g.subarray(y * width, (y + 1) * width)), p.rows[y])) return false;
  }
  const col = new Int8Array(height);
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) col[y] = g[y * width + x];
    if (!sameClue(blocksOf(col), p.cols[x])) return false;
  }
  return true;
}

/**
 * Exact deduction for one line: every placement of the clue's blocks that
 * fits the known cells is considered. `out` receives, per cell, the value
 * every placement agrees on (U when placements disagree). Returns false
 * when no placement fits at all.
 */
function deduceLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  // Prefix counts of white / black cells, for O(1) range queries.
  const whiteBefore = new Int32Array(L + 1);
  const blackBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    whiteBefore[i + 1] = whiteBefore[i] + (line[i] === W ? 1 : 0);
    blackBefore[i + 1] = blackBefore[i] + (line[i] === B ? 1 : 0);
  }
  const hasWhite = (a, b) => whiteBefore[b] - whiteBefore[a] > 0;
  const hasBlack = (a, b) => blackBefore[b] - blackBefore[a] > 0;

  // fwd[j][i]: blocks 0..j-1 can be placed inside [0, i).
  const fwd = [];
  for (let j = 0; j <= k; j++) fwd.push(new Uint8Array(L + 1));
  for (let i = 0; i <= L; i++) fwd[0][i] = hasBlack(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j][i - 1] === 1 && line[i - 1] !== B;
      const s = i - len;
      if (!ok && s >= 0 && !hasWhite(s, i)) {
        if (j === 1) ok = fwd[0][s] === 1;
        else ok = s >= 1 && line[s - 1] !== B && fwd[j - 1][s - 1] === 1;
      }
      fwd[j][i] = ok ? 1 : 0;
    }
  }
  if (fwd[k][L] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 can be placed inside [i, L).
  const bwd = [];
  for (let j = 0; j <= k; j++) bwd.push(new Uint8Array(L + 2));
  for (let i = 0; i <= L; i++) bwd[k][i] = hasBlack(i, L) ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== B && bwd[j][i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && !hasWhite(i, e)) {
        if (j === k - 1) ok = bwd[k][e] === 1;
        else ok = e < L && line[e] !== B && bwd[j + 1][e + 1] === 1;
      }
      bwd[j][i] = ok ? 1 : 0;
    }
  }

  // A cell may be white iff some split (j blocks before it, rest after) works.
  const mayWhite = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === B) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j][c] === 1 && bwd[j][c + 1] === 1) {
        mayWhite[c] = 1;
        break;
      }
    }
  }
  // Count, per cell, how many block placements cover it.
  const cover = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (hasWhite(s, s + len)) continue;
      const e = s + len;
      const leftOk = j === 0 ? fwd[0][s] === 1 : s >= 1 && line[s - 1] !== B && fwd[j][s - 1] === 1;
      if (!leftOk) continue;
      const rightOk = j === k - 1 ? bwd[k][e] === 1 : e < L && line[e] !== B && bwd[j + 1][e + 1] === 1;
      if (!rightOk) continue;
      cover[s]++;
      cover[e]--;
    }
  }
  let running = 0;
  for (let c = 0; c < L; c++) {
    running += cover[c];
    const mayBlack = running > 0;
    const mayW = mayWhite[c] === 1;
    if (!mayBlack && !mayW) return false;
    out[c] = mayBlack && mayW ? U : mayBlack ? B : W;
  }
  return true;
}

/**
 * Propagate line deduction to a fixed point, re-solving only dirty lines.
 * Mutates `g`. Returns { status: 'solved' | 'stuck' | 'clash' | 'over',
 * work } where work counts the line solves spent; 'over' means the budget
 * ran out (treated as stuck by the caller).
 */
function propagate(p, g, budget, dirtyR, dirtyC) {
  const { width, height } = p;
  const rowDirty = dirtyR ?? new Uint8Array(height).fill(1);
  const colDirty = dirtyC ?? new Uint8Array(width).fill(1);
  const rBuf = new Int8Array(width);
  const rOut = new Int8Array(width);
  const cBuf = new Int8Array(height);
  const cOut = new Int8Array(height);
  let work = 0;
  for (let changed = true; changed; ) {
    changed = false;
    for (let y = 0; y < height; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < width; x++) {
        rBuf[x] = g[y * width + x];
        if (rBuf[x] === U) unk++;
      }
      if (unk === 0) continue;
      if (++work > budget) return { status: 'over', work };
      if (!deduceLine(rBuf, p.rows[y], rOut)) return { status: 'clash', work };
      for (let x = 0; x < width; x++) {
        if (rOut[x] !== rBuf[x]) {
          g[y * width + x] = rOut[x];
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < width; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < height; y++) {
        cBuf[y] = g[y * width + x];
        if (cBuf[y] === U) unk++;
      }
      if (unk === 0) continue;
      if (++work > budget) return { status: 'over', work };
      if (!deduceLine(cBuf, p.cols[x], cOut)) return { status: 'clash', work };
      for (let y = 0; y < height; y++) {
        if (cOut[y] !== cBuf[y]) {
          g[y * width + x] = cOut[y];
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return { status: 'stuck', work };
  return { status: gridOk(p, g) ? 'solved' : 'clash', work };
}

/** Line deduction on a copy with one cell forced: the copy and its status. */
function trial(p, g, cell, value, budget) {
  const copy = g.slice();
  copy[cell] = value;
  const { width, height } = p;
  const dr = new Uint8Array(height);
  const dc = new Uint8Array(width);
  dr[(cell / width) | 0] = 1;
  dc[cell % width] = 1;
  const r = propagate(p, copy, budget, dr, dc);
  return { grid: copy, status: r.status, work: r.work };
}

/**
 * Full probing: propagate, then try every unknown cell both ways. A value
 * that clashes is ruled out; cells both trials agree on are fixed. Repeats
 * until a whole pass changes nothing. Mutates `g`.
 */
function probeAll(p, g, budget) {
  let work = 0;
  let r = propagate(p, g, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== U) continue;
      const a = trial(p, g, cell, B, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        g.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(p, g, cell, W, budget - work);
      work += b.work;
      if (work > budget) return { status: 'over', work };
      if (b.status === 'solved' && a.status === 'clash') {
        g.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'clash' && b.status === 'clash') return { status: 'clash', work };
      let changed = false;
      if (a.status === 'clash') {
        g.set(b.grid);
        changed = true;
      } else if (b.status === 'clash') {
        g.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) {
            g[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = propagate(p, g, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

/** First unknown cell of the row/column with the fewest unknown cells. */
function pickBranch(p, g) {
  const { width, height } = p;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < height; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < width; x++) {
      if (g[y * width + x] === U) {
        n++;
        if (first < 0) first = y * width + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  for (let x = 0; x < width; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < height; y++) {
      if (g[y * width + x] === U) {
        n++;
        if (first < 0) first = y * width + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  return best;
}

function countUnknown(g) {
  let n = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === U) n++;
  return n;
}

/**
 * Depth-first search for one solution. Settles each node with full probing,
 * branches on pickBranch, tries black first, then white. Returns the solved
 * grid, or the most-settled grid seen (for a valid-format fallback) when the
 * budget runs out.
 */
function solvePuzzle(p) {
  const total = p.width * p.height;
  const BUDGET_PER_PUZZLE = total <= BIG_CELLS ? BUDGET_SMALL : BUDGET_BIG;
  let work = 0;
  let over = false;
  let best = new Int8Array(total);
  let bestUnknown = total;
  const note = (g) => {
    const n = countUnknown(g);
    if (n < bestUnknown) {
      bestUnknown = n;
      best = g.slice();
    }
  };
  const settle = (g) => {
    const r = probeAll(p, g, BUDGET_PER_PUZZLE - work);
    work += r.work;
    if (work > BUDGET_PER_PUZZLE) over = true;
    return r.status;
  };
  const visit = (g) => {
    if (over) return null;
    const status = settle(g);
    if (over) {
      note(g);
      return null;
    }
    if (status === 'clash') return null;
    if (status === 'solved') return g;
    note(g);
    const cell = pickBranch(p, g);
    for (const v of [B, W]) {
      const next = g.slice();
      next[cell] = v;
      const found = visit(next);
      if (found) return found;
      if (over) return null;
    }
    return null;
  };
  const solved = visit(new Int8Array(total));
  return { grid: solved ?? best, solved: solved !== null, work };
}

function renderGrid(p, g) {
  const lines = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += g[y * p.width + x] === B ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(IN).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), renderGrid(puzzle, grid));
}
