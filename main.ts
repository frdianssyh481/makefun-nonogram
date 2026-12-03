// Nonogram solver: exact line solving by dynamic programming, propagation to
// a fixed point, probing (each unknown cell tried both ways; a contradicting
// value is ruled out and cells both trials agree on are set), and depth-first
// search branching on the most constrained unknown cell. Work is budgeted in
// line solves, never by the clock, so two runs write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

function readPuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => {
    const parts = s.trim().split(' ').map(Number);
    return parts.length === 1 && parts[0] === 0 ? [] : parts;
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// Scratch buffers reused by every line solve (sized for the largest line).
let scratch = null;
function getScratch(maxL, maxK) {
  if (!scratch || scratch.maxL < maxL || scratch.maxK < maxK) {
    scratch = {
      maxL,
      maxK,
      emptyPre: new Int32Array(maxL + 1),
      filledPre: new Int32Array(maxL + 1),
      fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
      bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
      canEmpty: new Uint8Array(maxL),
      fillMark: new Int32Array(maxL + 1),
    };
  }
  return scratch;
}

// One line solved exactly: every placement of the blocks consistent with the
// known cells is weighed by forward/backward DP. Writes into out the cells
// all placements agree on; returns false when no placement fits.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const s = getScratch(L, k);
  const { emptyPre, filledPre, fwd, bwd, canEmpty, fillMark } = s;
  for (let i = 0; i < L; i++) {
    emptyPre[i + 1] = emptyPre[i] + (line[i] === EMPTY ? 1 : 0);
    filledPre[i + 1] = filledPre[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPre[b] - emptyPre[a] === 0;
  const noFilled = (a, b) => filledPre[b] - filledPre[a] === 0;
  // fwd[j][i]: blocks 0..j-1 fit in [0, i). bwd[j][i]: blocks j..k-1 fit in [i, L).
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    fwd[j * W1] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        ok = j === 1 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[(j - 1) * W1 + st - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    bwd[j * W2 + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    fillMark[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  fillMark[L] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClueOf(col), cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point, in place. budget counts line solves; when it
// runs out the status is 'stuck' with outOfWork set.
function propagate(puzzle, grid, budget, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work, outOfWork: true };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work, outOfWork: true };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

function trial(puzzle, grid, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(puzzle.height);
  const dc = new Uint8Array(puzzle.width);
  dr[(cell / puzzle.width) | 0] = 1;
  dc[cell % puzzle.width] = 1;
  const r = propagate(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work, outOfWork: r.outOfWork };
}

// Probing: try every unknown cell both ways; rule out a contradicting value
// and set the cells both trials agree on, until a full pass moves nothing.
function probe(puzzle, grid, budget) {
  let work = 0;
  let r = propagate(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || r.outOfWork) return { status: r.status, work, outOfWork: r.outOfWork };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (a.outOfWork || b.outOfWork) return { status: 'stuck', work, outOfWork: true };
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = propagate(puzzle, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck' || r.outOfWork) return { status: r.status, work, outOfWork: r.outOfWork };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// Branch on the first unknown cell of the line with the fewest unknown cells.
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search with probing at every node, within a line-solve budget.
// Returns the solved grid, or the most-propagated partial grid when the
// budget runs out (its unknown cells are answered empty).
function solve(puzzle, budget) {
  let work = 0;
  let outOfWork = false;
  let bestPartial = null;
  let bestUnknown = Infinity;
  const visit = (grid) => {
    if (outOfWork) return null;
    const r = probe(puzzle, grid, budget - work);
    work += r.work;
    if (r.outOfWork) {
      outOfWork = true;
      return null;
    }
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return grid;
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    if (unknown < bestUnknown) {
      bestUnknown = unknown;
      bestPartial = grid.slice();
    }
    const cell = branchCell(puzzle, grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const found = visit(g);
      if (found) return found;
      if (outOfWork) return null;
    }
    return null;
  };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const found = visit(grid);
  return { grid: found ?? bestPartial ?? grid, solved: found !== null, work };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// Work budget per puzzle in line solves. The tiers are sized so the whole
// set stays well inside the 60-second wall on slower hardware: measured
// locally, the six smaller practice puzzles solve in a few thousand line
// solves each and the four largest exhaust their budgets unsolved.
function budgetFor(area) {
  if (area <= 900) return 250000;
  if (area <= 2600) return 450000;
  return 120000;
}
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solve(puzzle, budgetFor(puzzle.width * puzzle.height));
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
