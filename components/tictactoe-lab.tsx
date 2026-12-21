"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";

/**
 * Play the trained tic-tac-toe agents. Weights come from
 * scripts/tictactoe/train.py (public/tictactoe/models.json); the forward
 * pass of the 9 -> 32 -> 32 -> 9 network runs here in the browser.
 */

type Method = "reinforce" | "a2c" | "ppo" | "grpo";
type Layer = { W: Float32Array; b: Float32Array; rows: number; cols: number };
type Model = Layer[];
type Data = {
  hidden: number;
  checkpoints: number[];
  methods: Record<Method, { curve: [number, number][]; weights: Record<string, Record<string, string>>; losing: Record<string, number> }>;
};

const METHODS: { key: Method; label: string }[] = [
  { key: "reinforce", label: "REINFORCE" },
  { key: "a2c", label: "A2C" },
  { key: "ppo", label: "PPO" },
  { key: "grpo", label: "GRPO" },
];

const LINES = [
  [0, 1, 2], [3, 4, 5], [6, 7, 8],
  [0, 3, 6], [1, 4, 7], [2, 5, 8],
  [0, 4, 8], [2, 4, 6],
];

function winner(b: number[]): number | null {
  for (const [x, y, z] of LINES) if (b[x] !== 0 && b[x] === b[y] && b[y] === b[z]) return b[x];
  return b.includes(0) ? null : 0;
}

function decode(s: string) {
  const bin = atob(s);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

/** PyTorch state_dict tensors: each Linear weight is stored as (out, in). */
function toModel(w: Record<string, string>, hidden: number): Model {
  const layers: [string, number, number][] = [
    ["body.0", 9, hidden],
    ["body.2", hidden, hidden],
    ["policy_head", hidden, 9],
  ];
  return layers.map(([name, rows, cols]) => ({ W: decode(w[`${name}.weight`]), b: decode(w[`${name}.bias`]), rows, cols }));
}

/** Move probabilities for X on this board. Taken squares get 0. */
function policy(model: Model, board: number[]): number[] {
  let x: number[] = board;
  model.forEach((layer, i) => {
    const out = new Array(layer.cols).fill(0);
    for (let c = 0; c < layer.cols; c++) {
      let s = layer.b[c];
      for (let r = 0; r < layer.rows; r++) s += x[r] * layer.W[c * layer.rows + r];
      out[c] = i < model.length - 1 ? Math.max(s, 0) : s;
    }
    x = out;
  });
  const masked = x.map((v, i) => (board[i] === 0 ? v : -Infinity));
  const max = Math.max(...masked);
  const e = masked.map((v) => (v === -Infinity ? 0 : Math.exp(v - max)));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

const fmtGames = (g: number) => (g === 0 ? "0" : `${Math.round(g / 1024)}k`);

export function TicTacToeLab() {
  const [data, setData] = useState<Data | null>(null);
  const [failed, setFailed] = useState(false);
  const [method, setMethod] = useState<Method>("reinforce");
  const [stage, setStage] = useState(0);
  const [board, setBoard] = useState<number[]>(Array(9).fill(0));
  const [tally, setTally] = useState({ model: 0, you: 0, draw: 0 });
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    fetch("/tictactoe/models.json")
      .then((r) => r.json())
      .then(setData)
      .catch(() => setFailed(true));
  }, []);

  const checkpoints = data?.checkpoints ?? [0];
  const games = checkpoints[stage];

  const model = useMemo(
    () => (data ? toModel(data.methods[method].weights[String(games)], data.hidden) : null),
    [data, method, games],
  );

  const result = winner(board);
  const xs = board.filter((v) => v === 1).length;
  const os = board.filter((v) => v === -1).length;
  const modelTurn = result === null && xs === os;
  const probs = model && result === null ? policy(model, board) : null;

  const newGame = useCallback(() => {
    if (timer.current) clearTimeout(timer.current);
    setBoard(Array(9).fill(0));
  }, []);

  // Add a finished game to the score.
  const record = useCallback((b: number[]) => {
    const r = winner(b);
    if (r === null) return;
    setTally((t) =>
      r === 1 ? { ...t, model: t.model + 1 } : r === -1 ? { ...t, you: t.you + 1 } : { ...t, draw: t.draw + 1 },
    );
  }, []);

  // The model plays X: after a short pause so you can see its probabilities.
  useEffect(() => {
    if (!model || !modelTurn) return;
    timer.current = setTimeout(() => {
      const next = [...board];
      const p = policy(model, board);
      next[p.indexOf(Math.max(...p))] = 1; // always its top move
      setBoard(next);
      record(next);
    }, 700);
    return () => {
      if (timer.current) clearTimeout(timer.current);
    };
  }, [model, modelTurn, board, record]);

  // Switching model or stage starts a fresh game and score.
  function choose(next: { method?: Method; stage?: number }) {
    if (next.method) setMethod(next.method);
    if (next.stage !== undefined) setStage(next.stage);
    newGame();
    setTally({ model: 0, you: 0, draw: 0 });
  }

  function play(i: number) {
    if (modelTurn || result !== null || board[i] !== 0) return;
    const next = [...board];
    next[i] = -1;
    setBoard(next);
    record(next);
  }

  if (failed) return <p className="text-muted">Couldn’t load the models. Try reloading the page.</p>;

  const curve = data?.methods[method].curve ?? [];
  const winRate = curve.find(([g]) => g === games)?.[1];
  const losing = data?.methods[method].losing[String(games)];

  const status =
    result === 1 ? "The model wins." : result === -1 ? "You win." : result === 0 ? "Draw." : modelTurn ? "Model to move." : "Your move. You are O.";

  return (
    <div className="grid gap-8 sm:grid-cols-[18rem_minmax(0,1fr)] sm:gap-10">
      {/* Board */}
      <div className="flex flex-col gap-3">
        <div className="grid w-full max-w-[18rem] grid-cols-3 border-l border-t border-fg" role="grid" aria-label="Tic-tac-toe board">
          {board.map((v, i) => {
            const p = probs?.[i] ?? 0;
            return (
              <button
                key={i}
                type="button"
                onClick={() => play(i)}
                disabled={v !== 0 || modelTurn || result !== null}
                aria-label={v === 1 ? "X" : v === -1 ? "O" : `Empty square ${i + 1}, model ${Math.round(p * 100)}%`}
                className="relative flex aspect-square items-center justify-center border-r border-b border-fg text-4xl font-medium focus-visible:outline-2 focus-visible:-outline-offset-4 focus-visible:outline-fg enabled:hover:bg-line/60"
                style={v === 0 && probs ? { backgroundColor: `rgba(10,10,10,${(p * 0.55).toFixed(3)})` } : undefined}
              >
                {v === 1 ? "X" : v === -1 ? "O" : null}
                {v === 0 && probs && (
                  <span className={`absolute bottom-1 right-1.5 font-mono text-[11px] tabular-nums ${p > 0.6 ? "text-paper" : "text-muted"}`}>
                    {Math.round(p * 100)}%
                  </span>
                )}
              </button>
            );
          })}
        </div>
        <p className="text-[13px] text-faint">Shading is the model&apos;s probability for each square.</p>
        <p className="mt-1 text-[15px]" aria-live="polite">{status}</p>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <button
            type="button"
            onClick={newGame}
            className="whitespace-nowrap border border-fg px-3 py-1.5 font-mono text-[13px] tracking-wider uppercase transition-colors hover:bg-fg hover:text-paper"
          >
            New game
          </button>
          <span className="whitespace-nowrap font-mono text-[13px] tabular-nums text-muted">
            Model {tally.model} · You {tally.you} · Draw {tally.draw}
          </span>
        </div>
      </div>

      {/* Controls and results */}
      <div className="flex min-w-0 flex-col gap-5">
        <div className="flex flex-col gap-4 font-mono text-[13px] tracking-wider uppercase">
          <Segmented
            label="Method"
            options={METHODS.map((m) => ({ key: m.key, label: m.label }))}
            value={method}
            onChange={(k) => choose({ method: k as Method })}
          />
          <Segmented
            label="Games trained"
            options={checkpoints.map((g, i) => ({ key: String(i), label: fmtGames(g) }))}
            value={String(stage)}
            onChange={(k) => choose({ stage: Number(k) })}
          />
        </div>

        <div className="flex flex-col gap-0.5 border-t border-line pt-4">
          <span className="text-3xl font-medium tracking-tight tabular-nums">
            {winRate !== undefined ? `${Math.round(winRate * 100)}%` : "…"}
          </span>
          <span className="text-[13px] text-muted">of games won against a random player</span>
          {losing !== undefined && (
            <span className="mt-2 text-[13px] text-fg">
              {losing === 0 ? "Never loses, checked against every possible game" : `Can be beaten ${losing} ways`}
            </span>
          )}
        </div>

        {data && <Curves data={data} method={method} games={games} />}

        <Link
          href={`/projects/tictactoe/${method}`}
          className="self-start font-mono text-[13px] tracking-wider uppercase underline decoration-faint/50 underline-offset-[6px] transition-colors hover:decoration-fg"
        >
          How {METHODS.find((m) => m.key === method)?.label} works →
        </Link>
      </div>
    </div>
  );
}

function Segmented({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: { key: string; label: string }[];
  value: string;
  onChange: (key: string) => void;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-[11px] text-faint">{label}</span>
      <div className="flex flex-wrap gap-x-5 gap-y-1" role="radiogroup" aria-label={label}>
        {options.map((o) => {
          const on = o.key === value;
          return (
            <button
              key={o.key}
              type="button"
              role="radio"
              aria-checked={on}
              onClick={() => onChange(o.key)}
              className={`underline-offset-[6px] ${on ? "text-fg underline decoration-fg decoration-1" : "text-faint transition-colors hover:text-fg"}`}
            >
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

/** Win rate against a random player over training, one line per method. */
function Curves({ data, method, games }: { data: Data; method: Method; games: number }) {
  const W = 320, H = 180, L = 34, R = 8, T = 8, B = 26;
  const maxG = data.checkpoints[data.checkpoints.length - 1];
  const lo = 0.5;
  const x = (g: number) => L + (g / maxG) * (W - L - R);
  const y = (w: number) => T + (1 - (w - lo) / (1 - lo)) * (H - T - B);
  const path = (m: Method) =>
    data.methods[m].curve.map(([g, w], i) => `${i ? "L" : "M"}${x(g).toFixed(1)},${y(w).toFixed(1)}`).join("");
  const point = data.methods[method].curve.find(([g]) => g === games);
  const order = METHODS.map((m) => m.key).filter((m) => m !== method).concat(method);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-[22rem]" role="img" aria-label="Win rate against a random player during training">
      {[0.5, 0.75, 1].map((w) => (
        <g key={w}>
          <line x1={L} x2={W - R} y1={y(w)} y2={y(w)} className="stroke-line" />
          <text x={L - 6} y={y(w) + 4} textAnchor="end" className="fill-faint font-mono text-[10px]">
            {Math.round(w * 100)}%
          </text>
        </g>
      ))}
      {[0, maxG / 2, maxG].map((g) => (
        <text key={g} x={x(g)} y={H - 8} textAnchor={g === 0 ? "start" : g === maxG ? "end" : "middle"} className="fill-faint font-mono text-[10px]">
          {fmtGames(g)} games
        </text>
      ))}
      {order.map((m) => (
        <path key={m} d={path(m)} fill="none" strokeWidth={m === method ? 1.75 : 1} className={m === method ? "stroke-fg" : "stroke-[#d4d4d4]"} />
      ))}
      {point && <circle cx={x(point[0])} cy={y(point[1])} r={3.5} className="fill-fg" />}
      <text x={W - R} y={T + 10} textAnchor="end" className="fill-fg font-mono text-[10px] uppercase">
        {METHODS.find((m) => m.key === method)?.label}
      </text>
    </svg>
  );
}
