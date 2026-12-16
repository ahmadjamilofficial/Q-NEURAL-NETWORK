import React from 'react';
import { RelativeActionIndex, STATE_FEATURE_LABELS } from '../engine/snakeEnv';

interface NeuralVisualizerProps {
  state: Float32Array;
  qValues: [number, number, number];
  actionIdx: RelativeActionIndex;
  wasRandom: boolean;
  hiddenActivations: Float32Array[];
}

const ACTION_LABELS = ['Straight', 'Turn Right', 'Turn Left'] as const;

export const NeuralVisualizer: React.FC<NeuralVisualizerProps> = ({
  state,
  qValues,
  actionIdx,
  wasRandom,
  hiddenActivations,
}) => {
  const maxQ = Math.max(...qValues);
  const minQ = Math.min(...qValues);
  const qSpan = Math.max(0.001, maxQ - minQ);

  // Sample 12 neurons from layer 1 (128) and 8 from layer 2 (64) for clean signal inspection
  const h1 = hiddenActivations[0] ? Array.from(hiddenActivations[0].slice(0, 12)) : new Array(12).fill(0);
  const h2 = hiddenActivations[1] ? Array.from(hiddenActivations[1].slice(0, 8)) : new Array(8).fill(0);

  return (
    <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-5 space-y-5">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h3 className="text-base font-semibold text-slate-100">
            Scratch Network State &amp; Q-Values
          </h3>
          <p className="text-xs text-slate-400">
            11 Inputs → 128 ReLU → 64 ReLU → 3 Linear Q-Outputs
          </p>
        </div>
        <span className="text-xs font-mono text-slate-400 whitespace-nowrap">
          Policy: {wasRandom ? 'Exploration (Random)' : 'Greedy (Argmax Q)'}
        </span>
      </div>

      {/* 11-Feature Input Vector */}
      <div>
        <div className="text-xs font-medium text-slate-400 mb-2">
          11-Feature State Vector
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
          {STATE_FEATURE_LABELS.map((label, idx) => {
            const active = state[idx] === 1;
            const isDanger = idx < 3;
            return (
              <div
                key={label}
                className={`flex items-center justify-between px-2.5 py-1.5 rounded-md border text-xs transition-colors ${
                  active
                    ? isDanger
                      ? 'border-rose-500/50 bg-rose-500/10 text-rose-200'
                      : 'border-sky-500/40 bg-sky-500/10 text-sky-200'
                    : 'border-slate-800 bg-slate-900/60 text-slate-500'
                }`}
              >
                <span className="truncate pr-2">{label}</span>
                <span className="font-mono font-semibold">{active ? '1' : '0'}</span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Sampled Hidden Activations */}
      <div className="grid grid-cols-2 gap-4 pt-1 border-t border-slate-800/80">
        <div>
          <div className="text-xs text-slate-400 mb-2">Hidden Layer 1 (128 ReLU sample)</div>
          <div className="grid grid-cols-6 gap-1.5">
            {h1.map((val, idx) => {
              const intensity = Math.min(1, val / 2.5);
              return (
                <div
                  key={idx}
                  title={`H1[${idx}] = ${val.toFixed(3)}`}
                  className="h-5 rounded border border-slate-800 flex items-center justify-center font-mono text-[10px] text-slate-200"
                  style={{
                    backgroundColor: `rgba(56, 189, 248, ${0.06 + intensity * 0.65})`,
                  }}
                >
                  {val.toFixed(1)}
                </div>
              );
            })}
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-400 mb-2">Hidden Layer 2 (64 ReLU sample)</div>
          <div className="grid grid-cols-4 gap-1.5">
            {h2.map((val, idx) => {
              const intensity = Math.min(1, val / 2.5);
              return (
                <div
                  key={idx}
                  title={`H2[${idx}] = ${val.toFixed(3)}`}
                  className="h-5 rounded border border-slate-800 flex items-center justify-center font-mono text-[10px] text-slate-200"
                  style={{
                    backgroundColor: `rgba(16, 185, 129, ${0.06 + intensity * 0.65})`,
                  }}
                >
                  {val.toFixed(1)}
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* 3 Output Q-Values */}
      <div className="pt-1 border-t border-slate-800/80">
        <div className="text-xs font-medium text-slate-400 mb-2">
          Predicted Action Q-Values
        </div>
        <div className="grid grid-cols-3 gap-2.5">
          {ACTION_LABELS.map((label, idx) => {
            const isSelected = idx === actionIdx;
            const q = qValues[idx];
            const barPct = Math.max(8, Math.round(((q - minQ) / qSpan) * 100));
            return (
              <div
                key={label}
                className={`p-3 rounded-lg border transition-colors ${
                  isSelected
                    ? 'border-sky-400/70 bg-sky-500/10'
                    : 'border-slate-800 bg-slate-900/50'
                }`}
              >
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className={isSelected ? 'font-semibold text-sky-200' : 'text-slate-400'}>
                    {label}
                  </span>
                  <span className="font-mono text-slate-200">{q.toFixed(2)}</span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${isSelected ? 'bg-sky-400' : 'bg-slate-600'}`}
                    style={{ width: `${barPct}%` }}
                  />
                </div>
                <div className="mt-1.5 text-[11px] font-mono text-slate-400">
                  {isSelected ? 'Selected' : 'Standby'}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
