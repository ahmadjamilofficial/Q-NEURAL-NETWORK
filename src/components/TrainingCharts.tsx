import React, { useEffect, useRef } from 'react';
import { Download } from 'lucide-react';
import { EpisodeMetric } from '../engine/dqnAgent';

interface TrainingChartsProps {
  metrics: EpisodeMetric[];
  totalEpisodes: number;
}

const LOGICAL_W = 1140;
const LOGICAL_H = 320;

export const TrainingCharts: React.FC<TrainingChartsProps> = ({ metrics, totalEpisodes }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== LOGICAL_W * dpr || canvas.height !== LOGICAL_H * dpr) {
      canvas.width = LOGICAL_W * dpr;
      canvas.height = LOGICAL_H * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    // Canvas backdrop
    ctx.fillStyle = '#0F172A';
    ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);

    const panelGap = 24;
    const padOuter = 16;
    const panelW = (LOGICAL_W - padOuter * 2 - panelGap * 2) / 3;
    const panelTop = 44;
    const panelH = LOGICAL_H - panelTop - 36;

    const drawGrid = (x: number, y: number, w: number, h: number, yTicks: string[], title: string, legend: { label: string; color: string; dashed?: boolean }[]) => {
      // Plot area background
      ctx.fillStyle = '#111827';
      ctx.strokeStyle = '#1E293B';
      ctx.lineWidth = 1;
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);

      // Title
      ctx.fillStyle = '#F1F5F9';
      ctx.font = '600 13px "Outfit", sans-serif';
      ctx.fillText(title, x, y - 14);

      // Horizontal grid lines + labels
      ctx.font = '11px "JetBrains Mono", monospace';
      const steps = yTicks.length - 1;
      for (let i = 0; i <= steps; i++) {
        const py = y + (h * i) / steps;
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
        ctx.beginPath();
        ctx.moveTo(x, py);
        ctx.lineTo(x + w, py);
        ctx.stroke();

        ctx.fillStyle = '#94A3B8';
        ctx.textAlign = 'right';
        ctx.fillText(yTicks[i], x - 6, py + 4);
      }

      // Legend in top-right of panel header
      ctx.textAlign = 'left';
      let lx = x + w;
      for (let i = legend.length - 1; i >= 0; i--) {
        const item = legend[i];
        const textW = ctx.measureText(item.label).width;
        lx -= textW + 18;
        ctx.strokeStyle = item.color;
        ctx.lineWidth = 2;
        if (item.dashed) ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(lx, y - 18);
        ctx.lineTo(lx + 12, y - 18);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#CBD5E1';
        ctx.fillText(item.label, lx + 15, y - 14);
        lx -= 10;
      }

      // X-axis endpoints
      const maxX = Math.max(10, metrics.length);
      ctx.fillStyle = '#64748B';
      ctx.textAlign = 'left';
      ctx.fillText('Run 1', x, y + h + 18);
      ctx.textAlign = 'center';
      ctx.fillText(`Run ${Math.floor(maxX / 2)}`, x + w / 2, y + h + 18);
      ctx.textAlign = 'right';
      ctx.fillText(`Run ${maxX}`, x + w, y + h + 18);
    };

    const plotSeries = (
      x: number,
      y: number,
      w: number,
      h: number,
      values: number[],
      maxVal: number,
      color: string,
      lineWidth: number,
      alpha = 1,
      dashed = false
    ) => {
      if (values.length === 0) return;
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();

      const count = values.length;
      for (let i = 0; i < count; i++) {
        const px = count === 1 ? x : x + (i / (count - 1)) * w;
        const clamped = Math.max(0, Math.min(maxVal, values[i]));
        const py = y + h - (clamped / maxVal) * h;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    };

    const leftPad = 36;
    const p1X = padOuter + leftPad;
    const p2X = padOuter + panelW + panelGap + leftPad;
    const p3X = padOuter + (panelW + panelGap) * 2 + leftPad;
    const plotW = panelW - leftPad - 8;

    // 1. Score Progress
    const maxScore = Math.max(10, ...metrics.map((m) => m.score)) + 2;
    const scoreTicks = [
      `${Math.round(maxScore)}`,
      `${Math.round(maxScore * 0.75)}`,
      `${Math.round(maxScore * 0.5)}`,
      `${Math.round(maxScore * 0.25)}`,
      '0',
    ];
    drawGrid(p1X, panelTop, plotW, panelH, scoreTicks, 'Game Score Progress', [
      { label: 'Score', color: '#38BDF8' },
      { label: 'Mean 50', color: '#FACC15' },
    ]);
    plotSeries(p1X, panelTop, plotW, panelH, metrics.map((m) => m.score), maxScore, '#38BDF8', 1.2, 0.45);
    plotSeries(p1X, panelTop, plotW, panelH, metrics.map((m) => m.meanScore50), maxScore, '#FACC15', 2.4, 1);

    // 2. Accuracy Index
    drawGrid(
      p2X,
      panelTop,
      plotW,
      panelH,
      ['100%', '75%', '50%', '25%', '0%'],
      'AI Accuracy Index (%)',
      [
        { label: 'Run', color: '#10B981' },
        { label: 'Mean 50', color: '#22D3EE' },
      ]
    );
    plotSeries(p2X, panelTop, plotW, panelH, metrics.map((m) => m.accuracy), 100, '#10B981', 1.2, 0.35);
    plotSeries(p2X, panelTop, plotW, panelH, metrics.map((m) => m.meanAccuracy50), 100, '#22D3EE', 2.4, 1);

    // 3. TD Loss & Epsilon
    const maxLoss = Math.max(1.0, ...metrics.map((m) => m.loss)) * 1.1;
    const lossTicks = [
      maxLoss.toFixed(1),
      (maxLoss * 0.75).toFixed(1),
      (maxLoss * 0.5).toFixed(1),
      (maxLoss * 0.25).toFixed(1),
      '0.0',
    ];
    drawGrid(p3X, panelTop, plotW, panelH, lossTicks, 'TD Loss & Epsilon Decay', [
      { label: 'MSE Loss', color: '#F43F5E' },
      { label: 'Epsilon', color: '#A78BFA', dashed: true },
    ]);
    plotSeries(p3X, panelTop, plotW, panelH, metrics.map((m) => m.loss), maxLoss, '#F43F5E', 1.5, 0.9);
    plotSeries(p3X, panelTop, plotW, panelH, metrics.map((m) => m.epsilon), 1.0, '#A78BFA', 2.0, 0.95, true);

    if (metrics.length === 0) {
      ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
      ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);
      ctx.fillStyle = '#CBD5E1';
      ctx.font = '500 14px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(
        `Start training to stream live Score, Accuracy Index, and TD Loss curves across ${totalEpisodes.toLocaleString()} runs.`,
        LOGICAL_W / 2,
        LOGICAL_H / 2
      );
    }

    ctx.restore();
  }, [metrics, totalEpisodes]);

  const handleExportGraph = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const url = canvas.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = 'training_graph.png';
    a.click();
  };

  return (
    <section className="rounded-xl border border-slate-800 bg-[#0F172A] p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-100">
            Live Training Telemetry Dashboard
          </h2>
          <p className="text-xs text-slate-400">
            Real-time episode history across {metrics.length.toLocaleString()} / {totalEpisodes.toLocaleString()} runs
          </p>
        </div>
        <button
          onClick={handleExportGraph}
          disabled={metrics.length === 0}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-lg border border-slate-700 bg-slate-800/80 text-slate-200 hover:bg-slate-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-3.5 h-3.5" />
          Export training_graph.png
        </button>
      </div>

      <canvas
        ref={canvasRef}
        className="w-full h-auto rounded-lg border border-slate-800/80 block"
        aria-label="Live training score, accuracy index, and loss graphs"
      />
    </section>
  );
};
