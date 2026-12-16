import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Eye,
  FastForward,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Trophy,
  Zap,
} from 'lucide-react';
import { DQNAgent, EpisodeMetric } from './engine/dqnAgent';
import { Direction, Point, RelativeActionIndex, SnakeEnvironment } from './engine/snakeEnv';
import { SnakeCanvas } from './components/SnakeCanvas';
import { TrainingCharts } from './components/TrainingCharts';
import { NeuralVisualizer } from './components/NeuralVisualizer';
import { ConceptGuide } from './components/ConceptGuide';
import { CodebaseExporter } from './components/CodebaseExporter';

type ActiveTab = 'lab' | 'concepts' | 'codebase';
type SpeedMode = 'watch' | 'fast' | 'turbo' | 'hyper';

const TOTAL_EPISODES = 1000;
const ACTION_LABELS = ['Straight', 'Right', 'Left'] as const;

interface LiveSnapshot {
  snake: Point[];
  food: Point;
  direction: Direction;
  score: number;
  state: Float32Array;
  qValues: [number, number, number];
  actionIdx: RelativeActionIndex;
  wasRandom: boolean;
  hiddenActivations: Float32Array[];
  lastReward: number;
  episode: number;
  record: number;
  epsilon: number;
  currentStepLoss: number;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('lab');
  const [isRunning, setIsRunning] = useState(false);
  const [showcaseMode, setShowcaseMode] = useState(false);
  const [speedMode, setSpeedMode] = useState<SpeedMode>('turbo');
  const [showSensors, setShowSensors] = useState(true);
  const [metrics, setMetrics] = useState<EpisodeMetric[]>([]);

  const envRef = useRef<SnakeEnvironment>(new SnakeEnvironment());
  const agentRef = useRef<DQNAgent>(new DQNAgent(TOTAL_EPISODES, 0.001));
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Episode accumulator refs
  const stepLossesRef = useRef<number[]>([]);
  const safeStepsRef = useRef<number>(0);
  const totalStepsRef = useRef<number>(0);
  const recordRef = useRef<number>(0);
  const metricsRef = useRef<EpisodeMetric[]>([]);

  const [snapshot, setSnapshot] = useState<LiveSnapshot>(() => {
    const env = envRef.current;
    const agent = agentRef.current;
    const state = env.getState();
    const pred = agent.selectAction(state, true);
    return {
      snake: [...env.snake],
      food: { ...env.food },
      direction: env.direction,
      score: env.score,
      state,
      qValues: pred.qValues,
      actionIdx: pred.actionIdx,
      wasRandom: false,
      hiddenActivations: pred.hiddenActivations,
      lastReward: 0,
      episode: 1,
      record: 0,
      epsilon: agent.epsilon,
      currentStepLoss: 0,
    };
  });

  const advanceSingleStep = useCallback((isShowcase: boolean): { episodeEnded: boolean } => {
    const env = envRef.current;
    const agent = agentRef.current;

    if (env.frameIteration === 0 && !isShowcase) {
      agent.updateEpsilon();
    }

    const stateOld = env.getState();
    const { actionIdx, qValues, hiddenActivations, wasRandom } = agent.selectAction(
      stateOld,
      isShowcase
    );

    const result = env.step(actionIdx);
    const stateNew = env.getState();

    let stepLoss = 0;
    if (!isShowcase) {
      stepLoss = agent.trainShortMemory(stateOld, actionIdx, result.reward, stateNew, result.done);
      agent.remember(stateOld, actionIdx, result.reward, stateNew, result.done);
      stepLossesRef.current.push(stepLoss);
      totalStepsRef.current += 1;
      if (result.movedCloserSafely) {
        safeStepsRef.current += 1;
      }
    }

    let episodeEnded = false;

    if (result.done) {
      episodeEnded = true;
      if (!isShowcase) {
        agent.nGames += 1;
        const replayLoss = agent.trainLongMemory();
        const meanStepLoss =
          stepLossesRef.current.length > 0
            ? stepLossesRef.current.reduce((a, b) => a + b, 0) / stepLossesRef.current.length
            : 0;
        const avgLoss = meanStepLoss * 0.5 + replayLoss * 0.5;

        if (result.score > recordRef.current) {
          recordRef.current = result.score;
          agent.saveBestSnapshot();
        }

        const accuracy = DQNAgent.computeAccuracyIndex(
          avgLoss,
          safeStepsRef.current,
          totalStepsRef.current
        );

        const prevScores = metricsRef.current.slice(-49).map((m) => m.score);
        prevScores.push(result.score);
        const meanScore50 = prevScores.reduce((a, b) => a + b, 0) / prevScores.length;

        const prevAccs = metricsRef.current.slice(-49).map((m) => m.accuracy);
        prevAccs.push(accuracy);
        const meanAccuracy50 = prevAccs.reduce((a, b) => a + b, 0) / prevAccs.length;

        const entry: EpisodeMetric = {
          episode: agent.nGames,
          score: result.score,
          meanScore50,
          accuracy,
          meanAccuracy50,
          loss: avgLoss,
          epsilon: agent.epsilon,
          steps: totalStepsRef.current,
          deathReason: result.deathReason,
        };

        metricsRef.current = [...metricsRef.current, entry];
        stepLossesRef.current = [];
        safeStepsRef.current = 0;
        totalStepsRef.current = 0;

        if (agent.nGames >= TOTAL_EPISODES) {
          agent.loadBestSnapshot();
          setShowcaseMode(true);
          setSpeedMode('watch');
        }
      }
      env.reset();
    }

    setSnapshot({
      snake: [...env.snake],
      food: { ...env.food },
      direction: env.direction,
      score: env.score,
      state: stateNew,
      qValues,
      actionIdx,
      wasRandom,
      hiddenActivations,
      lastReward: result.reward,
      episode: isShowcase ? agent.nGames : Math.min(TOTAL_EPISODES, agent.nGames + 1),
      record: recordRef.current,
      epsilon: isShowcase ? 0 : agent.epsilon,
      currentStepLoss: stepLoss,
    });

    return { episodeEnded };
  }, []);

  // Main animation loop driven by speedMode & running state
  useEffect(() => {
    if (!isRunning) return;

    let rafId = 0;
    let lastTick = performance.now();

    const loop = (now: number) => {
      const mode = showcaseMode ? 'watch' : speedMode;

      if (mode === 'watch') {
        if (now - lastTick >= 65) {
          lastTick = now;
          const { episodeEnded } = advanceSingleStep(showcaseMode);
          if (episodeEnded && !showcaseMode) {
            setMetrics(metricsRef.current);
          }
        }
      } else if (mode === 'fast') {
        if (now - lastTick >= 16) {
          lastTick = now;
          const { episodeEnded } = advanceSingleStep(showcaseMode);
          if (episodeEnded && !showcaseMode) {
            setMetrics(metricsRef.current);
          }
        }
      } else if (mode === 'turbo') {
        let updated = false;
        for (let s = 0; s < 14; s++) {
          if (agentRef.current.nGames >= TOTAL_EPISODES) break;
          const { episodeEnded } = advanceSingleStep(false);
          if (episodeEnded) updated = true;
        }
        if (updated) setMetrics(metricsRef.current);
      } else if (mode === 'hyper') {
        // Time-budgeted batching (~14ms per animation frame) for fast 1,000-run completion
        const budgetEnd = performance.now() + 14;
        let updated = false;
        while (performance.now() < budgetEnd && agentRef.current.nGames < TOTAL_EPISODES) {
          const { episodeEnded } = advanceSingleStep(false);
          if (episodeEnded) updated = true;
        }
        if (updated) setMetrics(metricsRef.current);
      }

      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [isRunning, speedMode, showcaseMode, advanceSingleStep]);

  const handleReset = () => {
    setIsRunning(false);
    setShowcaseMode(false);
    envRef.current = new SnakeEnvironment();
    agentRef.current = new DQNAgent(TOTAL_EPISODES, 0.001);
    stepLossesRef.current = [];
    safeStepsRef.current = 0;
    totalStepsRef.current = 0;
    recordRef.current = 0;
    metricsRef.current = [];
    setMetrics([]);

    const state = envRef.current.getState();
    const pred = agentRef.current.selectAction(state, true);
    setSnapshot({
      snake: [...envRef.current.snake],
      food: { ...envRef.current.food },
      direction: envRef.current.direction,
      score: 0,
      state,
      qValues: pred.qValues,
      actionIdx: pred.actionIdx,
      wasRandom: false,
      hiddenActivations: pred.hiddenActivations,
      lastReward: 0,
      episode: 1,
      record: 0,
      epsilon: 1.0,
      currentStepLoss: 0,
    });
  };

  const handleToggleShowcase = () => {
    if (!showcaseMode) {
      agentRef.current.loadBestSnapshot();
      envRef.current.reset();
      setShowcaseMode(true);
      setSpeedMode('watch');
      setIsRunning(true);
    } else {
      setShowcaseMode(false);
    }
  };

  const handleExportGameplay = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const url = canvas.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = 'gameplay.png';
    a.click();
  };

  const latestMetric = metrics[metrics.length - 1];
  const dangerFlags: [number, number, number] = [
    snapshot.state[0],
    snapshot.state[1],
    snapshot.state[2],
  ];

  const primaryBtnLabel = isRunning
    ? 'Pause Training'
    : metrics.length >= TOTAL_EPISODES
      ? 'Watch AI Showcase'
      : metrics.length > 0
        ? 'Resume Training'
        : 'Start 1,000 Runs';

  const handlePrimaryCTA = () => {
    if (activeTab !== 'lab') setActiveTab('lab');
    setIsRunning((prev) => !prev);
  };

  return (
    <div className="min-h-screen bg-[#0B1120] text-slate-100 flex flex-col">
      {/* Top Bar Contract: Brand Wordmark — Clean Text Nav Links — 1 Primary Action */}
      <header className="border-b border-slate-800/90 bg-[#0B1120]/95 sticky top-0 z-20 backdrop-blur-sm">
        <div className="max-w-[1380px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('lab');
            }}
            className="text-lg font-display font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0"
          >
            Scratch Snake AI
          </a>

          <nav className="flex items-center gap-6 text-sm font-medium">
            <button
              onClick={() => setActiveTab('lab')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                activeTab === 'lab'
                  ? 'text-sky-400 border-sky-400'
                  : 'text-slate-400 hover:text-slate-100 border-transparent'
              }`}
            >
              Live Lab
            </button>
            <button
              onClick={() => setActiveTab('concepts')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                activeTab === 'concepts'
                  ? 'text-sky-400 border-sky-400'
                  : 'text-slate-400 hover:text-slate-100 border-transparent'
              }`}
            >
              Concept Guide
            </button>
            <button
              onClick={() => setActiveTab('codebase')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                activeTab === 'codebase'
                  ? 'text-sky-400 border-sky-400'
                  : 'text-slate-400 hover:text-slate-100 border-transparent'
              }`}
            >
              Python Codebase
            </button>
          </nav>

          <div className="shrink-0">
            <button
              onClick={handlePrimaryCTA}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 transition-colors whitespace-nowrap shrink-0"
            >
              {isRunning ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {primaryBtnLabel}
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1380px] w-full mx-auto px-6 py-6 space-y-6">
        {activeTab === 'lab' && (
          <>
            {/* 4-Column KPI Strip */}
            <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
                <div className="text-xs text-slate-400 mb-1">Training Progress</div>
                <div className="text-2xl font-mono font-semibold text-slate-100">
                  {metrics.length.toLocaleString()}{' '}
                  <span className="text-sm font-normal text-slate-500">
                    / {TOTAL_EPISODES.toLocaleString()} runs
                  </span>
                </div>
                <div className="text-xs text-slate-400 mt-1">
                  {showcaseMode ? 'AI Showcase Mode (Epsilon = 0)' : 'Deep Q-Learning Active'}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
                <div className="text-xs text-slate-400 mb-1">Score &amp; Record</div>
                <div className="text-2xl font-mono font-semibold text-slate-100">
                  {snapshot.score}{' '}
                  <span className="text-sm font-normal text-amber-400">
                    · Best {snapshot.record}
                  </span>
                </div>
                <div className="text-xs text-slate-400 mt-1 font-mono">
                  Mean-50: {(latestMetric?.meanScore50 ?? 0).toFixed(2)} food/run
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
                <div className="text-xs text-slate-400 mb-1">AI Accuracy Index</div>
                <div className="text-2xl font-mono font-semibold text-emerald-400">
                  {(latestMetric?.meanAccuracy50 ?? 0).toFixed(1)}%
                </div>
                <div className="text-xs text-slate-400 mt-1 font-mono">
                  Last Run: {(latestMetric?.accuracy ?? 0).toFixed(1)}%
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
                <div className="text-xs text-slate-400 mb-1">Loss &amp; Exploration</div>
                <div className="text-2xl font-mono font-semibold text-slate-100">
                  {(latestMetric?.loss ?? snapshot.currentStepLoss).toFixed(4)}
                </div>
                <div className="text-xs text-slate-400 mt-1 font-mono">
                  Epsilon: {snapshot.epsilon.toFixed(3)} · Reward:{' '}
                  {snapshot.lastReward >= 0 ? `+${snapshot.lastReward.toFixed(2)}` : snapshot.lastReward.toFixed(2)}
                </div>
              </div>
            </section>

            {/* Primary Interactive Stage: Left Game Arena / Right Neural State */}
            <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
              {/* Left Zone: Live Snake Arena + Speed Controls */}
              <div className="lg:col-span-6 rounded-xl border border-slate-800 bg-[#0F172A] p-5 flex flex-col justify-between space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h1 className="text-lg font-semibold text-slate-100">
                      Live Snake Arena
                    </h1>
                    <p className="text-xs text-slate-400">
                      20×20 grid · Relative steering · Real-time danger probes
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => setShowSensors((s) => !s)}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 ${
                        showSensors
                          ? 'border-sky-500/40 bg-sky-500/10 text-sky-300'
                          : 'border-slate-700 bg-slate-800/70 text-slate-400'
                      }`}
                    >
                      <Eye className="w-3.5 h-3.5" />
                      Sensor Rays
                    </button>
                    <button
                      onClick={handleExportGameplay}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-700 bg-slate-800/70 text-slate-200 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
                    >
                      <Camera className="w-3.5 h-3.5" />
                      gameplay.png
                    </button>
                  </div>
                </div>

                {/* Canvas centered */}
                <div className="flex justify-center">
                  <SnakeCanvas
                    snake={snapshot.snake}
                    food={snapshot.food}
                    direction={snapshot.direction}
                    dangerFlags={dangerFlags}
                    showSensors={showSensors}
                    canvasRef={canvasRef}
                  />
                </div>

                {/* Danger Sensors & Chosen Action Indicators (dual-coded color + explicit text) */}
                <div className="grid grid-cols-3 gap-2.5">
                  {(['Straight', 'Right', 'Left'] as const).map((dirName, idx) => {
                    const isDanger = dangerFlags[idx] === 1;
                    const isChosen = snapshot.actionIdx === idx;
                    return (
                      <div
                        key={dirName}
                        className={`rounded-lg border px-3 py-2 text-xs flex items-center justify-between ${
                          isChosen
                            ? 'border-sky-400/60 bg-sky-500/10'
                            : 'border-slate-800 bg-slate-900/60'
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="font-medium text-slate-200 truncate">{dirName}</div>
                          <div className="font-mono text-[11px] text-slate-400">
                            {isChosen ? 'Chosen' : 'Idle'}
                          </div>
                        </div>
                        <span
                          className={`font-mono text-[11px] font-semibold ${
                            isDanger ? 'text-rose-400' : 'text-emerald-400'
                          }`}
                        >
                          {isDanger ? 'DANGER' : 'CLEAR'}
                        </span>
                      </div>
                    );
                  })}
                </div>

                {/* Playback & Speed Mode Controls */}
                <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800/80">
                  <div className="inline-flex items-center p-1 rounded-lg bg-slate-900 border border-slate-800">
                    {(
                      [
                        { id: 'watch', label: 'Watch (15 FPS)', icon: Eye },
                        { id: 'fast', label: 'Fast (60 FPS)', icon: FastForward },
                        { id: 'turbo', label: 'Turbo', icon: Zap },
                        { id: 'hyper', label: 'Hyper 1000', icon: Zap },
                      ] as const
                    ).map((opt) => {
                      const active = !showcaseMode && speedMode === opt.id;
                      const Icon = opt.icon;
                      return (
                        <button
                          key={opt.id}
                          onClick={() => {
                            setShowcaseMode(false);
                            setSpeedMode(opt.id);
                          }}
                          className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                            active
                              ? 'bg-slate-800 text-sky-300 shadow-sm'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          <Icon className="w-3 h-3" />
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => {
                        setIsRunning(false);
                        const { episodeEnded } = advanceSingleStep(showcaseMode);
                        if (episodeEnded && !showcaseMode) setMetrics(metricsRef.current);
                      }}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-700 bg-slate-800/70 text-slate-200 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
                    >
                      <SkipForward className="w-3.5 h-3.5" />
                      Step
                    </button>
                    <button
                      onClick={handleToggleShowcase}
                      disabled={metrics.length === 0}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 disabled:opacity-40 disabled:cursor-not-allowed ${
                        showcaseMode
                          ? 'border-amber-400/60 bg-amber-500/15 text-amber-300'
                          : 'border-slate-700 bg-slate-800/70 text-slate-200 hover:bg-slate-700'
                      }`}
                    >
                      <Trophy className="w-3.5 h-3.5" />
                      {showcaseMode ? 'Exit Showcase' : 'AI Showcase'}
                    </button>
                    <button
                      onClick={handleReset}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-700 bg-slate-800/70 text-slate-300 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      Reset
                    </button>
                  </div>
                </div>
              </div>

              {/* Right Zone: Neural Visualizer + Recent Episode Telemetry */}
              <div className="lg:col-span-6 flex flex-col justify-between space-y-6">
                <NeuralVisualizer
                  state={snapshot.state}
                  qValues={snapshot.qValues}
                  actionIdx={snapshot.actionIdx}
                  wasRandom={snapshot.wasRandom}
                  hiddenActivations={snapshot.hiddenActivations}
                />

                {/* Compact Episode Log */}
                <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-5 flex-1">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-sm font-semibold text-slate-100">
                      Recent Training Episodes
                    </h3>
                    <span className="text-xs font-mono text-slate-400">
                      Action: {ACTION_LABELS[snapshot.actionIdx]}
                    </span>
                  </div>

                  {metrics.length === 0 ? (
                    <div className="py-8 text-center text-xs text-slate-400">
                      No completed episodes yet. Click Start 1,000 Runs to begin training from random weights.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead>
                          <tr className="border-b border-slate-800 text-slate-400">
                            <th className="py-2 pr-3 font-medium">Run</th>
                            <th className="py-2 pr-3 font-medium text-right">Score</th>
                            <th className="py-2 pr-3 font-medium text-right">Accuracy</th>
                            <th className="py-2 pr-3 font-medium text-right">Loss</th>
                            <th className="py-2 pr-3 font-medium text-right">Epsilon</th>
                            <th className="py-2 font-medium text-right">End State</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/60 font-mono">
                          {metrics
                            .slice(-6)
                            .reverse()
                            .map((m) => (
                              <tr key={m.episode} className="text-slate-200">
                                <td className="py-2 pr-3">#{m.episode}</td>
                                <td className="py-2 pr-3 text-right">{m.score}</td>
                                <td className="py-2 pr-3 text-right text-emerald-400">
                                  {m.accuracy.toFixed(1)}%
                                </td>
                                <td className="py-2 pr-3 text-right">{m.loss.toFixed(4)}</td>
                                <td className="py-2 pr-3 text-right text-slate-400">
                                  {m.epsilon.toFixed(3)}
                                </td>
                                <td className="py-2 text-right text-slate-400 capitalize">
                                  {m.deathReason}
                                </td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            </section>

            {/* Full-Width 3-Panel Live Telemetry Charts */}
            <TrainingCharts metrics={metrics} totalEpisodes={TOTAL_EPISODES} />
          </>
        )}

        {activeTab === 'concepts' && <ConceptGuide />}

        {activeTab === 'codebase' && <CodebaseExporter />}
      </main>
    </div>
  );
}
