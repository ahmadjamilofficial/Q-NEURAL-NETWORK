import React from 'react';

export const ConceptGuide: React.FC = () => {
  return (
    <div className="space-y-8">
      <section className="rounded-xl border border-slate-800 bg-[#0F172A] p-6 sm:p-8">
        <div className="max-w-3xl">
          <p className="text-xs font-mono text-sky-400 mb-2">System Mechanics</p>
          <h2 className="text-2xl font-semibold text-slate-100 mb-3">
            How the From-Scratch Neural Network Learns Snake
          </h2>
          <p className="text-sm text-slate-300 leading-relaxed">
            The agent starts at episode zero with randomly initialized matrices and zero programmed
            game rules. Through 1,000 runs of Deep Q-Learning, it builds internal spatial policies
            using manual forward propagation, analytical backpropagation, and an Adam optimizer.
          </p>
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="rounded-xl border border-slate-800 bg-[#0F172A] p-6 space-y-4">
          <h3 className="text-lg font-semibold text-slate-100">
            01. From-Scratch Neural Network
          </h3>
          <p className="text-sm text-slate-300 leading-relaxed">
            Every layer and gradient step runs on raw typed arrays without PyTorch or TensorFlow.
            Hidden layers use ReLU activations with He initialization to preserve gradient variance,
            while the output layer produces linear Q-values for the three steering options.
          </p>
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4 font-mono text-xs text-slate-200 space-y-2">
            <div>Topology: 11 Inputs → 128 ReLU → 64 ReLU → 3 Q-Values</div>
            <div>Loss: MSE = mean((Q_pred - Q_target)^2)</div>
            <div>Optimizer: Adam (lr=0.001, beta1=0.9, beta2=0.999)</div>
            <div>Stability: Gradient Clipping [-5.0, +5.0] + Target Net Sync</div>
          </div>
        </section>

        <section className="rounded-xl border border-slate-800 bg-[#0F172A] p-6 space-y-4">
          <h3 className="text-lg font-semibold text-slate-100">
            02. State Vector &amp; Relative Steering
          </h3>
          <p className="text-sm text-slate-300 leading-relaxed">
            At every frame, the environment encodes immediate wall/body hazards, the snake&apos;s
            current heading, and relative food direction into 11 binary features. Predicting relative
            turns prevents illegal 180-degree self-collisions.
          </p>
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4 font-mono text-xs text-slate-200 space-y-2">
            <div>[0..2] Danger: [straight, right, left]</div>
            <div>[3..6] Heading: [left, right, up, down]</div>
            <div>[7..10] Food: [left, right, up, down]</div>
            <div>Actions: [1,0,0] Straight · [0,1,0] Right · [0,0,1] Left</div>
          </div>
        </section>

        <section className="rounded-xl border border-slate-800 bg-[#0F172A] p-6 space-y-4">
          <h3 className="text-lg font-semibold text-slate-100">
            03. Reward Shaping &amp; Bellman Updates
          </h3>
          <p className="text-sm text-slate-300 leading-relaxed">
            Rewards guide credit assignment across short-term per-step updates and end-of-episode
            mini-batch Experience Replay (256 transitions sampled from a 25,000-step buffer).
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4 font-medium">Event</th>
                  <th className="py-2 pr-4 font-medium">Reward</th>
                  <th className="py-2 font-medium">Role</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-slate-200">
                <tr>
                  <td className="py-2 pr-4">Food Eaten</td>
                  <td className="py-2 pr-4 font-mono text-emerald-400">+10.00</td>
                  <td className="py-2 text-slate-400">Primary goal reinforcement</td>
                </tr>
                <tr>
                  <td className="py-2 pr-4">Collision / Timeout</td>
                  <td className="py-2 pr-4 font-mono text-rose-400">-10.00</td>
                  <td className="py-2 text-slate-400">Fatal hazard &amp; loop penalty</td>
                </tr>
                <tr>
                  <td className="py-2 pr-4">Closer to Food</td>
                  <td className="py-2 pr-4 font-mono text-sky-400">+0.10</td>
                  <td className="py-2 text-slate-400">Early exploration guidance</td>
                </tr>
                <tr>
                  <td className="py-2 pr-4">Away from Food</td>
                  <td className="py-2 pr-4 font-mono text-amber-400">-0.15</td>
                  <td className="py-2 text-slate-400">Net -0.05 blocks oscillation</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="rounded-xl border border-slate-800 bg-[#0F172A] p-6 space-y-4">
          <h3 className="text-lg font-semibold text-slate-100">
            04. AI Accuracy Index &amp; Graph Quality
          </h3>
          <p className="text-sm text-slate-300 leading-relaxed">
            Because Reinforcement Learning lacks fixed supervised labels, the Accuracy Index blends
            Bellman prediction confidence with safe food-seeking efficiency on a 0–100% scale:
          </p>
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4 font-mono text-xs text-slate-200 space-y-2">
            <div>Q_Confidence = 100 / (1 + TD_MSE_Loss)</div>
            <div>Nav_Accuracy = 100 * (Safe_Progress_Steps / Total_Steps)</div>
            <div className="text-emerald-400">
              Accuracy_Index = 0.5 * Q_Confidence + 0.5 * Nav_Accuracy
            </div>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Early random runs hover near 35–45%. As epsilon decays linearly to 0.01 by Run 450,
            TD loss shrinks and safe pathing climbs into the 80–92%+ range.
          </p>
        </section>
      </div>
    </div>
  );
};
