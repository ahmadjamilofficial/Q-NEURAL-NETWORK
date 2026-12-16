import React, { useState } from 'react';
import { Check, Copy, Download, FileCode2, FolderTree } from 'lucide-react';
import { buildZipBlob } from '../utils/zipBuilder';

import pyReadme from '../../python-app/README.md?raw';
import pyRequirements from '../../python-app/requirements.txt?raw';
import pyPyproject from '../../python-app/pyproject.toml?raw';
import pyRun from '../../python-app/run.py?raw';
import pyCi from '../../python-app/.github/workflows/ci.yml?raw';
import pyInit from '../../python-app/src/snake_ai/__init__.py?raw';
import pyConfig from '../../python-app/src/snake_ai/config.py?raw';
import pyNeuralNet from '../../python-app/src/snake_ai/neural_net.py?raw';
import pyEnvironment from '../../python-app/src/snake_ai/environment.py?raw';
import pyAgent from '../../python-app/src/snake_ai/agent.py?raw';
import pyVisualizer from '../../python-app/src/snake_ai/visualizer.py?raw';
import pyApp from '../../python-app/src/snake_ai/app.py?raw';
import pyTests from '../../python-app/tests/test_core.py?raw';

interface RepoFile {
  path: string;
  content: string;
  summary: string;
}

const REPO_FILES: RepoFile[] = [
  { path: 'README.md', content: pyReadme, summary: 'Project documentation with image embeds, concepts & accuracy index' },
  { path: 'run.py', content: pyRun, summary: 'Single-command launcher for 1,000-run training & showcase' },
  { path: 'src/snake_ai/neural_net.py', content: pyNeuralNet, summary: 'Pure NumPy Neural Network (ReLU, He Init, Backprop, Adam)' },
  { path: 'src/snake_ai/environment.py', content: pyEnvironment, summary: 'Pygame Snake Arena, danger sensors & telemetry HUD' },
  { path: 'src/snake_ai/agent.py', content: pyAgent, summary: 'DQN Agent, Experience Replay, Target Net & Accuracy Index' },
  { path: 'src/snake_ai/visualizer.py', content: pyVisualizer, summary: 'Live Line2D Matplotlib dashboard & 200-DPI PNG export' },
  { path: 'src/snake_ai/app.py', content: pyApp, summary: 'Application training loop & --eval-only showcase mode' },
  { path: 'src/snake_ai/config.py', content: pyConfig, summary: 'Hyperparameters, board dimensions & color palette' },
  { path: 'src/snake_ai/__init__.py', content: pyInit, summary: 'Package version metadata' },
  { path: 'tests/test_core.py', content: pyTests, summary: 'Unit tests for forward pass, backprop & agent' },
  { path: 'pyproject.toml', content: pyPyproject, summary: 'Modern Python packaging & CLI entry point' },
  { path: 'requirements.txt', content: pyRequirements, summary: 'NumPy, Pygame & Matplotlib dependencies' },
  { path: '.github/workflows/ci.yml', content: pyCi, summary: 'GitHub Actions automated unit test workflow' },
];

const GITIGNORE_CONTENT = `__pycache__/
*.py[cod]
*$py.class
*.egg-info/
build/
dist/
.pytest_cache/
.venv/
venv/
.DS_Store
`;

export const CodebaseExporter: React.FC = () => {
  const [selectedPath, setSelectedPath] = useState<string>('README.md');
  const [copied, setCopied] = useState(false);

  const activeFile = REPO_FILES.find((f) => f.path === selectedPath) ?? REPO_FILES[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard fallback ignored if blocked
    }
  };

  const handleDownloadZip = () => {
    const entries = [
      ...REPO_FILES.map((f) => ({ path: `snake-scratch-ai/${f.path}`, content: f.content })),
      { path: 'snake-scratch-ai/.gitignore', content: GITIGNORE_CONTENT },
      { path: 'snake-scratch-ai/assets/.gitkeep', content: '' },
      { path: 'snake-scratch-ai/checkpoints/.gitkeep', content: '' },
    ];
    const blob = buildZipBlob(entries);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'snake-scratch-ai.zip';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-800 bg-[#0F172A] p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-slate-100">
            Standalone Python Application Codebase
          </h2>
          <p className="text-sm text-slate-400 mt-1">
            Complete modular package in <span className="font-mono text-slate-300">python-app/</span> ready for GitHub, local Pygame execution, and CI.
          </p>
        </div>
        <button
          onClick={handleDownloadZip}
          className="inline-flex items-center gap-2 px-4 py-2.5 text-xs font-semibold rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-4 h-4" />
          Download Python Project (.zip)
        </button>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* File Tree */}
        <aside className="lg:col-span-4 rounded-xl border border-slate-800 bg-[#0F172A] p-4 flex flex-col">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-400 pb-3 mb-2 border-b border-slate-800">
            <FolderTree className="w-4 h-4 text-sky-400" />
            <span>Repository Files ({REPO_FILES.length})</span>
          </div>
          <div className="space-y-1 overflow-y-auto max-h-[540px] pr-1">
            {REPO_FILES.map((file) => {
              const active = file.path === selectedPath;
              return (
                <button
                  key={file.path}
                  onClick={() => setSelectedPath(file.path)}
                  className={`w-full text-left px-3 py-2 rounded-lg text-xs transition-colors flex items-center gap-2 ${
                    active
                      ? 'bg-sky-500/15 text-sky-200 border border-sky-500/40'
                      : 'text-slate-300 hover:bg-slate-800/70 border border-transparent'
                  }`}
                >
                  <FileCode2 className="w-3.5 h-3.5 shrink-0 text-slate-400" />
                  <span className="font-mono truncate">{file.path}</span>
                </button>
              );
            })}
          </div>
        </aside>

        {/* File Viewer */}
        <div className="lg:col-span-8 rounded-xl border border-slate-800 bg-[#0F172A] flex flex-col overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-800 bg-slate-900/60">
            <div className="min-w-0">
              <div className="font-mono text-xs font-semibold text-slate-100 truncate">
                {activeFile.path}
              </div>
              <div className="text-xs text-slate-400 truncate">{activeFile.summary}</div>
            </div>
            <button
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy File'}
            </button>
          </div>
          <pre className="p-4 text-xs font-mono text-slate-200 overflow-auto max-h-[540px] leading-relaxed bg-[#0B1220]">
            <code>{activeFile.content}</code>
          </pre>
        </div>
      </div>
    </div>
  );
};
