import { NetworkSnapshot, ScratchNeuralNetwork } from './neuralNet';
import { RelativeActionIndex } from './snakeEnv';

export interface ExperienceTransition {
  state: Float32Array;
  actionIdx: RelativeActionIndex;
  reward: number;
  nextState: Float32Array;
  done: boolean;
}

export interface EpisodeMetric {
  episode: number;
  score: number;
  meanScore50: number;
  accuracy: number;
  meanAccuracy50: number;
  loss: number;
  epsilon: number;
  steps: number;
  deathReason: 'none' | 'wall' | 'self' | 'timeout';
}

export class DQNAgent {
  public readonly totalEpisodes: number;
  public readonly gamma = 0.9;
  public readonly maxMemory = 25000;
  public readonly batchSize = 128;
  public readonly targetSyncEvery = 10;

  public nGames = 0;
  public epsilon = 1.0;
  public policyNet: ScratchNeuralNetwork;
  public targetNet: ScratchNeuralNetwork;
  public bestSnapshot: NetworkSnapshot | null = null;
  public memory: ExperienceTransition[] = [];
  private memoryWriteIdx = 0;

  constructor(totalEpisodes = 1000, learningRate = 0.001) {
    this.totalEpisodes = totalEpisodes;
    this.policyNet = new ScratchNeuralNetwork([11, 128, 64, 3], learningRate);
    this.targetNet = new ScratchNeuralNetwork([11, 128, 64, 3], learningRate);
    this.targetNet.copyWeightsFrom(this.policyNet);
  }

  public updateEpsilon(): void {
    const decayHorizon = Math.max(1, Math.floor(this.totalEpisodes * 0.45));
    this.epsilon = Math.max(0.01, 1.0 - this.nGames / decayHorizon);
  }

  public remember(
    state: Float32Array,
    actionIdx: RelativeActionIndex,
    reward: number,
    nextState: Float32Array,
    done: boolean
  ): void {
    const transition: ExperienceTransition = {
      state: new Float32Array(state),
      actionIdx,
      reward,
      nextState: new Float32Array(nextState),
      done,
    };

    if (this.memory.length < this.maxMemory) {
      this.memory.push(transition);
    } else {
      this.memory[this.memoryWriteIdx] = transition;
      this.memoryWriteIdx = (this.memoryWriteIdx + 1) % this.maxMemory;
    }
  }

  public selectAction(
    state: Float32Array,
    evalMode = false
  ): {
    actionIdx: RelativeActionIndex;
    qValues: [number, number, number];
    hiddenActivations: Float32Array[];
    wasRandom: boolean;
  } {
    const { qValues, hiddenActivations } = this.policyNet.predictSingle(state);

    if (!evalMode && Math.random() < this.epsilon) {
      const randomIdx = Math.floor(Math.random() * 3) as RelativeActionIndex;
      return { actionIdx: randomIdx, qValues, hiddenActivations, wasRandom: true };
    }

    let bestIdx: RelativeActionIndex = 0;
    if (qValues[1] > qValues[bestIdx]) bestIdx = 1;
    if (qValues[2] > qValues[bestIdx]) bestIdx = 2;

    return { actionIdx: bestIdx, qValues, hiddenActivations, wasRandom: false };
  }

  public trainShortMemory(
    state: Float32Array,
    actionIdx: RelativeActionIndex,
    reward: number,
    nextState: Float32Array,
    done: boolean
  ): number {
    const { qValues } = this.policyNet.predictSingle(state);
    const target = new Float32Array(qValues);

    let qNew = reward;
    if (!done) {
      const nextQ = this.targetNet.predictSingle(nextState).qValues;
      const maxNextQ = Math.max(nextQ[0], nextQ[1], nextQ[2]);
      qNew = reward + this.gamma * maxNextQ;
    }

    target[actionIdx] = qNew;
    return this.policyNet.trainStep(state, target, 1);
  }

  public trainLongMemory(): number {
    const memLen = this.memory.length;
    if (memLen === 0) return 0;

    const sampleSize = Math.min(this.batchSize, memLen);
    const states = new Float32Array(sampleSize * 11);
    const nextStates = new Float32Array(sampleSize * 11);
    const sampled: ExperienceTransition[] = new Array(sampleSize);

    for (let i = 0; i < sampleSize; i++) {
      const idx = memLen <= this.batchSize ? i : Math.floor(Math.random() * memLen);
      const tr = this.memory[idx];
      sampled[i] = tr;
      states.set(tr.state, i * 11);
      nextStates.set(tr.nextState, i * 11);
    }

    const targets = this.policyNet.predictBatch(states, sampleSize);
    const nextQs = this.targetNet.predictBatch(nextStates, sampleSize);

    for (let i = 0; i < sampleSize; i++) {
      const tr = sampled[i];
      let qUpdate = tr.reward;
      if (!tr.done) {
        const offset = i * 3;
        const maxNext = Math.max(nextQs[offset], nextQs[offset + 1], nextQs[offset + 2]);
        qUpdate = tr.reward + this.gamma * maxNext;
      }
      targets[i * 3 + tr.actionIdx] = qUpdate;
    }

    const loss = this.policyNet.trainStep(states, targets, sampleSize);

    if (this.nGames % this.targetSyncEvery === 0) {
      this.targetNet.copyWeightsFrom(this.policyNet);
    }

    return loss;
  }

  public saveBestSnapshot(): void {
    this.bestSnapshot = this.policyNet.exportSnapshot();
  }

  public loadBestSnapshot(): boolean {
    if (!this.bestSnapshot) return false;
    this.policyNet.importSnapshot(this.bestSnapshot);
    return true;
  }

  public static computeAccuracyIndex(
    avgLoss: number,
    safeProgressSteps: number,
    totalSteps: number
  ): number {
    const qConfidence = 100.0 / (1.0 + Math.max(0.0, avgLoss));
    const navAccuracy = 100.0 * (safeProgressSteps / Math.max(1, totalSteps));
    return 0.5 * qConfidence + 0.5 * navAccuracy;
  }
}
