/**
 * Feed-forward Neural Network implemented completely from scratch in TypeScript.
 * Features He initialization, ReLU hidden activations, linear Q-value output,
 * MSE loss, analytical backpropagation, gradient clipping, and Adam optimizer.
 */

function randn(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

export interface ForwardCache {
  aPrev: Float32Array;
  z: Float32Array;
}

export interface NetworkSnapshot {
  layerSizes: number[];
  weights: number[][];
  biases: number[][];
}

export class ScratchNeuralNetwork {
  public readonly layerSizes: number[];
  public readonly numLayers: number;
  public lr: number;

  public weights: Float32Array[] = [];
  public biases: Float32Array[] = [];

  // Adam optimizer state
  private mW: Float32Array[] = [];
  private vW: Float32Array[] = [];
  private mB: Float32Array[] = [];
  private vB: Float32Array[] = [];
  private t = 0;
  private readonly beta1 = 0.9;
  private readonly beta2 = 0.999;
  private readonly eps = 1e-8;

  constructor(layerSizes: number[], learningRate = 0.001) {
    this.layerSizes = [...layerSizes];
    this.numLayers = layerSizes.length - 1;
    this.lr = learningRate;
    this.initParameters();
  }

  private initParameters(): void {
    this.weights = [];
    this.biases = [];
    this.mW = [];
    this.vW = [];
    this.mB = [];
    this.vB = [];

    for (let i = 0; i < this.numLayers; i++) {
      const inDim = this.layerSizes[i];
      const outDim = this.layerSizes[i + 1];
      const scale = i < this.numLayers - 1 ? Math.sqrt(2.0 / inDim) : Math.sqrt(1.0 / inDim);

      const w = new Float32Array(inDim * outDim);
      for (let j = 0; j < w.length; j++) {
        w[j] = randn() * scale;
      }
      const b = new Float32Array(outDim);

      this.weights.push(w);
      this.biases.push(b);
      this.mW.push(new Float32Array(inDim * outDim));
      this.vW.push(new Float32Array(inDim * outDim));
      this.mB.push(new Float32Array(outDim));
      this.vB.push(new Float32Array(outDim));
    }
  }

  /**
   * Forward pass for a flat batch matrix (batchSize x inputDim).
   * Returns flat output (batchSize x outputDim) and optional caches per layer.
   */
  public forwardBatch(
    inputs: Float32Array,
    batchSize: number,
    cacheActivations = false
  ): { output: Float32Array; caches: ForwardCache[]; hiddenActivations: Float32Array[] } {
    let a = inputs;
    let currentDim = this.layerSizes[0];
    const caches: ForwardCache[] = [];
    const hiddenActivations: Float32Array[] = [];

    for (let l = 0; l < this.numLayers; l++) {
      const inDim = currentDim;
      const outDim = this.layerSizes[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];

      const z = new Float32Array(batchSize * outDim);

      for (let row = 0; row < batchSize; row++) {
        const aOffset = row * inDim;
        const zOffset = row * outDim;
        for (let col = 0; col < outDim; col++) {
          let sum = b[col];
          for (let k = 0; k < inDim; k++) {
            sum += a[aOffset + k] * w[k * outDim + col];
          }
          z[zOffset + col] = sum;
        }
      }

      if (cacheActivations) {
        caches.push({ aPrev: a, z });
      }

      if (l < this.numLayers - 1) {
        const nextA = new Float32Array(batchSize * outDim);
        for (let i = 0; i < z.length; i++) {
          nextA[i] = z[i] > 0 ? z[i] : 0;
        }
        a = nextA;
        hiddenActivations.push(nextA);
      } else {
        a = z;
      }

      currentDim = outDim;
    }

    return { output: a, caches, hiddenActivations };
  }

  /**
   * Single-sample inference returning Q-values and hidden layer activations for UI visualization.
   */
  public predictSingle(state: Float32Array): { qValues: [number, number, number]; hiddenActivations: Float32Array[] } {
    const { output, hiddenActivations } = this.forwardBatch(state, 1, false);
    return {
      qValues: [output[0], output[1], output[2]],
      hiddenActivations,
    };
  }

  public predictBatch(inputs: Float32Array, batchSize: number): Float32Array {
    return this.forwardBatch(inputs, batchSize, false).output;
  }

  /**
   * Executes forward pass, MSE loss, backpropagation with gradient clipping, and Adam update.
   */
  public trainStep(inputs: Float32Array, targets: Float32Array, batchSize: number): number {
    const { output: yPred, caches } = this.forwardBatch(inputs, batchSize, true);
    const outDim = this.layerSizes[this.numLayers];
    const totalElements = batchSize * outDim;

    let lossSum = 0;
    let dz = new Float32Array(totalElements);
    const invN = 2.0 / totalElements;

    for (let i = 0; i < totalElements; i++) {
      const diff = yPred[i] - targets[i];
      lossSum += diff * diff;
      dz[i] = invN * diff;
    }

    const loss = lossSum / totalElements;
    this.t += 1;

    const gradsW: Float32Array[] = new Array(this.numLayers);
    const gradsB: Float32Array[] = new Array(this.numLayers);

    for (let l = this.numLayers - 1; l >= 0; l--) {
      const inDim = this.layerSizes[l];
      const curOutDim = this.layerSizes[l + 1];
      const { aPrev } = caches[l];

      const dw = new Float32Array(inDim * curOutDim);
      const db = new Float32Array(curOutDim);

      for (let row = 0; row < batchSize; row++) {
        const aOffset = row * inDim;
        const dzOffset = row * curOutDim;

        for (let col = 0; col < curOutDim; col++) {
          const gradVal = dz[dzOffset + col];
          db[col] += gradVal;
          for (let k = 0; k < inDim; k++) {
            dw[k * curOutDim + col] += aPrev[aOffset + k] * gradVal;
          }
        }
      }

      // Clip gradients [-5, 5] for Bellman target stability
      for (let i = 0; i < dw.length; i++) {
        if (dw[i] > 5.0) dw[i] = 5.0;
        else if (dw[i] < -5.0) dw[i] = -5.0;
      }
      for (let i = 0; i < db.length; i++) {
        if (db[i] > 5.0) db[i] = 5.0;
        else if (db[i] < -5.0) db[i] = -5.0;
      }

      gradsW[l] = dw;
      gradsB[l] = db;

      if (l > 0) {
        const w = this.weights[l];
        const prevZ = caches[l - 1].z;
        const nextDz = new Float32Array(batchSize * inDim);

        for (let row = 0; row < batchSize; row++) {
          const prevOffset = row * inDim;
          const dzOffset = row * curOutDim;
          for (let k = 0; k < inDim; k++) {
            if (prevZ[prevOffset + k] <= 0) {
              nextDz[prevOffset + k] = 0;
              continue;
            }
            let sum = 0;
            const wRowOffset = k * curOutDim;
            for (let col = 0; col < curOutDim; col++) {
              sum += dz[dzOffset + col] * w[wRowOffset + col];
            }
            nextDz[prevOffset + k] = sum;
          }
        }

        dz = nextDz;
      }
    }

    // Adam Parameter Update
    const biasCorr1 = 1.0 - Math.pow(this.beta1, this.t);
    const biasCorr2 = 1.0 - Math.pow(this.beta2, this.t);

    for (let l = 0; l < this.numLayers; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      const gw = gradsW[l];
      const gb = gradsB[l];
      const mw = this.mW[l];
      const vw = this.vW[l];
      const mb = this.mB[l];
      const vb = this.vB[l];

      for (let i = 0; i < w.length; i++) {
        mw[i] = this.beta1 * mw[i] + (1.0 - this.beta1) * gw[i];
        vw[i] = this.beta2 * vw[i] + (1.0 - this.beta2) * gw[i] * gw[i];
        const mHat = mw[i] / biasCorr1;
        const vHat = vw[i] / biasCorr2;
        w[i] -= (this.lr * mHat) / (Math.sqrt(vHat) + this.eps);
      }

      for (let i = 0; i < b.length; i++) {
        mb[i] = this.beta1 * mb[i] + (1.0 - this.beta1) * gb[i];
        vb[i] = this.beta2 * vb[i] + (1.0 - this.beta2) * gb[i] * gb[i];
        const mHat = mb[i] / biasCorr1;
        const vHat = vb[i] / biasCorr2;
        b[i] -= (this.lr * mHat) / (Math.sqrt(vHat) + this.eps);
      }
    }

    return loss;
  }

  public copyWeightsFrom(other: ScratchNeuralNetwork): void {
    for (let l = 0; l < this.numLayers; l++) {
      this.weights[l].set(other.weights[l]);
      this.biases[l].set(other.biases[l]);
    }
  }

  public exportSnapshot(): NetworkSnapshot {
    return {
      layerSizes: [...this.layerSizes],
      weights: this.weights.map((w) => Array.from(w)),
      biases: this.biases.map((b) => Array.from(b)),
    };
  }

  public importSnapshot(snapshot: NetworkSnapshot): void {
    for (let l = 0; l < this.numLayers; l++) {
      this.weights[l].set(snapshot.weights[l]);
      this.biases[l].set(snapshot.biases[l]);
    }
  }
}
