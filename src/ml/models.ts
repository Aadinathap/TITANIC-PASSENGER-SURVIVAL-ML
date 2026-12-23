import type { SerializedTreeNode } from './types.ts';

/**
 * Deterministic Mulberry32 PRNG matching fixed-seed reproducibility.
 */
export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function sigmoid(x: number): number {
  if (x >= 35) return 1 - 1e-15;
  if (x <= -35) return 1e-15;
  return 1 / (1 + Math.exp(-x));
}

function sampleFeatures(total: number, k: number, rng: () => number): number[] {
  const indices = new Array<number>(total);
  for (let i = 0; i < total; i++) indices[i] = i;
  const count = Math.max(1, Math.min(total, k));
  for (let i = 0; i < count; i++) {
    const j = i + Math.floor(rng() * (total - i));
    const tmp = indices[i];
    indices[i] = indices[j];
    indices[j] = tmp;
  }
  return indices.slice(0, count);
}

export function predictTree(tree: SerializedTreeNode[], x: Float64Array): number {
  let idx = 0;
  while (idx >= 0) {
    const node = tree[idx];
    if (node.f === -1) return node.v;
    idx = x[node.f] <= node.t ? node.l : node.r;
  }
  return 0;
}

// =========================================================================
// 1. Logistic Regression (L2-regularized binary cross-entropy via Adam+GD)
// =========================================================================
export interface LogisticModel {
  weights: number[];
  bias: number;
}

export function fitLogisticRegression(
  X: Float64Array[],
  y: number[],
  C = 0.7,
  maxIter = 450,
): LogisticModel {
  const n = X.length;
  const d = X[0].length;
  const w = new Float64Array(d);
  let b = Math.log(
    Math.max(1e-4, y.reduce((a, v) => a + v, 0) / Math.max(1, n)) /
      Math.max(1e-4, 1 - y.reduce((a, v) => a + v, 0) / Math.max(1, n)),
  );
  const lambda = 1 / Math.max(1e-4, C);

  // Adam optimizer for rapid smooth convergence on convex regularized log-loss
  const mw = new Float64Array(d);
  const vw = new Float64Array(d);
  let mb = 0;
  let vb = 0;
  const lr = 0.08;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const gradW = new Float64Array(d);

  for (let iter = 1; iter <= maxIter; iter++) {
    gradW.fill(0);
    let gradB = 0;
    for (let i = 0; i < n; i++) {
      const xi = X[i];
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * xi[j];
      const diff = sigmoid(z) - y[i];
      gradB += diff;
      for (let j = 0; j < d; j++) gradW[j] += diff * xi[j];
    }
    const invN = 1 / n;
    gradB *= invN;
    const b1c = 1 - Math.pow(beta1, iter);
    const b2c = 1 - Math.pow(beta2, iter);

    mb = beta1 * mb + (1 - beta1) * gradB;
    vb = beta2 * vb + (1 - beta2) * gradB * gradB;
    b -= lr * (mb / b1c) / (Math.sqrt(vb / b2c) + eps);

    let maxGrad = Math.abs(gradB);
    for (let j = 0; j < d; j++) {
      const g = (gradW[j] + lambda * w[j]) * invN;
      if (Math.abs(g) > maxGrad) maxGrad = Math.abs(g);
      mw[j] = beta1 * mw[j] + (1 - beta1) * g;
      vw[j] = beta2 * vw[j] + (1 - beta2) * g * g;
      w[j] -= lr * (mw[j] / b1c) / (Math.sqrt(vw[j] / b2c) + eps);
    }
    if (maxGrad < 1e-4) break;
  }

  return { weights: Array.from(w), bias: b };
}

export function predictLogistic(model: LogisticModel, x: Float64Array): number {
  let z = model.bias;
  for (let j = 0; j < model.weights.length; j++) z += model.weights[j] * x[j];
  return sigmoid(z);
}

// =========================================================================
// 2 & 3. Classification Trees for RandomForest & ExtraTrees
// =========================================================================
interface ClfTreeParams {
  maxDepth: number;
  minSamplesLeaf: number;
  maxFeatures: number;
  extraRandom: boolean;
}

function giniFromCounts(wPos: number, wTot: number): number {
  if (wTot <= 0) return 0;
  const p = wPos / wTot;
  return 2 * p * (1 - p);
}

function fitClassificationTree(
  X: Float64Array[],
  y: number[],
  sampleWeights: Float64Array,
  indices: number[],
  params: ClfTreeParams,
  rng: () => number,
  importances: Float64Array,
): SerializedTreeNode[] {
  const nFeat = X[0].length;
  const nodes: SerializedTreeNode[] = [];

  const build = (idxList: number[], depth: number): number => {
    let wPos = 0;
    let wTot = 0;
    for (let i = 0; i < idxList.length; i++) {
      const row = idxList[i];
      const sw = sampleWeights[row];
      wTot += sw;
      if (y[row] === 1) wPos += sw;
    }
    const prob = wTot > 0 ? wPos / wTot : 0.5;
    const nodeIdx = nodes.length;
    nodes.push({ f: -1, t: 0, l: -1, r: -1, v: prob });

    if (
      depth >= params.maxDepth ||
      idxList.length < params.minSamplesLeaf * 2 ||
      wPos <= 1e-9 ||
      wPos >= wTot - 1e-9
    ) {
      return nodeIdx;
    }

    const parentGini = giniFromCounts(wPos, wTot);
    const featSubset = sampleFeatures(nFeat, params.maxFeatures, rng);
    let bestGain = 1e-7;
    let bestF = -1;
    let bestT = 0;

    for (let fi = 0; fi < featSubset.length; fi++) {
      const f = featSubset[fi];
      if (params.extraRandom) {
        let minV = Infinity;
        let maxV = -Infinity;
        for (let i = 0; i < idxList.length; i++) {
          const v = X[idxList[i]][f];
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
        if (maxV - minV <= 1e-9) continue;
        const threshold = minV + rng() * (maxV - minV);
        let lPos = 0;
        let lTot = 0;
        let lCnt = 0;
        for (let i = 0; i < idxList.length; i++) {
          const row = idxList[i];
          if (X[row][f] <= threshold) {
            const sw = sampleWeights[row];
            lTot += sw;
            if (y[row] === 1) lPos += sw;
            lCnt++;
          }
        }
        const rCnt = idxList.length - lCnt;
        if (lCnt < params.minSamplesLeaf || rCnt < params.minSamplesLeaf) continue;
        const rTot = wTot - lTot;
        const rPos = wPos - lPos;
        const gain =
          parentGini - (lTot / wTot) * giniFromCounts(lPos, lTot) - (rTot / wTot) * giniFromCounts(rPos, rTot);
        if (gain > bestGain) {
          bestGain = gain;
          bestF = f;
          bestT = threshold;
        }
      } else {
        // Exact candidate scan across unique feature values (downsampled via quantiles if many)
        const vals = new Float64Array(idxList.length);
        for (let i = 0; i < idxList.length; i++) vals[i] = X[idxList[i]][f];
        vals.sort();
        const uniqueThresholds: number[] = [];
        const step = Math.max(1, Math.floor(vals.length / 18));
        for (let i = step - 1; i < vals.length - 1; i += step) {
          if (vals[i] < vals[i + 1]) {
            const mid = 0.5 * (vals[i] + vals[i + 1]);
            if (uniqueThresholds.length === 0 || mid !== uniqueThresholds[uniqueThresholds.length - 1]) {
              uniqueThresholds.push(mid);
            }
          }
        }
        for (let ti = 0; ti < uniqueThresholds.length; ti++) {
          const threshold = uniqueThresholds[ti];
          let lPos = 0;
          let lTot = 0;
          let lCnt = 0;
          for (let i = 0; i < idxList.length; i++) {
            const row = idxList[i];
            if (X[row][f] <= threshold) {
              const sw = sampleWeights[row];
              lTot += sw;
              if (y[row] === 1) lPos += sw;
              lCnt++;
            }
          }
          const rCnt = idxList.length - lCnt;
          if (lCnt < params.minSamplesLeaf || rCnt < params.minSamplesLeaf) continue;
          const rTot = wTot - lTot;
          const rPos = wPos - lPos;
          const gain =
            parentGini -
            (lTot / wTot) * giniFromCounts(lPos, lTot) -
            (rTot / wTot) * giniFromCounts(rPos, rTot);
          if (gain > bestGain) {
            bestGain = gain;
            bestF = f;
            bestT = threshold;
          }
        }
      }
    }

    if (bestF === -1) return nodeIdx;

    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    for (let i = 0; i < idxList.length; i++) {
      const row = idxList[i];
      if (X[row][bestF] <= bestT) leftIdx.push(row);
      else rightIdx.push(row);
    }
    if (leftIdx.length < params.minSamplesLeaf || rightIdx.length < params.minSamplesLeaf) {
      return nodeIdx;
    }

    importances[bestF] += bestGain * wTot;
    nodes[nodeIdx].f = bestF;
    nodes[nodeIdx].t = Number(bestT.toFixed(4));
    nodes[nodeIdx].l = build(leftIdx, depth + 1);
    nodes[nodeIdx].r = build(rightIdx, depth + 1);
    return nodeIdx;
  };

  build(indices, 0);
  for (let i = 0; i < nodes.length; i++) {
    nodes[i].v = Number(nodes[i].v.toFixed(4));
  }
  return nodes;
}

export interface ForestModel {
  trees: SerializedTreeNode[][];
  importances: number[];
}

export function fitForest(
  X: Float64Array[],
  y: number[],
  nTrees: number,
  extraRandom: boolean,
  seed: number,
): ForestModel {
  const n = X.length;
  const d = X[0].length;
  const rng = createRng(seed);
  // Keep probabilities calibrated to true manifest survival rate for crisp log-loss & ensemble blending
  const sampleWeights = new Float64Array(n);
  sampleWeights.fill(1.0);

  // Use generous feature subsampling when one-hot matrix is wide so sparse prefixes never starve trees
  const maxFeatures = extraRandom
    ? Math.max(4, Math.floor(0.65 * d))
    : Math.max(4, Math.round(0.32 * d));
  const maxDepth = extraRandom ? 7 : 6;
  const importances = new Float64Array(d);
  const trees: SerializedTreeNode[][] = [];

  for (let t = 0; t < nTrees; t++) {
    const bootIdx = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      bootIdx[i] = Math.floor(rng() * n);
    }
    const tree = fitClassificationTree(
      X,
      y,
      sampleWeights,
      bootIdx,
      {
        maxDepth,
        minSamplesLeaf: 3,
        maxFeatures,
        extraRandom,
      },
      rng,
      importances,
    );
    trees.push(tree);
  }

  let impSum = 0;
  for (let j = 0; j < d; j++) impSum += importances[j];
  const normImp = Array.from(importances, (v) => (impSum > 0 ? v / impSum : 0));
  return { trees, importances: normImp };
}

export function predictForest(trees: SerializedTreeNode[][], x: Float64Array): number {
  let sum = 0;
  for (let i = 0; i < trees.length; i++) sum += predictTree(trees[i], x);
  return sum / Math.max(1, trees.length);
}

// =========================================================================
// 4 & 5. Regularized Second-Order GBDT (GradientBoosting & XGBoost)
// =========================================================================
export interface BoostedModel {
  init: number;
  learningRate: number;
  trees: SerializedTreeNode[][];
  importances: number[];
}

interface BoostParams {
  nEstimators: number;
  learningRate: number;
  maxDepth: number;
  minSamplesLeaf: number;
  minChildWeight: number;
  regLambda: number;
  subsample: number;
  colsampleBytree: number;
  seed: number;
}

export function fitBoostedTrees(X: Float64Array[], y: number[], params: BoostParams): BoostedModel {
  const n = X.length;
  const d = X[0].length;
  const rng = createRng(params.seed);

  const posRate = Math.min(1 - 1e-4, Math.max(1e-4, y.reduce((a, v) => a + v, 0) / Math.max(1, n)));
  const init = Math.log(posRate / (1 - posRate));
  const rawPred = new Float64Array(n);
  rawPred.fill(init);

  const grad = new Float64Array(n);
  const hess = new Float64Array(n);
  const importances = new Float64Array(d);
  const trees: SerializedTreeNode[][] = [];

  for (let m = 0; m < params.nEstimators; m++) {
    for (let i = 0; i < n; i++) {
      const p = sigmoid(rawPred[i]);
      grad[i] = p - y[i];
      hess[i] = Math.max(1e-5, p * (1 - p));
    }

    const rowIdx: number[] = [];
    for (let i = 0; i < n; i++) {
      if (rng() < params.subsample) rowIdx.push(i);
    }
    if (rowIdx.length < params.minSamplesLeaf * 2) {
      for (let i = 0; i < n; i++) rowIdx.push(i);
    }

    const featSubset = sampleFeatures(d, Math.round(params.colsampleBytree * d), rng);
    const nodes: SerializedTreeNode[] = [];
    const lambda = params.regLambda;

    const build = (idxList: number[], depth: number): number => {
      let G = 0;
      let H = 0;
      for (let i = 0; i < idxList.length; i++) {
        const r = idxList[i];
        G += grad[r];
        H += hess[r];
      }
      const leafVal = -G / (H + lambda);
      const nodeIdx = nodes.length;
      nodes.push({ f: -1, t: 0, l: -1, r: -1, v: leafVal });

      if (depth >= params.maxDepth || idxList.length < params.minSamplesLeaf * 2) {
        return nodeIdx;
      }

      const parentScore = (G * G) / (H + lambda);
      let bestGain = 1e-6;
      let bestF = -1;
      let bestT = 0;

      for (let fi = 0; fi < featSubset.length; fi++) {
        const f = featSubset[fi];
        const vals = new Float64Array(idxList.length);
        for (let i = 0; i < idxList.length; i++) vals[i] = X[idxList[i]][f];
        vals.sort();
        const thresholds: number[] = [];
        const step = Math.max(1, Math.floor(vals.length / 16));
        for (let i = step - 1; i < vals.length - 1; i += step) {
          if (vals[i] < vals[i + 1]) {
            const mid = 0.5 * (vals[i] + vals[i + 1]);
            if (thresholds.length === 0 || mid !== thresholds[thresholds.length - 1]) {
              thresholds.push(mid);
            }
          }
        }
        for (let ti = 0; ti < thresholds.length; ti++) {
          const thr = thresholds[ti];
          let GL = 0;
          let HL = 0;
          let lCnt = 0;
          for (let i = 0; i < idxList.length; i++) {
            const r = idxList[i];
            if (X[r][f] <= thr) {
              GL += grad[r];
              HL += hess[r];
              lCnt++;
            }
          }
          const rCnt = idxList.length - lCnt;
          const HR = H - HL;
          if (
            lCnt < params.minSamplesLeaf ||
            rCnt < params.minSamplesLeaf ||
            HL < params.minChildWeight ||
            HR < params.minChildWeight
          ) {
            continue;
          }
          const GR = G - GL;
          const gain = 0.5 * ((GL * GL) / (HL + lambda) + (GR * GR) / (HR + lambda) - parentScore);
          if (gain > bestGain) {
            bestGain = gain;
            bestF = f;
            bestT = thr;
          }
        }
      }

      if (bestF === -1) return nodeIdx;
      const leftIdx: number[] = [];
      const rightIdx: number[] = [];
      for (let i = 0; i < idxList.length; i++) {
        const r = idxList[i];
        if (X[r][bestF] <= bestT) leftIdx.push(r);
        else rightIdx.push(r);
      }
      if (leftIdx.length < params.minSamplesLeaf || rightIdx.length < params.minSamplesLeaf) {
        return nodeIdx;
      }

      importances[bestF] += bestGain;
      nodes[nodeIdx].f = bestF;
      nodes[nodeIdx].t = Number(bestT.toFixed(4));
      nodes[nodeIdx].l = build(leftIdx, depth + 1);
      nodes[nodeIdx].r = build(rightIdx, depth + 1);
      return nodeIdx;
    };

    build(rowIdx, 0);
    for (let i = 0; i < nodes.length; i++) {
      nodes[i].v = Number(nodes[i].v.toFixed(4));
    }
    trees.push(nodes);

    for (let i = 0; i < n; i++) {
      rawPred[i] += params.learningRate * predictTree(nodes, X[i]);
    }
  }

  let impSum = 0;
  for (let j = 0; j < d; j++) impSum += importances[j];
  const normImp = Array.from(importances, (v) => (impSum > 0 ? v / impSum : 0));

  return {
    init,
    learningRate: params.learningRate,
    trees,
    importances: normImp,
  };
}

export function predictBoosted(
  init: number,
  learningRate: number,
  trees: SerializedTreeNode[][],
  x: Float64Array,
): number {
  let z = init;
  for (let i = 0; i < trees.length; i++) z += learningRate * predictTree(trees[i], x);
  return sigmoid(z);
}
