import type { ConfusionCounts, ModelName, RocPoint } from './types.ts';

export function computeAccuracy(yTrue: number[], probs: number[], threshold = 0.5): number {
  if (yTrue.length === 0) return 0;
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    if (pred === yTrue[i]) correct++;
  }
  return correct / yTrue.length;
}

export function computeLogLoss(yTrue: number[], probs: number[]): number {
  if (yTrue.length === 0) return 0;
  const eps = 1e-15;
  let sum = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const p = Math.min(1 - eps, Math.max(eps, probs[i]));
    sum += -(yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1 - p));
  }
  return sum / yTrue.length;
}

export function computeConfusion(yTrue: number[], probs: number[], threshold = 0.5): ConfusionCounts {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    const actual = yTrue[i];
    if (pred === 1 && actual === 1) tp++;
    else if (pred === 1 && actual === 0) fp++;
    else if (pred === 0 && actual === 0) tn++;
    else fn++;
  }
  return { tp, fp, tn, fn };
}

export function computeClassificationStats(yTrue: number[], probs: number[], threshold = 0.5) {
  const c = computeConfusion(yTrue, probs, threshold);
  const precision = c.tp + c.fp === 0 ? 0 : c.tp / (c.tp + c.fp);
  const recall = c.tp + c.fn === 0 ? 0 : c.tp / (c.tp + c.fn);
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
  const accuracy = (c.tp + c.tn) / Math.max(1, yTrue.length);
  return { ...c, precision, recall, f1, accuracy };
}

/**
 * Computes exact ROC-AUC via Mann-Whitney rank statistic (tie-averaged).
 */
export function computeRocAuc(yTrue: number[], probs: number[]): number {
  const n = yTrue.length;
  const pairs = new Array<{ p: number; y: number }>(n);
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < n; i++) {
    pairs[i] = { p: probs[i], y: yTrue[i] };
    if (yTrue[i] === 1) pos++;
    else neg++;
  }
  if (pos === 0 || neg === 0) return 0.5;
  pairs.sort((a, b) => a.p - b.p);

  let rankSum = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j < n && pairs[j].p === pairs[i].p) j++;
    const avgRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) {
      if (pairs[k].y === 1) rankSum += avgRank;
    }
    i = j;
  }
  return (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

/**
 * Produces downsampled ROC curve points suitable for crisp interactive charts.
 */
export function computeRocCurve(yTrue: number[], probs: number[], maxPoints = 60): RocPoint[] {
  const n = yTrue.length;
  let pos = 0;
  let neg = 0;
  const pairs = new Array<{ p: number; y: number }>(n);
  for (let i = 0; i < n; i++) {
    pairs[i] = { p: probs[i], y: yTrue[i] };
    if (yTrue[i] === 1) pos++;
    else neg++;
  }
  if (pos === 0 || neg === 0) {
    return [
      { fpr: 0, tpr: 0 },
      { fpr: 1, tpr: 1 },
    ];
  }
  pairs.sort((a, b) => b.p - a.p);

  const raw: RocPoint[] = [{ fpr: 0, tpr: 0 }];
  let tp = 0;
  let fp = 0;
  for (let i = 0; i < n; i++) {
    if (pairs[i].y === 1) tp++;
    else fp++;
    if (i === n - 1 || pairs[i].p !== pairs[i + 1].p) {
      raw.push({
        fpr: Number((fp / neg).toFixed(4)),
        tpr: Number((tp / pos).toFixed(4)),
      });
    }
  }
  if (raw.length <= maxPoints) return raw;
  const out: RocPoint[] = [raw[0]];
  const step = (raw.length - 1) / (maxPoints - 1);
  for (let i = 1; i < maxPoints - 1; i++) {
    out.push(raw[Math.round(i * step)]);
  }
  out.push(raw[raw.length - 1]);
  return out;
}

export function normalizeWeights(weights: Record<ModelName, number>): Record<ModelName, number> {
  const keys = Object.keys(weights) as ModelName[];
  const sum = keys.reduce((acc, k) => acc + Math.max(0, weights[k]), 0);
  if (sum <= 0) {
    return {
      GradientBoosting: 0.2,
      RandomForest: 0.2,
      ExtraTrees: 0.2,
      XGBoost: 0.2,
      LogisticRegression: 0.2,
    };
  }
  const out = {} as Record<ModelName, number>;
  for (const k of keys) {
    out[k] = Math.max(0, weights[k]) / sum;
  }
  return out;
}

export function blendProbabilities(
  matrix: Record<ModelName, number>[],
  weights: Record<ModelName, number>,
): number[] {
  const nw = normalizeWeights(weights);
  const keys = Object.keys(nw) as ModelName[];
  return matrix.map((row) => {
    let s = 0;
    for (const k of keys) {
      s += nw[k] * row[k];
    }
    return s;
  });
}

export function computeThresholdSweep(
  yTrue: number[],
  oofBlend: number[],
  testBlend: number[],
  minT = 0.35,
  maxT = 0.65,
  step = 0.01,
) {
  const points: {
    threshold: number;
    accuracy: number;
    f1: number;
    logLoss: number;
    oofSurvivors: number;
    testSurvivors: number;
  }[] = [];

  for (let t = minT; t <= maxT + 1e-9; t += step) {
    const th = Number(t.toFixed(2));
    const stats = computeClassificationStats(yTrue, oofBlend, th);
    let testSurvivors = 0;
    for (let i = 0; i < testBlend.length; i++) {
      if (testBlend[i] >= th) testSurvivors++;
    }
    points.push({
      threshold: th,
      accuracy: Number(stats.accuracy.toFixed(5)),
      f1: Number(stats.f1.toFixed(5)),
      logLoss: Number(computeLogLoss(yTrue, oofBlend).toFixed(5)),
      oofSurvivors: stats.tp + stats.fp,
      testSurvivors,
    });
  }
  return points;
}
