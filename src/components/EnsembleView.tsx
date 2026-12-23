import { useMemo } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download, RotateCcw } from 'lucide-react';
import { buildSubmissionCsv, downloadTextFile } from '../ml/csv.ts';
import {
  computeClassificationStats,
  computeLogLoss,
  computeRocAuc,
  computeThresholdSweep,
  normalizeWeights,
} from '../ml/metrics.ts';
import {
  DEFAULT_BLEND_WEIGHTS,
  MODEL_LABELS,
  MODEL_NAMES,
  type ModelArtifact,
  type ModelName,
} from '../ml/types.ts';

interface EnsembleViewProps {
  artifact: ModelArtifact;
  blendWeights: Record<ModelName, number>;
  setBlendWeights: (w: Record<ModelName, number>) => void;
  threshold: number;
  setThreshold: (t: number) => void;
  oofStratBlend: number[];
  testBlend: number[];
}

export function EnsembleView({
  artifact,
  blendWeights,
  setBlendWeights,
  threshold,
  setThreshold,
  oofStratBlend,
  testBlend,
}: EnsembleViewProps) {
  const y = useMemo(() => artifact.trainRecords.map((r) => r.survived), [artifact]);
  const nw = useMemo(() => normalizeWeights(blendWeights), [blendWeights]);

  const stats = useMemo(
    () => ({
      ...computeClassificationStats(y, oofStratBlend, threshold),
      auc: computeRocAuc(y, oofStratBlend),
      logLoss: computeLogLoss(y, oofStratBlend),
    }),
    [y, oofStratBlend, threshold],
  );

  const sweepData = useMemo(
    () => computeThresholdSweep(y, oofStratBlend, testBlend, 0.35, 0.65, 0.01),
    [y, oofStratBlend, testBlend],
  );

  const bestSweep = useMemo(() => {
    return sweepData.reduce((best, cur) => (cur.accuracy > best.accuracy ? cur : best), sweepData[0]);
  }, [sweepData]);

  const probHistogram = useMemo(() => {
    const bins = Array.from({ length: 10 }, (_, idx) => ({
      bucket: `${idx * 10}–${(idx + 1) * 10}%`,
      survived: 0,
      perished: 0,
    }));
    for (let i = 0; i < oofStratBlend.length; i++) {
      const b = Math.min(9, Math.max(0, Math.floor(oofStratBlend[i] * 10)));
      if (y[i] === 1) bins[b].survived++;
      else bins[b].perished++;
    }
    return bins;
  }, [oofStratBlend, y]);

  const exportBlend = (th: number) => {
    const ids = artifact.testRecords.map((r) => r.id);
    const csv = buildSubmissionCsv(ids, testBlend, th);
    downloadTextFile(`submission_v6_blend_${String(th.toFixed(2)).replace('.', '')}.csv`, csv);
  };

  const exportModel = (name: ModelName) => {
    const ids = artifact.testRecords.map((r) => r.id);
    const probs = artifact.testRecords.map((r) => r.probs[name]);
    const csv = buildSubmissionCsv(ids, probs, 0.5);
    downloadTextFile(`submission_v6_${name.toLowerCase()}.csv`, csv);
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between border-b border-border-hairline pb-5">
        <div>
          <p className="text-xs font-medium text-ink-muted mb-1">
            Blend diagnostics · {artifact.trainCount} out-of-fold rows · {artifact.testCount} test predictions
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Ensemble Weights &amp; Decision Threshold
          </h1>
        </div>
        <button
          onClick={() => {
            setBlendWeights({ ...DEFAULT_BLEND_WEIGHTS });
            setThreshold(0.5);
          }}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-ink bg-surface border border-border-hairline rounded-md hover:bg-surface-muted transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          Reset defaults
        </button>
      </div>

      {/* Controls + Threshold Sweep */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        {/* Weight Sliders */}
        <section className="xl:col-span-5 bg-surface border border-border-hairline rounded-lg p-6 space-y-5">
          <div className="flex items-start justify-between">
            <div>
              <h2 className="text-base font-semibold text-ink">Model Blend Weights</h2>
              <p className="text-xs text-ink-muted mt-0.5">
                Sliders normalize automatically to 100%. Defaults match Suhail Solver v6.
              </p>
            </div>
          </div>

          <div className="space-y-4">
            {MODEL_NAMES.map((name) => (
              <div key={name} className="space-y-1.5">
                <div className="flex items-center justify-between text-sm">
                  <label htmlFor={`weight-${name}`} className="font-medium text-ink">
                    {MODEL_LABELS[name]}
                  </label>
                  <span className="font-mono tabular-nums text-xs text-ink-secondary">
                    {(nw[name] * 100).toFixed(1)}%
                  </span>
                </div>
                <input
                  id={`weight-${name}`}
                  type="range"
                  min={0}
                  max={100}
                  step={1}
                  value={Math.round(blendWeights[name] * 100)}
                  onChange={(e) =>
                    setBlendWeights({
                      ...blendWeights,
                      [name]: Number(e.target.value) / 100,
                    })
                  }
                  className="w-full accent-accent cursor-pointer"
                />
              </div>
            ))}
          </div>

          <div className="pt-4 border-t border-border-hairline space-y-2">
            <div className="flex items-center justify-between text-sm">
              <label htmlFor="threshold-slider" className="font-medium text-ink">
                Classification Threshold
              </label>
              <span className="font-mono tabular-nums text-sm font-semibold text-accent">
                {threshold.toFixed(2)}
              </span>
            </div>
            <input
              id="threshold-slider"
              type="range"
              min={35}
              max={65}
              step={1}
              value={Math.round(threshold * 100)}
              onChange={(e) => setThreshold(Number(e.target.value) / 100)}
              className="w-full accent-accent cursor-pointer"
            />
            <p className="text-xs text-ink-muted tabular-nums">
              OOF peak at {bestSweep.threshold.toFixed(2)} ({(bestSweep.accuracy * 100).toFixed(2)}%). Default 0.50 avoids overfitting the same fold predictions.
            </p>
          </div>
        </section>

        {/* Threshold Sweep Chart */}
        <section className="xl:col-span-7 bg-surface border border-border-hairline rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-ink">Threshold Sweep Diagnostic</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Out-of-fold accuracy versus predicted survivors across the 418-passenger test manifest.
            </p>
          </div>
          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={sweepData} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  dataKey="threshold"
                  tickFormatter={(v) => Number(v).toFixed(2)}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                />
                <YAxis
                  yAxisId="acc"
                  domain={[0.78, 0.86]}
                  tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                  tick={{ fontSize: 11, fill: '#1E3A5F' }}
                />
                <YAxis
                  yAxisId="surv"
                  orientation="right"
                  domain={[90, 210]}
                  tick={{ fontSize: 11, fill: '#0D6E6E' }}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: 6, fontSize: 12 }}
                  labelFormatter={(v) => `Threshold ${Number(v).toFixed(2)}`}
                  formatter={(value, name) =>
                    name === 'accuracy'
                      ? [`${(Number(value ?? 0) * 100).toFixed(2)}%`, 'OOF Accuracy']
                      : [`${value ?? 0} / ${artifact.testCount}`, 'Test Survivors']
                  }
                />
                <Legend
                  wrapperStyle={{ fontSize: 12 }}
                  formatter={(v) => (v === 'accuracy' ? 'OOF Accuracy' : 'Predicted Test Survivors')}
                />
                <ReferenceLine yAxisId="acc" x={threshold} stroke="#B45309" strokeDasharray="4 4" />
                <Line yAxisId="acc" type="monotone" dataKey="accuracy" stroke="#1E3A5F" strokeWidth={2.2} dot={false} />
                <Line yAxisId="surv" type="monotone" dataKey="testSurvivors" stroke="#0D6E6E" strokeWidth={1.8} strokeDasharray="4 2" dot={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Confusion Matrix + Probability Distribution */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <section className="xl:col-span-5 bg-surface border border-border-hairline rounded-lg p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-ink">Out-of-Fold Confusion Matrix</h2>
            <p className="text-xs text-ink-muted mt-0.5 tabular-nums">
              Precision {(stats.precision * 100).toFixed(1)}% · Recall {(stats.recall * 100).toFixed(1)}% · F1 {(stats.f1 * 100).toFixed(1)}%
            </p>
          </div>

          <div className="grid grid-cols-[90px_1fr_1fr] gap-2 text-xs">
            <div />
            <div className="text-center font-medium text-ink-muted pb-1">Pred. Perished</div>
            <div className="text-center font-medium text-ink-muted pb-1">Pred. Survived</div>

            <div className="flex items-center font-medium text-ink-muted">Actual Perished</div>
            <div className="bg-surface-muted border border-border-hairline rounded-md p-4 text-center">
              <p className="text-2xl font-semibold font-mono tabular-nums text-ink">{stats.tn}</p>
              <p className="text-[11px] text-ink-muted mt-1">True Negative</p>
            </div>
            <div className="bg-perished-soft border border-perished/20 rounded-md p-4 text-center">
              <p className="text-2xl font-semibold font-mono tabular-nums text-perished">{stats.fp}</p>
              <p className="text-[11px] text-perished mt-1">False Positive</p>
            </div>

            <div className="flex items-center font-medium text-ink-muted">Actual Survived</div>
            <div className="bg-amber-soft border border-amber/20 rounded-md p-4 text-center">
              <p className="text-2xl font-semibold font-mono tabular-nums text-amber">{stats.fn}</p>
              <p className="text-[11px] text-amber mt-1">False Negative</p>
            </div>
            <div className="bg-survived-soft border border-survived/20 rounded-md p-4 text-center">
              <p className="text-2xl font-semibold font-mono tabular-nums text-survived">{stats.tp}</p>
              <p className="text-[11px] text-survived mt-1">True Positive</p>
            </div>
          </div>
        </section>

        <section className="xl:col-span-7 bg-surface border border-border-hairline rounded-lg p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-ink">Predicted Probability Separation</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Distribution of out-of-fold survival probabilities separated by true outcome.
            </p>
          </div>
          <div className="h-[240px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={probHistogram} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: '#64748B' }} axisLine={{ stroke: '#E2E8F0' }} tickLine={false} />
                <YAxis tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: 6, fontSize: 12 }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="perished" name="Actual Perished" stackId="a" fill="#9F1239" fillOpacity={0.78} />
                <Bar dataKey="survived" name="Actual Survived" stackId="a" fill="#0D6E6E" fillOpacity={0.88} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Submission Export Grid */}
      <section className="bg-surface border border-border-hairline rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-border-hairline">
          <h2 className="text-base font-semibold text-ink">Kaggle Submission CSV Exports</h2>
          <p className="text-xs text-ink-muted mt-0.5">
            Generates real PassengerId,Survived files for all {artifact.testCount} passengers in test.csv.
          </p>
        </div>
        <div className="divide-y divide-border-hairline">
          {[0.48, 0.49, 0.5, 0.51, 0.52].map((th) => {
            const count = testBlend.filter((p) => p >= th).length;
            const isCurrent = Math.abs(th - threshold) < 0.005;
            return (
              <div key={th} className="px-6 py-3 flex items-center justify-between gap-4 hover:bg-canvas/70">
                <div>
                  <p className="text-sm font-medium text-ink font-mono tabular-nums">
                    submission_v6_blend_{String(th.toFixed(2)).replace('.', '')}.csv
                  </p>
                  <p className="text-xs text-ink-muted tabular-nums">
                    Threshold {th.toFixed(2)} · {count} predicted survivors{isCurrent ? ' · Active threshold' : ''}
                  </p>
                </div>
                <button
                  onClick={() => exportBlend(th)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink bg-surface border border-border-hairline rounded-md hover:bg-surface-muted transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download
                </button>
              </div>
            );
          })}
          {MODEL_NAMES.map((name) => {
            const count = artifact.testRecords.filter((r) => r.probs[name] >= 0.5).length;
            return (
              <div key={name} className="px-6 py-3 flex items-center justify-between gap-4 hover:bg-canvas/70">
                <div>
                  <p className="text-sm font-medium text-ink font-mono tabular-nums">
                    submission_v6_{name.toLowerCase()}.csv
                  </p>
                  <p className="text-xs text-ink-muted tabular-nums">
                    {MODEL_LABELS[name]} @ 0.50 · {count} predicted survivors
                  </p>
                </div>
                <button
                  onClick={() => exportModel(name)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink bg-surface border border-border-hairline rounded-md hover:bg-surface-muted transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download
                </button>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
