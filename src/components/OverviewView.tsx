import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  computeAccuracy,
  computeClassificationStats,
  computeLogLoss,
  computeRocAuc,
  computeRocCurve,
  normalizeWeights,
} from '../ml/metrics.ts';
import {
  MODEL_COLORS,
  MODEL_LABELS,
  MODEL_NAMES,
  MODEL_SHORT_LABELS,
  NOTEBOOK_REFERENCE_BLEND,
  NOTEBOOK_REFERENCE_RESULTS,
  type ModelArtifact,
  type ModelName,
} from '../ml/types.ts';

interface OverviewViewProps {
  artifact: ModelArtifact;
  blendWeights: Record<ModelName, number>;
  threshold: number;
  oofStratBlend: number[];
  oofGroupBlend: number[];
  testBlend: number[];
  onNavigate: (tab: string) => void;
}

export function OverviewView({
  artifact,
  blendWeights,
  threshold,
  oofStratBlend,
  oofGroupBlend,
  testBlend,
  onNavigate,
}: OverviewViewProps) {
  const [showNotebookRef, setShowNotebookRef] = useState(true);
  const [rocSplit, setRocSplit] = useState<'strat' | 'group'>('strat');

  const y = useMemo(() => artifact.trainRecords.map((r) => r.survived), [artifact]);
  const nw = useMemo(() => normalizeWeights(blendWeights), [blendWeights]);

  const stratBlendStats = useMemo(
    () => ({
      auc: computeRocAuc(y, oofStratBlend),
      logLoss: computeLogLoss(y, oofStratBlend),
      ...computeClassificationStats(y, oofStratBlend, threshold),
    }),
    [y, oofStratBlend, threshold],
  );

  const groupBlendStats = useMemo(
    () => ({
      accuracy: computeAccuracy(y, oofGroupBlend, threshold),
      auc: computeRocAuc(y, oofGroupBlend),
      logLoss: computeLogLoss(y, oofGroupBlend),
    }),
    [y, oofGroupBlend],
  );

  const predictedTestSurvivors = useMemo(
    () => testBlend.filter((p) => p >= threshold).length,
    [testBlend, threshold],
  );

  const comparisonBarData = useMemo(() => {
    const rows = MODEL_NAMES.map((name) => {
      const strat = artifact.cvMetrics.find(
        (m) => m.split === 'Stratified 5-fold' && m.model === name,
      );
      const grp = artifact.cvMetrics.find(
        (m) => m.split === 'Connected-group 5-fold' && m.model === name,
      );
      return {
        model: MODEL_SHORT_LABELS[name],
        fullName: MODEL_LABELS[name],
        stratified: Number(((strat?.accuracy ?? 0) * 100).toFixed(2)),
        group: Number(((grp?.accuracy ?? 0) * 100).toFixed(2)),
      };
    });
    rows.push({
      model: 'Blend',
      fullName: 'Weighted Ensemble',
      stratified: Number((stratBlendStats.accuracy * 100).toFixed(2)),
      group: Number((groupBlendStats.accuracy * 100).toFixed(2)),
    });
    return rows;
  }, [artifact, stratBlendStats.accuracy, groupBlendStats.accuracy]);

  const rocSeriesData = useMemo(() => {
    const blendProbs = rocSplit === 'strat' ? oofStratBlend : oofGroupBlend;
    const blendCurve = computeRocCurve(y, blendProbs, 55);
    const curves = rocSplit === 'strat' ? artifact.rocCurvesStrat : artifact.rocCurvesGroup;

    // Sample all curves onto uniform FPR grid for crisp multi-line hover comparison
    const gridCount = 41;
    const interpolate = (pts: { fpr: number; tpr: number }[], targetFpr: number) => {
      for (let i = 1; i < pts.length; i++) {
        if (pts[i].fpr >= targetFpr) {
          const prev = pts[i - 1];
          const curr = pts[i];
          const span = curr.fpr - prev.fpr;
          if (span <= 1e-9) return curr.tpr;
          const t = (targetFpr - prev.fpr) / span;
          return prev.tpr + t * (curr.tpr - prev.tpr);
        }
      }
      return 1;
    };

    const rows: Record<string, number>[] = [];
    for (let i = 0; i < gridCount; i++) {
      const fpr = Number((i / (gridCount - 1)).toFixed(3));
      const row: Record<string, number> = { fpr };
      row.Blend = Number(interpolate(blendCurve, fpr).toFixed(4));
      for (const name of MODEL_NAMES) {
        row[name] = Number(interpolate(curves[name], fpr).toFixed(4));
      }
      rows.push(row);
    }
    return rows;
  }, [artifact, y, oofStratBlend, oofGroupBlend, rocSplit]);

  const tableRows = useMemo(() => {
    const combined = MODEL_NAMES.flatMap((name) => {
      const strat = artifact.cvMetrics.find(
        (m) => m.split === 'Stratified 5-fold' && m.model === name,
      )!;
      const grp = artifact.cvMetrics.find(
        (m) => m.split === 'Connected-group 5-fold' && m.model === name,
      )!;
      const refStrat = NOTEBOOK_REFERENCE_RESULTS.find(
        (m) => m.split === 'Stratified 5-fold' && m.model === name,
      );
      const refGrp = NOTEBOOK_REFERENCE_RESULTS.find(
        (m) => m.split === 'Connected-group 5-fold' && m.model === name,
      );
      return [
        {
          split: 'Stratified 5-fold' as const,
          model: MODEL_LABELS[name],
          weight: `${(nw[name] * 100).toFixed(0)}%`,
          accuracy: strat.accuracy,
          rocAuc: strat.rocAuc,
          logLoss: strat.logLoss,
          refAccuracy: refStrat?.accuracy,
          refAuc: refStrat?.rocAuc,
          testSurvivors: strat.predictedSurvivors,
        },
        {
          split: 'Connected-group 5-fold' as const,
          model: MODEL_LABELS[name],
          weight: `${(nw[name] * 100).toFixed(0)}%`,
          accuracy: grp.accuracy,
          rocAuc: grp.rocAuc,
          logLoss: grp.logLoss,
          refAccuracy: refGrp?.accuracy,
          refAuc: refGrp?.rocAuc,
          testSurvivors: undefined,
        },
      ];
    });
    return combined.sort((a, b) => (a.split === b.split ? b.rocAuc - a.rocAuc : a.split.localeCompare(b.split)));
  }, [artifact, nw]);

  const gapPp = (stratBlendStats.accuracy - groupBlendStats.accuracy) * 100;

  return (
    <div className="space-y-8">
      {/* Intro Heading */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between border-b border-border-hairline pb-5">
        <div>
          <p className="text-xs font-medium text-ink-muted mb-1">
            Suhail Solver v6 Replication · {artifact.trainCount} labeled · {artifact.testCount} test · {artifact.connectedGroupCount} family/ticket groups
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink text-balance">
            Cross-Validation &amp; Ensemble Overview
          </h1>
        </div>
        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={() => onNavigate('predictor')}
            className="px-4 py-2 text-xs font-medium text-ink bg-surface border border-border-hairline rounded-md hover:bg-surface-muted transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Test a passenger
          </button>
        </div>
      </div>

      {/* KPI Row — Single elevation flat surface with hairline divider grid */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 border border-border-hairline bg-surface rounded-lg divide-y sm:divide-y-0 sm:divide-x divide-border-hairline">
        <div className="p-5">
          <p className="text-xs font-medium text-ink-muted">Stratified 5-Fold Accuracy</p>
          <p className="mt-2 text-3xl font-semibold tracking-tight text-ink font-mono tabular-nums">
            {(stratBlendStats.accuracy * 100).toFixed(2)}%
          </p>
          <p className="mt-1.5 text-xs text-ink-muted tabular-nums">
            Threshold {threshold.toFixed(2)} · Notebook ref {(NOTEBOOK_REFERENCE_BLEND.accuracyAt050 * 100).toFixed(2)}%
          </p>
        </div>

        <div className="p-5">
          <p className="text-xs font-medium text-ink-muted">Stratified ROC-AUC</p>
          <p className="mt-2 text-3xl font-semibold tracking-tight text-ink font-mono tabular-nums">
            {stratBlendStats.auc.toFixed(4)}
          </p>
          <p className="mt-1.5 text-xs text-ink-muted tabular-nums">
            Log loss {stratBlendStats.logLoss.toFixed(4)} · Ref {NOTEBOOK_REFERENCE_BLEND.rocAuc.toFixed(4)}
          </p>
        </div>

        <div className="p-5">
          <p className="text-xs font-medium text-ink-muted">Connected-Group Accuracy</p>
          <p className="mt-2 text-3xl font-semibold tracking-tight text-ink font-mono tabular-nums">
            {(groupBlendStats.accuracy * 100).toFixed(2)}%
          </p>
          <p className="mt-1.5 text-xs text-ink-muted tabular-nums">
            {gapPp.toFixed(2)} pp below stratified · AUC {groupBlendStats.auc.toFixed(4)}
          </p>
        </div>

        <div className="p-5">
          <p className="text-xs font-medium text-ink-muted">Predicted Test Survivors</p>
          <p className="mt-2 text-3xl font-semibold tracking-tight text-survived font-mono tabular-nums">
            {predictedTestSurvivors}
            <span className="text-base font-normal text-ink-muted"> / {artifact.testCount}</span>
          </p>
          <p className="mt-1.5 text-xs text-ink-muted tabular-nums">
            {((predictedTestSurvivors / Math.max(1, artifact.testCount)) * 100).toFixed(1)}% rate · Train base {(artifact.survivalBaseRate * 100).toFixed(1)}%
          </p>
        </div>
      </section>

      {/* Two-Column Charts */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-stretch">
        {/* Stratified vs Connected-Group Chart */}
        <div className="bg-surface border border-border-hairline rounded-lg p-6 flex flex-col">
          <div className="flex items-start justify-between gap-4 mb-5">
            <div>
              <h2 className="text-base font-semibold text-ink">
                Stratified vs. Connected-Group Accuracy
              </h2>
              <p className="text-xs text-ink-muted mt-1">
                Group folds hold families and shared-ticket passengers together to expose target-encoding lift.
              </p>
            </div>
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonBarData} margin={{ top: 8, right: 8, left: -12, bottom: 0 }} barGap={4}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="model" tick={{ fontSize: 12, fill: '#475569' }} axisLine={{ stroke: '#E2E8F0' }} tickLine={false} />
                <YAxis domain={[70, 90]} tickFormatter={(v) => `${v}%`} tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} />
                <Tooltip
                  cursor={{ fill: '#F1F5F9' }}
                  contentStyle={{ backgroundColor: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: 6, fontSize: 12 }}
                  formatter={(value, name) => [
                    `${Number(value ?? 0).toFixed(2)}%`,
                    name === 'stratified' ? 'Stratified 5-fold' : 'Connected-group 5-fold',
                  ]}
                />
                <Legend
                  wrapperStyle={{ fontSize: 12, paddingTop: 10 }}
                  formatter={(v) => (v === 'stratified' ? 'Stratified 5-fold' : 'Connected-group 5-fold')}
                />
                <Bar dataKey="stratified" fill="#1E3A5F" radius={[3, 3, 0, 0]} maxBarSize={28} />
                <Bar dataKey="group" fill="#0D6E6E" radius={[3, 3, 0, 0]} maxBarSize={28} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* ROC Curves */}
        <div className="bg-surface border border-border-hairline rounded-lg p-6 flex flex-col">
          <div className="flex flex-wrap items-start justify-between gap-3 mb-5">
            <div>
              <h2 className="text-base font-semibold text-ink">ROC Curves (Out-of-Fold)</h2>
              <p className="text-xs text-ink-muted mt-1">
                Discrimination across all five classifiers and the weighted ensemble.
              </p>
            </div>
            <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-md shrink-0">
              <button
                onClick={() => setRocSplit('strat')}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                  rocSplit === 'strat' ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
                }`}
              >
                Stratified
              </button>
              <button
                onClick={() => setRocSplit('group')}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                  rocSplit === 'group' ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
                }`}
              >
                Group split
              </button>
            </div>
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocSeriesData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -2, fontSize: 11, fill: '#64748B' }}
                />
                <YAxis
                  domain={[0, 1]}
                  tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: 6, fontSize: 12 }}
                  labelFormatter={(v) => `FPR: ${(Number(v) * 100).toFixed(1)}%`}
                  formatter={(v, name) => [
                    `${(Number(v ?? 0) * 100).toFixed(1)}%`,
                    name === 'Blend' ? 'Ensemble Blend' : MODEL_LABELS[String(name) as ModelName] ?? String(name ?? ''),
                  ]}
                />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#CBD5E1" strokeDasharray="4 4" />
                <Line type="monotone" dataKey="Blend" stroke="#0F172A" strokeWidth={2.5} dot={false} />
                {MODEL_NAMES.map((name) => (
                  <Line
                    key={name}
                    type="monotone"
                    dataKey={name}
                    stroke={MODEL_COLORS[name]}
                    strokeWidth={1.4}
                    strokeOpacity={0.78}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Validation Results Table */}
      <section className="bg-surface border border-border-hairline rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-border-hairline flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-ink">Model Validation Summary</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Computed live from out-of-fold probabilities in {artifact.datasetSource} · Run time {(artifact.durationMs / 1000).toFixed(1)}s.
            </p>
          </div>
          <label className="flex items-center gap-2 text-xs text-ink-secondary cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showNotebookRef}
              onChange={(e) => setShowNotebookRef(e.target.checked)}
              className="rounded border-border-hairline accent-accent"
            />
            Show Suhail Solver v6 Python reference
          </label>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="border-b border-border-hairline bg-canvas text-left text-xs font-medium text-ink-muted">
                <th className="py-3 px-6 whitespace-nowrap">Validation Split</th>
                <th className="py-3 px-4 whitespace-nowrap">Classifier</th>
                <th className="py-3 px-4 text-right whitespace-nowrap">Blend Wt</th>
                <th className="py-3 px-4 text-right whitespace-nowrap">Accuracy</th>
                <th className="py-3 px-4 text-right whitespace-nowrap">ROC-AUC</th>
                <th className="py-3 px-4 text-right whitespace-nowrap">Log Loss</th>
                {showNotebookRef && (
                  <>
                    <th className="py-3 px-4 text-right whitespace-nowrap">Notebook Acc</th>
                    <th className="py-3 px-4 text-right whitespace-nowrap">Notebook AUC</th>
                  </>
                )}
                <th className="py-3 px-6 text-right whitespace-nowrap">Test Survivors</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-hairline">
              {tableRows.map((row, idx) => (
                <tr key={`${row.split}-${row.model}-${idx}`} className="hover:bg-canvas/70 transition-colors">
                  <td className="py-2.5 px-6 text-xs text-ink-secondary whitespace-nowrap">{row.split}</td>
                  <td className="py-2.5 px-4 font-medium text-ink whitespace-nowrap">{row.model}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-xs text-ink-muted">{row.weight}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-ink">{(row.accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-ink">{row.rocAuc.toFixed(4)}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-ink-secondary">{row.logLoss.toFixed(4)}</td>
                  {showNotebookRef && (
                    <>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-ink-muted">
                        {row.refAccuracy ? `${(row.refAccuracy * 100).toFixed(2)}%` : '—'}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-ink-muted">
                        {row.refAuc ? row.refAuc.toFixed(4) : '—'}
                      </td>
                    </>
                  )}
                  <td className="py-2.5 px-6 text-right font-mono tabular-nums text-ink-secondary">
                    {row.testSurvivors !== undefined ? row.testSurvivors : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
