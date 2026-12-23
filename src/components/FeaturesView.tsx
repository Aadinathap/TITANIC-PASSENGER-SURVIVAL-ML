import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ModelArtifact } from '../ml/types.ts';

interface FeaturesViewProps {
  artifact: ModelArtifact;
}

const EDA_TABS = [
  { id: 'pclassSex', label: 'Class & Sex' },
  { id: 'title', label: 'Title' },
  { id: 'familyType', label: 'Family Size' },
  { id: 'deck', label: 'Cabin Deck' },
  { id: 'ageBand', label: 'Age Band' },
  { id: 'fareBand', label: 'Fare Quintile' },
  { id: 'embarked', label: 'Embarked' },
] as const;

type EdaKey = (typeof EDA_TABS)[number]['id'];

export function FeaturesView({ artifact }: FeaturesViewProps) {
  const [impMode, setImpMode] = useState<'trees' | 'lr'>('trees');
  const [edaKey, setEdaKey] = useState<EdaKey>('pclassSex');

  const edaData = artifact.edaBreakdowns[edaKey].map((d) => ({
    ...d,
    pct: Number((d.rate * 100).toFixed(1)),
  }));

  const groupColors: Record<string, string> = {
    'Target Encoding': '#B45309',
    Interaction: '#1E3A5F',
    Manifest: '#0D6E6E',
    'Cabin & Ticket': '#475569',
    Demographic: '#6366F1',
  };

  return (
    <div className="space-y-8">
      <div className="border-b border-border-hairline pb-5">
        <p className="text-xs font-medium text-ink-muted mb-1">
          Engineered feature attributions &amp; empirical survival rates computed on {artifact.trainCount} training rows
        </p>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          Feature Engineering &amp; Manifest Signals
        </h1>
      </div>

      {/* Feature Importances vs LR Weights */}
      <section className="bg-surface border border-border-hairline rounded-lg p-6">
        <div className="flex flex-wrap items-start justify-between gap-4 mb-5">
          <div>
            <h2 className="text-base font-semibold text-ink">
              {impMode === 'trees' ? 'Blended Tree Feature Importance' : 'Logistic Regression Signed Weights'}
            </h2>
            <p className="text-xs text-ink-muted mt-0.5">
              {impMode === 'trees'
                ? 'Aggregated split gain across Gradient Boosting, XGBoost, Random Forest, and Extra Trees.'
                : 'Standardized log-odds coefficients showing direction of survival influence.'}
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-md shrink-0">
            <button
              onClick={() => setImpMode('trees')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                impMode === 'trees' ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
              }`}
            >
              Tree gain
            </button>
            <button
              onClick={() => setImpMode('lr')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                impMode === 'lr' ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
              }`}
            >
              LR coefficients
            </button>
          </div>
        </div>

        <div className="h-[460px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            {impMode === 'trees' ? (
              <BarChart
                data={artifact.featureImportances}
                layout="vertical"
                margin={{ top: 4, right: 24, left: 48, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis
                  type="number"
                  tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                />
                <YAxis type="category" dataKey="feature" width={140} tick={{ fontSize: 11, fill: '#334155' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: 6, fontSize: 12 }}
                  formatter={(v, _n, props) => [
                    `${(Number(v ?? 0) * 100).toFixed(2)}% relative gain`,
                    String((props?.payload as { group?: string } | undefined)?.group ?? ''),
                  ]}
                />
                <Bar dataKey="importance" radius={[0, 3, 3, 0]} maxBarSize={18}>
                  {artifact.featureImportances.map((entry, idx) => (
                    <Cell key={idx} fill={groupColors[entry.group] ?? '#1E3A5F'} />
                  ))}
                </Bar>
              </BarChart>
            ) : (
              <BarChart
                data={artifact.lrCoefficients}
                layout="vertical"
                margin={{ top: 4, right: 24, left: 60, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#64748B' }} />
                <YAxis type="category" dataKey="feature" width={160} tick={{ fontSize: 11, fill: '#334155' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: 6, fontSize: 12 }}
                  formatter={(v) => [
                    `${Number(v ?? 0) >= 0 ? '+' : ''}${Number(v ?? 0).toFixed(4)}`,
                    'Standardized weight',
                  ]}
                />
                <ReferenceLine x={0} stroke="#64748B" />
                <Bar dataKey="weight" radius={[0, 3, 3, 0]} maxBarSize={18}>
                  {artifact.lrCoefficients.map((entry, idx) => (
                    <Cell key={idx} fill={entry.weight >= 0 ? '#0D6E6E' : '#9F1239'} />
                  ))}
                </Bar>
              </BarChart>
            )}
          </ResponsiveContainer>
        </div>

        <div className="mt-4 pt-4 border-t border-border-hairline flex flex-wrap gap-x-5 gap-y-2 text-xs text-ink-muted">
          {Object.entries(groupColors).map(([g, col]) => (
            <span key={g} className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-xs" style={{ backgroundColor: col }} />
              {g}
            </span>
          ))}
        </div>
      </section>

      {/* Empirical Survival Rates */}
      <section className="bg-surface border border-border-hairline rounded-lg p-6">
        <div className="flex flex-col gap-3 mb-5">
          <div>
            <h2 className="text-base font-semibold text-ink">Observed Survival Rate by Feature Group</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Computed directly from the {artifact.trainCount} labeled passengers in train.csv. Baseline survival rate: {(artifact.survivalBaseRate * 100).toFixed(1)}%.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-md w-fit">
            {EDA_TABS.map((tab) => (
              <button
                key={tab.id}
                onClick={() => setEdaKey(tab.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                  edaKey === tab.id ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
          <div className="xl:col-span-7 h-[290px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={edaData} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#475569' }} axisLine={{ stroke: '#E2E8F0' }} tickLine={false} />
                <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: 6, fontSize: 12 }}
                  formatter={(v, _n, props) => {
                    const p = props?.payload as { survived?: number; total?: number } | undefined;
                    return [
                      `${Number(v ?? 0).toFixed(1)}% (${p?.survived ?? 0} / ${p?.total ?? 0})`,
                      'Survival rate',
                    ];
                  }}
                />
                <ReferenceLine y={artifact.survivalBaseRate * 100} stroke="#64748B" strokeDasharray="4 4" />
                <Bar dataKey="pct" fill="#1E3A5F" radius={[3, 3, 0, 0]} maxBarSize={42} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="xl:col-span-5 overflow-x-auto">
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr className="border-b border-border-hairline text-ink-muted text-left">
                  <th className="py-2 pr-3 font-medium">Group</th>
                  <th className="py-2 px-3 text-right font-medium">Count</th>
                  <th className="py-2 px-3 text-right font-medium">Survived</th>
                  <th className="py-2 pl-3 text-right font-medium">Rate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-hairline">
                {edaData.map((row) => (
                  <tr key={row.label}>
                    <td className="py-2 pr-3 font-medium text-ink">{row.label}</td>
                    <td className="py-2 px-3 text-right font-mono tabular-nums text-ink-secondary">{row.total}</td>
                    <td className="py-2 px-3 text-right font-mono tabular-nums text-ink-secondary">{row.survived}</td>
                    <td className="py-2 pl-3 text-right font-mono tabular-nums font-medium text-ink">{row.pct.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
