import { useMemo, useState } from 'react';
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
import { normalizeWeights } from '../ml/metrics.ts';
import { predictSinglePassenger } from '../ml/pipeline.ts';
import {
  MODEL_COLORS,
  MODEL_LABELS,
  MODEL_NAMES,
  type ModelArtifact,
  type ModelName,
  type RawPassenger,
} from '../ml/types.ts';

interface PredictorViewProps {
  artifact: ModelArtifact;
  blendWeights: Record<ModelName, number>;
  threshold: number;
}

interface PresetPassenger {
  label: string;
  caption: string;
  data: RawPassenger;
}

const PRESETS: PresetPassenger[] = [
  {
    label: '1st-Class Woman',
    caption: 'Cherbourg · Cabin C85',
    data: {
      PassengerId: 9001,
      Pclass: 1,
      Name: 'Cumings, Mrs. John Bradley (Florence Briggs Thayer)',
      Sex: 'female',
      Age: 38,
      SibSp: 1,
      Parch: 0,
      Ticket: 'PC 17599',
      Fare: 71.28,
      Cabin: 'C85',
      Embarked: 'C',
    },
  },
  {
    label: '3rd-Class Man',
    caption: 'Southampton · Solo',
    data: {
      PassengerId: 9002,
      Pclass: 3,
      Name: 'Braund, Mr. Owen Harris',
      Sex: 'male',
      Age: 22,
      SibSp: 1,
      Parch: 0,
      Ticket: 'A/5 21171',
      Fare: 7.25,
      Cabin: '',
      Embarked: 'S',
    },
  },
  {
    label: '2nd-Class Child',
    caption: 'Master · Small family',
    data: {
      PassengerId: 9003,
      Pclass: 2,
      Name: 'Caldwell, Master. Alden Gates',
      Sex: 'male',
      Age: 1,
      SibSp: 0,
      Parch: 2,
      Ticket: '248738',
      Fare: 29.0,
      Cabin: '',
      Embarked: 'S',
    },
  },
  {
    label: '3rd-Class Large Family',
    caption: 'Southampton · SibSp 4, Parch 2',
    data: {
      PassengerId: 9004,
      Pclass: 3,
      Name: 'Andersson, Miss. Sigrid Elisabeth',
      Sex: 'female',
      Age: 11,
      SibSp: 4,
      Parch: 2,
      Ticket: '347082',
      Fare: 31.275,
      Cabin: '',
      Embarked: 'S',
    },
  },
  {
    label: '1st-Class Man',
    caption: 'Solo · Cabin E46',
    data: {
      PassengerId: 9005,
      Pclass: 1,
      Name: 'McCarthy, Mr. Timothy J',
      Sex: 'male',
      Age: 54,
      SibSp: 0,
      Parch: 0,
      Ticket: '17463',
      Fare: 51.86,
      Cabin: 'E46',
      Embarked: 'S',
    },
  },
];

export function PredictorView({ artifact, blendWeights, threshold }: PredictorViewProps) {
  const [name, setName] = useState('Cumings, Mrs. John Bradley');
  const [pclass, setPclass] = useState<number>(1);
  const [sex, setSex] = useState<'male' | 'female'>('female');
  const [ageStr, setAgeStr] = useState('38');
  const [sibSp, setSibSp] = useState(1);
  const [parch, setParch] = useState(0);
  const [fareStr, setFareStr] = useState('71.28');
  const [cabin, setCabin] = useState('C85');
  const [ticket, setTicket] = useState('PC 17599');
  const [embarked, setEmbarked] = useState('C');

  const applyPreset = (p: RawPassenger) => {
    setName(p.Name);
    setPclass(p.Pclass);
    setSex(p.Sex);
    setAgeStr(p.Age !== null ? String(p.Age) : '');
    setSibSp(p.SibSp);
    setParch(p.Parch);
    setFareStr(p.Fare !== null ? String(p.Fare) : '');
    setCabin(p.Cabin);
    setTicket(p.Ticket);
    setEmbarked(p.Embarked || 'S');
  };

  const rawInput: RawPassenger = useMemo(
    () => ({
      PassengerId: 9999,
      Pclass: pclass,
      Name: name.trim() || `Passenger, ${sex === 'female' ? 'Miss.' : 'Mr.'} Unknown`,
      Sex: sex,
      Age: ageStr.trim() === '' ? null : Math.max(0, Math.min(90, Number(ageStr) || 0)),
      SibSp: Math.max(0, Math.min(10, sibSp)),
      Parch: Math.max(0, Math.min(10, parch)),
      Ticket: ticket.trim() || 'NEW',
      Fare: fareStr.trim() === '' ? null : Math.max(0, Number(fareStr) || 0),
      Cabin: cabin.trim().toUpperCase(),
      Embarked: embarked,
    }),
    [name, pclass, sex, ageStr, sibSp, parch, ticket, fareStr, cabin, embarked],
  );

  const result = useMemo(
    () => predictSinglePassenger(rawInput, artifact.fittedBundle),
    [rawInput, artifact.fittedBundle],
  );

  const nw = useMemo(() => normalizeWeights(blendWeights), [blendWeights]);
  const ensembleProb = useMemo(() => {
    return MODEL_NAMES.reduce((sum, m) => sum + nw[m] * result.probabilities[m], 0);
  }, [result.probabilities, nw]);

  const verdictSurvived = ensembleProb >= threshold;

  const contribData = useMemo(
    () =>
      [...result.contributions].map((c) => ({
        name: c.feature,
        valueLabel: c.valueLabel,
        impact: Number(c.impact.toFixed(3)),
      })),
    [result.contributions],
  );

  return (
    <div className="space-y-8">
      <div className="border-b border-border-hairline pb-5">
        <p className="text-xs font-medium text-ink-muted mb-1">
          Real-time inference across all 5 full-data models · Fold-consistent feature engineering
        </p>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          Live Passenger Survival Predictor
        </h1>
      </div>

      {/* Quick Presets */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-ink-muted mr-1">Load example:</span>
        {PRESETS.map((preset) => (
          <button
            key={preset.label}
            onClick={() => applyPreset(preset.data)}
            className="px-3 py-1.5 text-xs font-medium text-ink bg-surface border border-border-hairline rounded-md hover:bg-surface-muted transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {preset.label}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Form */}
        <section className="xl:col-span-5 bg-surface border border-border-hairline rounded-lg p-6 space-y-5">
          <h2 className="text-base font-semibold text-ink">Passenger Profile</h2>

          <div className="space-y-4">
            <div>
              <label htmlFor="pred-name" className="block text-xs font-medium text-ink-secondary mb-1.5">
                Full name (Surname, Title. Given)
              </label>
              <input
                id="pred-name"
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-canvas border border-border-hairline rounded-md text-ink"
              />
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <span className="block text-xs font-medium text-ink-secondary mb-1.5">Ticket class</span>
                <div className="grid grid-cols-3 gap-1 p-1 bg-surface-muted rounded-md">
                  {[1, 2, 3].map((cls) => (
                    <button
                      key={cls}
                      type="button"
                      onClick={() => setPclass(cls)}
                      className={`py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                        pclass === cls ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
                      }`}
                    >
                      {cls === 1 ? '1st' : cls === 2 ? '2nd' : '3rd'}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <span className="block text-xs font-medium text-ink-secondary mb-1.5">Sex</span>
                <div className="grid grid-cols-2 gap-1 p-1 bg-surface-muted rounded-md">
                  {(['female', 'male'] as const).map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => setSex(s)}
                      className={`py-1.5 text-xs font-medium rounded transition-colors capitalize cursor-pointer ${
                        sex === s ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
                      }`}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label htmlFor="pred-age" className="block text-xs font-medium text-ink-secondary mb-1.5">
                  Age (blank to impute)
                </label>
                <input
                  id="pred-age"
                  type="number"
                  min={0}
                  max={90}
                  step={0.5}
                  value={ageStr}
                  placeholder="Impute median"
                  onChange={(e) => setAgeStr(e.target.value)}
                  className="w-full px-3 py-2 text-sm bg-canvas border border-border-hairline rounded-md text-ink font-mono tabular-nums"
                />
              </div>

              <div>
                <label htmlFor="pred-fare" className="block text-xs font-medium text-ink-secondary mb-1.5">
                  Fare (£)
                </label>
                <input
                  id="pred-fare"
                  type="number"
                  min={0}
                  max={600}
                  step={0.5}
                  value={fareStr}
                  onChange={(e) => setFareStr(e.target.value)}
                  className="w-full px-3 py-2 text-sm bg-canvas border border-border-hairline rounded-md text-ink font-mono tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label htmlFor="pred-sibsp" className="block text-xs font-medium text-ink-secondary mb-1.5">
                  Siblings / spouses aboard
                </label>
                <input
                  id="pred-sibsp"
                  type="number"
                  min={0}
                  max={8}
                  value={sibSp}
                  onChange={(e) => setSibSp(Number(e.target.value))}
                  className="w-full px-3 py-2 text-sm bg-canvas border border-border-hairline rounded-md text-ink font-mono tabular-nums"
                />
              </div>

              <div>
                <label htmlFor="pred-parch" className="block text-xs font-medium text-ink-secondary mb-1.5">
                  Parents / children aboard
                </label>
                <input
                  id="pred-parch"
                  type="number"
                  min={0}
                  max={8}
                  value={parch}
                  onChange={(e) => setParch(Number(e.target.value))}
                  className="w-full px-3 py-2 text-sm bg-canvas border border-border-hairline rounded-md text-ink font-mono tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3">
              <div>
                <label htmlFor="pred-cabin" className="block text-xs font-medium text-ink-secondary mb-1.5">
                  Cabin
                </label>
                <input
                  id="pred-cabin"
                  type="text"
                  value={cabin}
                  placeholder="Optional"
                  onChange={(e) => setCabin(e.target.value)}
                  className="w-full px-3 py-2 text-sm bg-canvas border border-border-hairline rounded-md text-ink font-mono"
                />
              </div>
              <div>
                <label htmlFor="pred-ticket" className="block text-xs font-medium text-ink-secondary mb-1.5">
                  Ticket ID
                </label>
                <input
                  id="pred-ticket"
                  type="text"
                  value={ticket}
                  onChange={(e) => setTicket(e.target.value)}
                  className="w-full px-3 py-2 text-sm bg-canvas border border-border-hairline rounded-md text-ink font-mono"
                />
              </div>
              <div>
                <label htmlFor="pred-embarked" className="block text-xs font-medium text-ink-secondary mb-1.5">
                  Embarked
                </label>
                <select
                  id="pred-embarked"
                  value={embarked}
                  onChange={(e) => setEmbarked(e.target.value)}
                  className="w-full px-3 py-2 text-sm bg-canvas border border-border-hairline rounded-md text-ink"
                >
                  <option value="S">S · Southampton</option>
                  <option value="C">C · Cherbourg</option>
                  <option value="Q">Q · Queenstown</option>
                </select>
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-border-hairline grid grid-cols-2 gap-x-4 gap-y-2 text-xs text-ink-muted">
            <div>
              Title: <span className="font-medium text-ink">{result.engineered.Title}</span>
            </div>
            <div>
              Deck: <span className="font-medium text-ink">{result.engineered.Deck === 'U' ? 'Unknown' : result.engineered.Deck}</span>
            </div>
            <div>
              Family: <span className="font-medium text-ink">{result.engineered.FamilySize} ({result.engineered.FamilyType})</span>
            </div>
            <div>
              Age used: <span className="font-mono tabular-nums font-medium text-ink">{result.engineered.AgeFilled.toFixed(1)} yrs</span>
            </div>
            <div>
              Ticket group: <span className="font-mono tabular-nums font-medium text-ink">{result.engineered.TicketGroupSize} aboard</span>
            </div>
            <div>
              Fare / member: <span className="font-mono tabular-nums font-medium text-ink">£{result.engineered.FarePerTicketMember.toFixed(2)}</span>
            </div>
          </div>
        </section>

        {/* Results & Breakdown */}
        <div className="xl:col-span-7 space-y-6">
          {/* Ensemble Verdict */}
          <section className="bg-surface border border-border-hairline rounded-lg p-6">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-5 border-b border-border-hairline">
              <div>
                <p className="text-xs font-medium text-ink-muted">
                  Weighted Ensemble Verdict · Threshold {threshold.toFixed(2)}
                </p>
                <p
                  className={`mt-1 text-2xl font-semibold tracking-tight ${
                    verdictSurvived ? 'text-survived' : 'text-perished'
                  }`}
                >
                  {verdictSurvived ? 'Predicted to Survive' : 'Predicted Not to Survive'}
                </p>
              </div>
              <div className="sm:text-right">
                <p className="text-xs text-ink-muted">Survival probability</p>
                <p
                  className={`text-4xl font-semibold font-mono tabular-nums tracking-tight ${
                    verdictSurvived ? 'text-survived' : 'text-perished'
                  }`}
                >
                  {(ensembleProb * 100).toFixed(1)}%
                </p>
              </div>
            </div>

            <div className="mt-5 space-y-3">
              {MODEL_NAMES.map((m) => {
                const prob = result.probabilities[m];
                const pct = prob * 100;
                return (
                  <div key={m} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-ink">
                        {MODEL_LABELS[m]}
                        <span className="ml-2 text-ink-muted font-normal">
                          weight {(nw[m] * 100).toFixed(0)}%
                        </span>
                      </span>
                      <span className="font-mono tabular-nums font-medium text-ink">
                        {pct.toFixed(1)}% · {prob >= threshold ? 'Survive' : 'Perish'}
                      </span>
                    </div>
                    <div className="h-2 bg-surface-muted rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-150"
                        style={{ width: `${Math.max(2, pct)}%`, backgroundColor: MODEL_COLORS[m] }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Feature Impact Chart */}
          <section className="bg-surface border border-border-hairline rounded-lg p-6">
            <div className="mb-4">
              <h2 className="text-base font-semibold text-ink">Feature Attribution (Log-Odds Impact)</h2>
              <p className="text-xs text-ink-muted mt-0.5">
                How this passenger&apos;s engineered attributes shift survival odds in the fitted Logistic Regression model. Positive values favor survival.
              </p>
            </div>
            <div className="h-[290px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={contribData} layout="vertical" margin={{ top: 4, right: 20, left: 28, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                  <XAxis type="number" tick={{ fontSize: 11, fill: '#64748B' }} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={126}
                    tick={{ fontSize: 11, fill: '#334155' }}
                  />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: 6, fontSize: 12 }}
                    formatter={(value, _name, props) => [
                      `${Number(value ?? 0) >= 0 ? '+' : ''}${Number(value ?? 0).toFixed(3)} log-odds`,
                      String((props?.payload as { valueLabel?: string } | undefined)?.valueLabel ?? ''),
                    ]}
                  />
                  <ReferenceLine x={0} stroke="#64748B" />
                  <Bar dataKey="impact" radius={[0, 3, 3, 0]} maxBarSize={20}>
                    {contribData.map((entry, idx) => (
                      <Cell key={idx} fill={entry.impact >= 0 ? '#0D6E6E' : '#9F1239'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
