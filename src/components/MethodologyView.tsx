import { useState, type ChangeEvent } from 'react';
import { Play, Upload } from 'lucide-react';
import { parseTitanicCsv } from '../ml/csv.ts';
import type { ModelArtifact, ModelConfig, RawPassenger } from '../ml/types.ts';

interface MethodologyViewProps {
  artifact: ModelArtifact;
  config: ModelConfig;
  setConfig: (c: ModelConfig) => void;
  isTraining: boolean;
  onRetrain: (customTrain?: RawPassenger[], customTest?: RawPassenger[], sourceLabel?: string) => void;
}

export function MethodologyView({
  artifact,
  config,
  setConfig,
  isTraining,
  onRetrain,
}: MethodologyViewProps) {
  const [uploadTrain, setUploadTrain] = useState<RawPassenger[] | null>(null);
  const [uploadTest, setUploadTest] = useState<RawPassenger[] | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadNames, setUploadNames] = useState<{ train?: string; test?: string }>({});

  const handleFile = async (e: ChangeEvent<HTMLInputElement>, kind: 'train' | 'test') => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    try {
      const text = await file.text();
      const parsed = parseTitanicCsv(text, kind === 'train');
      if (kind === 'train') setUploadTrain(parsed);
      else setUploadTest(parsed);
      setUploadNames((prev) => ({ ...prev, [kind]: `${file.name} (${parsed.length} rows)` }));
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to parse CSV file.');
    }
  };

  return (
    <div className="space-y-8">
      <div className="border-b border-border-hairline pb-5">
        <p className="text-xs font-medium text-ink-muted mb-1">
          Reproducible modeling pipeline adapted from titanic-survival-prediction-suhail-solver-v6.ipynb
        </p>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          Methodology, Tuning &amp; Custom Data
        </h1>
      </div>

      {/* Pipeline Steps */}
      <section className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 border border-border-hairline bg-surface rounded-lg divide-y md:divide-y-0 md:divide-x divide-border-hairline">
        {[
          {
            title: '01. Manifest Features',
            body: 'Extracts titles, surnames, cabin deck, ticket prefix, family type, and fare-per-ticket-member across all 1,309 passengers without reading survival labels.',
          },
          {
            title: '02. Fold-Local Imputation',
            body: 'Estimates hierarchical Age medians (Title × Class × Sex → Title × Sex → Class × Sex → Global) strictly inside each training fold.',
          },
          {
            title: '03. LOO Target Encoding',
            body: 'Computes smoothed Ticket (α=2.5) and Surname (α=5.0) survival rates from training-fold labels only, using leave-one-out on training rows.',
          },
          {
            title: '04. Dual Validation',
            body: 'Compares 5-fold stratified splits against a stricter Union-Find connected-group split keeping relatives and shared tickets on one side.',
          },
        ].map((step) => (
          <div key={step.title} className="p-5 space-y-2">
            <h2 className="text-sm font-semibold text-ink">{step.title}</h2>
            <p className="text-xs leading-relaxed text-ink-secondary">{step.body}</p>
          </div>
        ))}
      </section>

      {/* Hyperparameter Lab */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <section className="xl:col-span-7 bg-surface border border-border-hairline rounded-lg p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-ink">Pipeline Hyperparameters</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Adjust regularization or ensemble depth, then re-run full 2 × 5-fold cross-validation in a background Web Worker.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
            <label className="space-y-1.5 block">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-ink">Random seed</span>
                <span className="font-mono tabular-nums text-ink-secondary">{config.seed}</span>
              </div>
              <input
                type="number"
                value={config.seed}
                onChange={(e) => setConfig({ ...config, seed: Number(e.target.value) || 42 })}
                className="w-full px-3 py-1.5 text-sm bg-canvas border border-border-hairline rounded-md font-mono tabular-nums text-ink"
              />
            </label>

            <label className="space-y-1.5 block">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-ink">Logistic Regression C</span>
                <span className="font-mono tabular-nums text-ink-secondary">{config.lrC.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={3.0}
                step={0.1}
                value={config.lrC}
                onChange={(e) => setConfig({ ...config, lrC: Number(e.target.value) })}
                className="w-full accent-accent"
              />
            </label>

            <label className="space-y-1.5 block">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-ink">Ticket smoothing (α)</span>
                <span className="font-mono tabular-nums text-ink-secondary">{config.ticketAlpha.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={12}
                step={0.5}
                value={config.ticketAlpha}
                onChange={(e) => setConfig({ ...config, ticketAlpha: Number(e.target.value) })}
                className="w-full accent-accent"
              />
            </label>

            <label className="space-y-1.5 block">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-ink">Surname smoothing (α)</span>
                <span className="font-mono tabular-nums text-ink-secondary">{config.surnameAlpha.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={1}
                max={16}
                step={0.5}
                value={config.surnameAlpha}
                onChange={(e) => setConfig({ ...config, surnameAlpha: Number(e.target.value) })}
                className="w-full accent-accent"
              />
            </label>

            <label className="space-y-1.5 block">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-ink">Gradient Boosting trees</span>
                <span className="font-mono tabular-nums text-ink-secondary">{config.gbEstimators}</span>
              </div>
              <input
                type="range"
                min={40}
                max={200}
                step={10}
                value={config.gbEstimators}
                onChange={(e) => setConfig({ ...config, gbEstimators: Number(e.target.value) })}
                className="w-full accent-accent"
              />
            </label>

            <label className="space-y-1.5 block">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-ink">XGBoost trees</span>
                <span className="font-mono tabular-nums text-ink-secondary">{config.xgbEstimators}</span>
              </div>
              <input
                type="range"
                min={40}
                max={220}
                step={10}
                value={config.xgbEstimators}
                onChange={(e) => setConfig({ ...config, xgbEstimators: Number(e.target.value) })}
                className="w-full accent-accent"
              />
            </label>

            <label className="space-y-1.5 block">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-ink">Random Forest trees</span>
                <span className="font-mono tabular-nums text-ink-secondary">{config.rfTrees}</span>
              </div>
              <input
                type="range"
                min={25}
                max={140}
                step={5}
                value={config.rfTrees}
                onChange={(e) => setConfig({ ...config, rfTrees: Number(e.target.value) })}
                className="w-full accent-accent"
              />
            </label>

            <label className="space-y-1.5 block">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-ink">Extra Trees count</span>
                <span className="font-mono tabular-nums text-ink-secondary">{config.etTrees}</span>
              </div>
              <input
                type="range"
                min={25}
                max={140}
                step={5}
                value={config.etTrees}
                onChange={(e) => setConfig({ ...config, etTrees: Number(e.target.value) })}
                className="w-full accent-accent"
              />
            </label>
          </div>

          <div className="pt-4 border-t border-border-hairline flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs text-ink-muted tabular-nums">
              Last fit: {(artifact.durationMs / 1000).toFixed(1)}s · {artifact.connectedGroupCount} groups (largest {artifact.largestGroupSize} passengers)
            </p>
            <button
              onClick={() => onRetrain()}
              disabled={isTraining}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-accent rounded-md hover:bg-accent-hover disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              {isTraining ? 'Training...' : 'Re-run full validation'}
            </button>
          </div>
        </section>

        {/* Custom CSV Upload */}
        <section className="xl:col-span-5 bg-surface border border-border-hairline rounded-lg p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-ink">Upload Custom Kaggle CSVs</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Supply your own train.csv (with Survived) and test.csv to train and score entirely in your browser.
            </p>
          </div>

          <div className="space-y-4">
            <label className="block border border-dashed border-border-hairline rounded-md p-4 hover:bg-canvas transition-colors cursor-pointer">
              <div className="flex items-center gap-3">
                <Upload className="w-4 h-4 text-ink-muted shrink-0" />
                <div>
                  <p className="text-xs font-medium text-ink">Select train.csv</p>
                  <p className="text-[11px] text-ink-muted">{uploadNames.train ?? 'Default bundled 891-row manifest'}</p>
                </div>
              </div>
              <input type="file" accept=".csv,text/csv" onChange={(e) => handleFile(e, 'train')} className="sr-only" />
            </label>

            <label className="block border border-dashed border-border-hairline rounded-md p-4 hover:bg-canvas transition-colors cursor-pointer">
              <div className="flex items-center gap-3">
                <Upload className="w-4 h-4 text-ink-muted shrink-0" />
                <div>
                  <p className="text-xs font-medium text-ink">Select test.csv</p>
                  <p className="text-[11px] text-ink-muted">{uploadNames.test ?? 'Default bundled 418-row manifest'}</p>
                </div>
              </div>
              <input type="file" accept=".csv,text/csv" onChange={(e) => handleFile(e, 'test')} className="sr-only" />
            </label>
          </div>

          {uploadError && (
            <p className="text-xs text-perished bg-perished-soft border border-perished/20 rounded-md px-3 py-2">
              {uploadError}
            </p>
          )}

          <button
            onClick={() => {
              if (uploadTrain && uploadTest) {
                onRetrain(
                  uploadTrain,
                  uploadTest,
                  `Uploaded CSV (${uploadTrain.length} train · ${uploadTest.length} test)`,
                );
              }
            }}
            disabled={!uploadTrain || !uploadTest || isTraining}
            className="w-full py-2 px-4 text-xs font-medium text-ink bg-surface-muted border border-border-hairline rounded-md hover:bg-border-hairline/60 disabled:opacity-45 transition-colors cursor-pointer"
          >
            Train on uploaded dataset
          </button>

          <p className="text-xs text-ink-muted leading-relaxed">
            Validation scores are honest local estimates rather than guaranteed leaderboard scores. Connected-group folds intentionally prevent shared families and tickets from leaking across splits.
          </p>
        </section>
      </div>
    </div>
  );
}
