import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  BookOpen,
  Download,
  Layers,
  Menu,
  SlidersHorizontal,
  UserCheck,
  Users,
  X,
} from 'lucide-react';
import defaultArtifactRaw from './data/defaultArtifact.json';
import { EnsembleView } from './components/EnsembleView.tsx';
import { FeaturesView } from './components/FeaturesView.tsx';
import { ManifestView } from './components/ManifestView.tsx';
import { MethodologyView } from './components/MethodologyView.tsx';
import { OverviewView } from './components/OverviewView.tsx';
import { PredictorView } from './components/PredictorView.tsx';
import { buildSubmissionCsv, downloadTextFile } from './ml/csv.ts';
import { blendProbabilities } from './ml/metrics.ts';
import {
  DEFAULT_BLEND_WEIGHTS,
  DEFAULT_MODEL_CONFIG,
  type ModelArtifact,
  type ModelConfig,
  type ModelName,
  type RawPassenger,
} from './ml/types.ts';

type TabId = 'overview' | 'ensemble' | 'predictor' | 'manifest' | 'features' | 'methodology';

const NAV_ITEMS: { id: TabId; label: string; icon: typeof BarChart3 }[] = [
  { id: 'overview', label: 'Overview', icon: BarChart3 },
  { id: 'ensemble', label: 'Ensemble & Exports', icon: SlidersHorizontal },
  { id: 'predictor', label: 'Live Predictor', icon: UserCheck },
  { id: 'manifest', label: 'Passenger Manifest', icon: Users },
  { id: 'features', label: 'Feature Analysis', icon: Layers },
  { id: 'methodology', label: 'Methodology', icon: BookOpen },
];

const INITIAL_ARTIFACT = defaultArtifactRaw as unknown as ModelArtifact;

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [artifact, setArtifact] = useState<ModelArtifact>(INITIAL_ARTIFACT);
  const [blendWeights, setBlendWeights] = useState<Record<ModelName, number>>({
    ...DEFAULT_BLEND_WEIGHTS,
  });
  const [threshold, setThreshold] = useState<number>(0.5);
  const [config, setConfig] = useState<ModelConfig>({ ...DEFAULT_MODEL_CONFIG });

  const [isTraining, setIsTraining] = useState(false);
  const [trainPhase, setTrainPhase] = useState<string>('');
  const [trainProgress, setTrainProgress] = useState<number>(0);
  const [trainError, setTrainError] = useState<string | null>(null);
  const workerRef = useRef<Worker | null>(null);

  useEffect(() => {
    return () => {
      workerRef.current?.terminate();
    };
  }, []);

  const oofStratBlend = useMemo(
    () => blendProbabilities(artifact.trainRecords.map((r) => r.oofStrat), blendWeights),
    [artifact.trainRecords, blendWeights],
  );

  const oofGroupBlend = useMemo(
    () => blendProbabilities(artifact.trainRecords.map((r) => r.oofGroup), blendWeights),
    [artifact.trainRecords, blendWeights],
  );

  const testBlend = useMemo(
    () => blendProbabilities(artifact.testRecords.map((r) => r.probs), blendWeights),
    [artifact.testRecords, blendWeights],
  );

  const handleExportActiveCsv = useCallback(() => {
    const ids = artifact.testRecords.map((r) => r.id);
    const csv = buildSubmissionCsv(ids, testBlend, threshold);
    const tag = String(threshold.toFixed(2)).replace('.', '');
    downloadTextFile(`submission_v6_blend_${tag}.csv`, csv);
  }, [artifact.testRecords, testBlend, threshold]);

  const handleRetrain = useCallback(
    (customTrain?: RawPassenger[], customTest?: RawPassenger[], sourceLabel?: string) => {
      if (isTraining) return;
      setTrainError(null);
      setIsTraining(true);
      setTrainProgress(2);
      setTrainPhase('Initializing pipeline worker');

      const rawTrain = customTrain ?? artifact.trainRecords.map((r) => r.raw);
      const rawTest = customTest ?? artifact.testRecords.map((r) => r.raw);
      const datasetSource = sourceLabel ?? artifact.datasetSource;

      workerRef.current?.terminate();
      const worker = new Worker(new URL('./ml/trainWorker.ts', import.meta.url), {
        type: 'module',
      });
      workerRef.current = worker;

      worker.onmessage = (event: MessageEvent) => {
        const msg = event.data;
        if (msg.type === 'progress') {
          setTrainPhase(msg.payload.phase);
          setTrainProgress(msg.payload.progress);
        } else if (msg.type === 'done') {
          setArtifact(msg.payload as ModelArtifact);
          setIsTraining(false);
          setTrainProgress(100);
          setTrainPhase('');
          worker.terminate();
          workerRef.current = null;
        } else if (msg.type === 'error') {
          setTrainError(msg.payload ?? 'Training failed.');
          setIsTraining(false);
          worker.terminate();
          workerRef.current = null;
        }
      };

      worker.onerror = () => {
        setTrainError('Background training worker encountered an error.');
        setIsTraining(false);
        worker.terminate();
        workerRef.current = null;
      };

      worker.postMessage({ rawTrain, rawTest, config, datasetSource });
    },
    [artifact.datasetSource, artifact.testRecords, artifact.trainRecords, config, isTraining],
  );

  const currentNav = NAV_ITEMS.find((i) => i.id === activeTab)!;

  return (
    <div className="min-h-screen flex bg-canvas text-ink">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:shrink-0 bg-surface border-r border-border-hairline sticky top-0 h-screen">
        <div className="h-14 px-5 flex items-center border-b border-border-hairline">
          <button
            onClick={() => setActiveTab('overview')}
            className="text-base font-semibold tracking-tight text-ink whitespace-nowrap cursor-pointer"
          >
            Titanic Survival Lab
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto" aria-label="Primary">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? 'bg-surface-muted text-ink'
                    : 'text-ink-muted hover:text-ink hover:bg-canvas'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-border-hairline text-xs text-ink-muted space-y-1">
          <p className="font-medium text-ink-secondary">Suhail Solver v6</p>
          <p className="tabular-nums">
            {artifact.trainCount} train · {artifact.testCount} test
          </p>
          <p className="tabular-nums">
            Seed {artifact.config.seed} · 5 classifiers
          </p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-ink/30"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-64 max-w-[82vw] bg-surface border-r border-border-hairline flex flex-col h-full">
            <div className="h-14 px-5 flex items-center justify-between border-b border-border-hairline">
              <span className="text-base font-semibold tracking-tight text-ink whitespace-nowrap">
                Titanic Survival Lab
              </span>
              <button
                onClick={() => setMobileMenuOpen(false)}
                className="p-1.5 rounded hover:bg-surface-muted text-ink-muted cursor-pointer"
                aria-label="Close navigation"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <nav className="flex-1 p-3 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                      active
                        ? 'bg-surface-muted text-ink'
                        : 'text-ink-muted hover:text-ink hover:bg-canvas'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar */}
        <header className="h-14 bg-surface border-b border-border-hairline px-4 sm:px-8 flex items-center justify-between gap-4 sticky top-0 z-30">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 -ml-2 rounded-md text-ink-secondary hover:bg-surface-muted cursor-pointer"
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-ink-muted hidden sm:inline whitespace-nowrap">Titanic Survival Lab</span>
              <span className="text-ink-muted hidden sm:inline" aria-hidden="true">/</span>
              <span className="font-medium text-ink truncate">{currentNav.label}</span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <button
              onClick={handleExportActiveCsv}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-white bg-accent rounded-md hover:bg-accent-hover transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Export Submission CSV
            </button>
          </div>
        </header>

        {/* Live Training Progress Bar */}
        {isTraining && (
          <div className="bg-surface border-b border-border-hairline px-4 sm:px-8 py-2.5">
            <div className="flex items-center justify-between text-xs mb-1.5">
              <span className="font-medium text-ink">{trainPhase}</span>
              <span className="font-mono tabular-nums text-ink-muted">{trainProgress}%</span>
            </div>
            <div className="h-1.5 w-full bg-surface-muted rounded-full overflow-hidden">
              <div
                className="h-full bg-accent transition-all duration-200"
                style={{ width: `${Math.max(4, trainProgress)}%` }}
              />
            </div>
          </div>
        )}

        {trainError && (
          <div className="mx-4 sm:mx-8 mt-4 px-4 py-3 text-xs text-perished bg-perished-soft border border-perished/20 rounded-md flex items-center justify-between gap-4">
            <span>{trainError}</span>
            <button
              onClick={() => setTrainError(null)}
              className="font-medium underline cursor-pointer shrink-0"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Viewport */}
        <main className="flex-1 w-full max-w-[1240px] mx-auto px-4 sm:px-8 py-7 sm:py-9">
          {activeTab === 'overview' && (
            <OverviewView
              artifact={artifact}
              blendWeights={blendWeights}
              threshold={threshold}
              oofStratBlend={oofStratBlend}
              oofGroupBlend={oofGroupBlend}
              testBlend={testBlend}
              onNavigate={(t) => setActiveTab(t as TabId)}
            />
          )}
          {activeTab === 'ensemble' && (
            <EnsembleView
              artifact={artifact}
              blendWeights={blendWeights}
              setBlendWeights={setBlendWeights}
              threshold={threshold}
              setThreshold={setThreshold}
              oofStratBlend={oofStratBlend}
              testBlend={testBlend}
            />
          )}
          {activeTab === 'predictor' && (
            <PredictorView
              artifact={artifact}
              blendWeights={blendWeights}
              threshold={threshold}
            />
          )}
          {activeTab === 'manifest' && (
            <ManifestView
              artifact={artifact}
              blendWeights={blendWeights}
              threshold={threshold}
            />
          )}
          {activeTab === 'features' && <FeaturesView artifact={artifact} />}
          {activeTab === 'methodology' && (
            <MethodologyView
              artifact={artifact}
              config={config}
              setConfig={setConfig}
              isTraining={isTraining}
              onRetrain={handleRetrain}
            />
          )}
        </main>

        <footer className="border-t border-border-hairline px-4 sm:px-8 py-4 text-xs text-ink-muted flex flex-wrap items-center justify-between gap-2">
          <span>Titanic Survival Lab · Leakage-aware 5-model ensemble</span>
          <span className="tabular-nums">
            {artifact.manifestCount} passengers · Grounded in {artifact.datasetSource}
          </span>
        </footer>
      </div>
    </div>
  );
}
