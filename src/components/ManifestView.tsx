import { useMemo, useState } from 'react';
import { ArrowUpDown, ChevronLeft, ChevronRight, Search, X } from 'lucide-react';
import { normalizeWeights } from '../ml/metrics.ts';
import {
  MODEL_COLORS,
  MODEL_LABELS,
  MODEL_NAMES,
  type ModelArtifact,
  type ModelName,
  type TestPassengerRecord,
  type TrainPassengerRecord,
} from '../ml/types.ts';

interface ManifestViewProps {
  artifact: ModelArtifact;
  blendWeights: Record<ModelName, number>;
  threshold: number;
}

type UnifiedRow = (TrainPassengerRecord | TestPassengerRecord) & {
  blendProb: number;
  predicted: number;
  spread: number; // max(model probs) - min(model probs)
  isDisagreement: boolean;
  isError: boolean;
};

const PAGE_SIZE = 20;

export function ManifestView({ artifact, blendWeights, threshold }: ManifestViewProps) {
  const [dataset, setDataset] = useState<'train' | 'test'>('train');
  const [quickFilter, setQuickFilter] = useState<'all' | 'disagreements' | 'errors' | 'survived' | 'perished'>('all');
  const [classFilter, setClassFilter] = useState<string>('all');
  const [sexFilter, setSexFilter] = useState<string>('all');
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState<'id' | 'blendProb' | 'spread' | 'fare'>('id');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<UnifiedRow | null>(null);

  const nw = useMemo(() => normalizeWeights(blendWeights), [blendWeights]);

  const allRows: UnifiedRow[] = useMemo(() => {
    const source = dataset === 'train' ? artifact.trainRecords : artifact.testRecords;
    return source.map((rec) => {
      const probs = rec.split === 'train' ? rec.oofStrat : rec.probs;
      let blendProb = 0;
      let minP = 1;
      let maxP = 0;
      let votesPos = 0;
      for (const m of MODEL_NAMES) {
        const p = probs[m];
        blendProb += nw[m] * p;
        if (p < minP) minP = p;
        if (p > maxP) maxP = p;
        if (p >= threshold) votesPos++;
      }
      const predicted = blendProb >= threshold ? 1 : 0;
      const isDisagreement = votesPos > 0 && votesPos < MODEL_NAMES.length;
      const isError = rec.split === 'train' ? predicted !== rec.survived : false;
      return {
        ...rec,
        blendProb,
        predicted,
        spread: maxP - minP,
        isDisagreement,
        isError,
      };
    });
  }, [artifact, dataset, nw, threshold]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allRows
      .filter((r) => {
        if (quickFilter === 'disagreements' && !r.isDisagreement) return false;
        if (quickFilter === 'errors' && !r.isError) return false;
        if (quickFilter === 'survived' && r.predicted !== 1) return false;
        if (quickFilter === 'perished' && r.predicted !== 0) return false;
        if (classFilter !== 'all' && String(r.raw.Pclass) !== classFilter) return false;
        if (sexFilter !== 'all' && r.raw.Sex !== sexFilter) return false;
        if (q) {
          const hay = `${r.id} ${r.raw.Name} ${r.raw.Ticket} ${r.raw.Cabin} ${r.surname}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .sort((a, b) => {
        const valA = sortBy === 'id' ? a.id : sortBy === 'blendProb' ? a.blendProb : sortBy === 'spread' ? a.spread : a.raw.Fare ?? 0;
        const valB = sortBy === 'id' ? b.id : sortBy === 'blendProb' ? b.blendProb : sortBy === 'spread' ? b.spread : b.raw.Fare ?? 0;
        return sortDir === 'asc' ? valA - valB : valB - valA;
      });
  }, [allRows, quickFilter, classFilter, sexFilter, search, sortBy, sortDir]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pageRows = filtered.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);

  const disagreementCount = useMemo(() => allRows.filter((r) => r.isDisagreement).length, [allRows]);
  const errorCount = useMemo(() => allRows.filter((r) => r.isError).length, [allRows]);

  const linkedMembers = useMemo(() => {
    if (!selected) return [];
    const targetTicket = selected.raw.Ticket;
    const targetSurname = selected.surname;
    const both = [
      ...artifact.trainRecords.map((r) => ({ id: r.id, split: 'Train', name: r.raw.Name, ticket: r.raw.Ticket, pclass: r.raw.Pclass, sex: r.raw.Sex, survived: r.survived as number | null, surname: r.surname })),
      ...artifact.testRecords.map((r) => ({ id: r.id, split: 'Test', name: r.raw.Name, ticket: r.raw.Ticket, pclass: r.raw.Pclass, sex: r.raw.Sex, survived: null as number | null, surname: r.surname })),
    ];
    return both.filter(
      (m) => m.id !== selected.id && ((targetTicket && m.ticket === targetTicket) || (targetSurname && m.surname === targetSurname)),
    );
  }, [selected, artifact]);

  const toggleSort = (col: 'id' | 'blendProb' | 'spread' | 'fare') => {
    if (sortBy === col) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    else {
      setSortBy(col);
      setSortDir(col === 'id' ? 'asc' : 'desc');
    }
    setPage(1);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between border-b border-border-hairline pb-5">
        <div>
          <p className="text-xs font-medium text-ink-muted mb-1">
            {artifact.manifestCount} total manifest passengers · Click any row to inspect family links and per-model probabilities
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Passenger Manifest &amp; Disagreements
          </h1>
        </div>
        <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-md shrink-0">
          <button
            onClick={() => { setDataset('train'); setPage(1); setSelected(null); }}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
              dataset === 'train' ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
            }`}
          >
            Train OOF ({artifact.trainCount})
          </button>
          <button
            onClick={() => { setDataset('test'); setQuickFilter((f) => (f === 'errors' ? 'all' : f)); setPage(1); setSelected(null); }}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
              dataset === 'test' ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
            }`}
          >
            Test ({artifact.testCount})
          </button>
        </div>
      </div>

      {/* Filters Toolbar */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-md w-fit">
          {(
            [
              { id: 'all', label: `All (${allRows.length})` },
              { id: 'disagreements', label: `Disagreements (${disagreementCount})` },
              ...(dataset === 'train' ? [{ id: 'errors', label: `Errors (${errorCount})` }] : []),
              { id: 'survived', label: 'Pred. Survive' },
              { id: 'perished', label: 'Pred. Perish' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              onClick={() => { setQuickFilter(tab.id as typeof quickFilter); setPage(1); }}
              className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
                quickFilter === tab.id ? 'bg-surface text-ink shadow-xs' : 'text-ink-muted hover:text-ink'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-ink-muted absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => { setSearch(e.target.value); setPage(1); }}
              placeholder="Search name, ticket, cabin..."
              className="pl-8 pr-3 py-1.5 text-xs bg-surface border border-border-hairline rounded-md text-ink w-52"
            />
          </div>
          <select
            value={classFilter}
            onChange={(e) => { setClassFilter(e.target.value); setPage(1); }}
            className="px-2.5 py-1.5 text-xs bg-surface border border-border-hairline rounded-md text-ink"
          >
            <option value="all">All classes</option>
            <option value="1">1st Class</option>
            <option value="2">2nd Class</option>
            <option value="3">3rd Class</option>
          </select>
          <select
            value={sexFilter}
            onChange={(e) => { setSexFilter(e.target.value); setPage(1); }}
            className="px-2.5 py-1.5 text-xs bg-surface border border-border-hairline rounded-md text-ink"
          >
            <option value="all">All sex</option>
            <option value="female">Female</option>
            <option value="male">Male</option>
          </select>
        </div>
      </div>

      {/* Split Grid: Table + Optional Inspector */}
      <div className={`grid grid-cols-1 ${selected ? 'xl:grid-cols-12' : ''} gap-6 items-start`}>
        <section className={`${selected ? 'xl:col-span-8' : ''} bg-surface border border-border-hairline rounded-lg overflow-hidden`}>
          <div className="overflow-x-auto">
            <table className="w-full text-sm border-collapse">
              <thead>
                <tr className="border-b border-border-hairline bg-canvas text-left text-xs font-medium text-ink-muted">
                  <th className="py-3 px-4 whitespace-nowrap">
                    <button onClick={() => toggleSort('id')} className="inline-flex items-center gap-1 cursor-pointer hover:text-ink">
                      ID <ArrowUpDown className="w-3 h-3" />
                    </button>
                  </th>
                  <th className="py-3 px-4">Passenger</th>
                  <th className="py-3 px-3 whitespace-nowrap">Class / Sex</th>
                  <th className="py-3 px-3 text-right whitespace-nowrap">
                    <button onClick={() => toggleSort('fare')} className="inline-flex items-center gap-1 cursor-pointer hover:text-ink">
                      Fare <ArrowUpDown className="w-3 h-3" />
                    </button>
                  </th>
                  <th className="py-3 px-3 text-right whitespace-nowrap">
                    <button onClick={() => toggleSort('blendProb')} className="inline-flex items-center gap-1 cursor-pointer hover:text-ink">
                      P(Surv) <ArrowUpDown className="w-3 h-3" />
                    </button>
                  </th>
                  <th className="py-3 px-3 text-right whitespace-nowrap">
                    <button onClick={() => toggleSort('spread')} className="inline-flex items-center gap-1 cursor-pointer hover:text-ink">
                      Spread <ArrowUpDown className="w-3 h-3" />
                    </button>
                  </th>
                  <th className="py-3 px-4 whitespace-nowrap">
                    {dataset === 'train' ? 'Pred / Actual' : 'Prediction'}
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-hairline">
                {pageRows.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-12 text-center text-sm text-ink-muted">
                      No passengers match the current filters.
                    </td>
                  </tr>
                ) : (
                  pageRows.map((row) => {
                    const isSel = selected?.id === row.id;
                    return (
                      <tr
                        key={row.id}
                        onClick={() => setSelected(row)}
                        className={`cursor-pointer transition-colors ${isSel ? 'bg-surface-muted' : 'hover:bg-canvas/80'}`}
                      >
                        <td className="py-2.5 px-4 font-mono tabular-nums text-xs text-ink-muted">{row.id}</td>
                        <td className="py-2.5 px-4">
                          <p className="font-medium text-ink truncate max-w-[240px]">{row.raw.Name}</p>
                          <p className="text-xs text-ink-muted truncate max-w-[240px]">
                            {row.title} · Ticket {row.raw.Ticket} · Grp {row.ticketGroupSize}
                          </p>
                        </td>
                        <td className="py-2.5 px-3 text-xs text-ink-secondary whitespace-nowrap">
                          {row.raw.Pclass} / {row.raw.Sex} · {row.ageFilled}y
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-xs text-ink-secondary">
                          {row.raw.Fare !== null ? `£${row.raw.Fare.toFixed(1)}` : '—'}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-xs font-medium text-ink">
                          {(row.blendProb * 100).toFixed(1)}%
                        </td>
                        <td className={`py-2.5 px-3 text-right font-mono tabular-nums text-xs ${row.isDisagreement ? 'text-amber font-medium' : 'text-ink-muted'}`}>
                          {(row.spread * 100).toFixed(0)} pp
                        </td>
                        <td className="py-2.5 px-4 text-xs whitespace-nowrap">
                          {row.split === 'train' ? (
                            <span className={row.isError ? 'text-perished font-medium' : 'text-survived font-medium'}>
                              {row.predicted ? 'Survive' : 'Perish'} / {row.survived ? 'Survive' : 'Perish'}
                            </span>
                          ) : (
                            <span className={row.predicted ? 'text-survived font-medium' : 'text-ink-secondary font-medium'}>
                              {row.predicted ? 'Survive' : 'Perish'}
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          <div className="px-4 py-3 border-t border-border-hairline flex items-center justify-between text-xs text-ink-muted">
            <span className="tabular-nums">
              Showing {filtered.length === 0 ? 0 : (safePage - 1) * PAGE_SIZE + 1}–{Math.min(safePage * PAGE_SIZE, filtered.length)} of {filtered.length}
            </span>
            <div className="flex items-center gap-2">
              <button
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                disabled={safePage <= 1}
                className="p-1.5 rounded border border-border-hairline hover:bg-surface-muted disabled:opacity-40 cursor-pointer"
                aria-label="Previous page"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <span className="font-mono tabular-nums text-ink">{safePage} / {totalPages}</span>
              <button
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                disabled={safePage >= totalPages}
                className="p-1.5 rounded border border-border-hairline hover:bg-surface-muted disabled:opacity-40 cursor-pointer"
                aria-label="Next page"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </section>

        {/* Inspector Drawer */}
        {selected && (
          <aside className="xl:col-span-4 bg-surface border border-border-hairline rounded-lg p-5 space-y-5 sticky top-20">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-xs font-medium text-ink-muted font-mono tabular-nums">
                  Passenger #{selected.id} · {selected.split === 'train' ? 'Training OOF' : 'Test Manifest'}
                </p>
                <h2 className="text-base font-semibold text-ink mt-0.5 leading-snug">
                  {selected.raw.Name}
                </h2>
              </div>
              <button
                onClick={() => setSelected(null)}
                className="p-1.5 rounded hover:bg-surface-muted text-ink-muted hover:text-ink cursor-pointer"
                aria-label="Close inspector"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs border-y border-border-hairline py-3">
              <div className="text-ink-muted">Class / Sex: <span className="text-ink font-medium">{selected.raw.Pclass} / {selected.raw.Sex}</span></div>
              <div className="text-ink-muted">Age filled: <span className="text-ink font-mono tabular-nums font-medium">{selected.ageFilled} yrs</span></div>
              <div className="text-ink-muted">Deck: <span className="text-ink font-medium">{selected.deck === 'U' ? 'Unknown' : selected.deck}</span></div>
              <div className="text-ink-muted">Family: <span className="text-ink font-medium">{selected.familySize} ({selected.familyType})</span></div>
              <div className="text-ink-muted">Fare/member: <span className="text-ink font-mono tabular-nums font-medium">£{selected.farePerTicketMember.toFixed(2)}</span></div>
              <div className="text-ink-muted">Ticket TE: <span className="text-ink font-mono tabular-nums font-medium">{(selected.ticketSurvivalRate * 100).toFixed(0)}%</span></div>
              <div className="text-ink-muted">Surname TE: <span className="text-ink font-mono tabular-nums font-medium">{(selected.surnameSurvivalRate * 100).toFixed(0)}%</span></div>
              <div className="text-ink-muted">
                Outcome:{' '}
                <span className="text-ink font-medium">
                  {selected.split === 'train' ? (selected.survived ? 'Survived' : 'Perished') : 'Unlabeled'}
                </span>
              </div>
            </div>

            <div className="space-y-2.5">
              <h3 className="text-xs font-semibold text-ink">Model Probabilities</h3>
              {MODEL_NAMES.map((m) => {
                const p = selected.split === 'train' ? selected.oofStrat[m] : selected.probs[m];
                return (
                  <div key={m} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-ink-secondary">{MODEL_LABELS[m]}</span>
                      <span className="font-mono tabular-nums text-ink font-medium">{(p * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-1.5 bg-surface-muted rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full"
                        style={{ width: `${Math.max(2, p * 100)}%`, backgroundColor: MODEL_COLORS[m] }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="pt-3 border-t border-border-hairline space-y-2">
              <h3 className="text-xs font-semibold text-ink">
                Linked Family / Ticket Members ({linkedMembers.length})
              </h3>
              {linkedMembers.length === 0 ? (
                <p className="text-xs text-ink-muted">No other passengers share this ticket or surname in the 1,309-row manifest.</p>
              ) : (
                <div className="space-y-2 max-h-48 overflow-y-auto pr-1">
                  {linkedMembers.map((mem) => (
                    <div key={mem.id} className="flex items-start justify-between gap-2 text-xs pb-2 border-b border-border-hairline/60 last:border-b-0">
                      <div>
                        <p className="font-medium text-ink">{mem.name}</p>
                        <p className="text-ink-muted">
                          {mem.split} #{mem.id} · Class {mem.pclass} · {mem.sex}
                        </p>
                      </div>
                      <span className={`whitespace-nowrap font-medium ${mem.survived === 1 ? 'text-survived' : mem.survived === 0 ? 'text-perished' : 'text-ink-muted'}`}>
                        {mem.survived === 1 ? 'Survived' : mem.survived === 0 ? 'Perished' : 'Test'}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
