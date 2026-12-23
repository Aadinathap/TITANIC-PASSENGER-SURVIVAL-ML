import type {
  EngineeredPassenger,
  GroupSurvivalStat,
  RawPassenger,
  SerializedFittedModels,
} from './types.ts';

export const TITLE_MAP: Record<string, string> = {
  Mlle: 'Miss',
  Ms: 'Miss',
  Mme: 'Mrs',
  Lady: 'Rare',
  Countess: 'Rare',
  Capt: 'Rare',
  Col: 'Rare',
  Don: 'Rare',
  Dr: 'Rare',
  Major: 'Rare',
  Rev: 'Rare',
  Sir: 'Rare',
  Jonkheer: 'Rare',
  Dona: 'Rare',
};

export function extractSurname(name: string): string {
  return (name.split(',')[0] ?? '').trim();
}

export function extractTitle(name: string): string {
  const m = name.match(/,\s*([^.]*)\./);
  const raw = (m?.[1] ?? 'Unknown').trim();
  return TITLE_MAP[raw] ?? raw;
}

export function extractTicketPrefix(ticket: string): string {
  const cleaned = ticket.toUpperCase().replace(/[./0-9 ]/g, '');
  return cleaned.length > 0 ? cleaned : 'NONE';
}

export function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export interface ManifestCounts {
  ticketCounts: Record<string, number>;
  surnameCounts: Record<string, number>;
}

export function buildManifestCounts(fullManifest: RawPassenger[]): ManifestCounts {
  const ticketCounts: Record<string, number> = {};
  const surnameCounts: Record<string, number> = {};
  for (const p of fullManifest) {
    const t = p.Ticket || 'UNKNOWN';
    const s = extractSurname(p.Name) || 'UNKNOWN';
    ticketCounts[t] = (ticketCounts[t] ?? 0) + 1;
    surnameCounts[s] = (surnameCounts[s] ?? 0) + 1;
  }
  return { ticketCounts, surnameCounts };
}

export interface AgeMediansTable {
  tps: Record<string, number>;
  ts: Record<string, number>;
  ps: Record<string, number>;
  all: number;
}

export function fitAgeMedians(ageReference: RawPassenger[]): AgeMediansTable {
  const tpsGroups: Record<string, number[]> = {};
  const tsGroups: Record<string, number[]> = {};
  const psGroups: Record<string, number[]> = {};
  const allAges: number[] = [];

  for (const p of ageReference) {
    if (p.Age === null || !Number.isFinite(p.Age)) continue;
    const title = extractTitle(p.Name);
    const kTps = `${title}|${p.Pclass}|${p.Sex}`;
    const kTs = `${title}|${p.Sex}`;
    const kPs = `${p.Pclass}|${p.Sex}`;
    (tpsGroups[kTps] ??= []).push(p.Age);
    (tsGroups[kTs] ??= []).push(p.Age);
    (psGroups[kPs] ??= []).push(p.Age);
    allAges.push(p.Age);
  }

  const tps: Record<string, number> = {};
  for (const [k, arr] of Object.entries(tpsGroups)) tps[k] = median(arr);
  const ts: Record<string, number> = {};
  for (const [k, arr] of Object.entries(tsGroups)) ts[k] = median(arr);
  const ps: Record<string, number> = {};
  for (const [k, arr] of Object.entries(psGroups)) ps[k] = median(arr);
  return { tps, ts, ps, all: allAges.length > 0 ? median(allAges) : 28 };
}

export function computeFareBinEdges(rows: RawPassenger[], bins = 5): number[] {
  const fares = rows
    .map((r) => r.Fare)
    .filter((f): f is number => f !== null && Number.isFinite(f))
    .sort((a, b) => a - b);
  if (fares.length < bins) return [7.9, 10.5, 21.5, 39.7];
  const edges: number[] = [];
  for (let b = 1; b < bins; b++) {
    const pos = Math.floor((b / bins) * (fares.length - 1));
    edges.push(fares[pos]);
  }
  return edges;
}

function getAgeBin(age: number): number {
  const edges = [5, 12, 18, 25, 35, 50, 65];
  for (let i = 0; i < edges.length; i++) {
    if (age <= edges[i]) return i;
  }
  return edges.length;
}

function getFareBin(fare: number | null, edges: number[]): number {
  if (fare === null || !Number.isFinite(fare)) return 2;
  for (let i = 0; i < edges.length; i++) {
    if (fare <= edges[i]) return i;
  }
  return edges.length;
}

export function addManifestFeatures(
  rows: RawPassenger[],
  manifestCounts: ManifestCounts,
  ageMedians: AgeMediansTable,
  fareBinEdges: number[],
): EngineeredPassenger[] {
  const fallbackFare = fareBinEdges[Math.floor(fareBinEdges.length / 2)] ?? 14.45;
  return rows.map((p) => {
    const surname = extractSurname(p.Name);
    const title = extractTitle(p.Name);
    const familySize = p.SibSp + p.Parch + 1;
    const isAlone = familySize === 1 ? 1 : 0;
    const familyType: 'Alone' | 'Small' | 'Large' =
      familySize === 1 ? 'Alone' : familySize <= 4 ? 'Small' : 'Large';
    const deck = p.Cabin && p.Cabin.length > 0 ? p.Cabin[0].toUpperCase() : 'U';
    const cabinKnown = p.Cabin && p.Cabin.length > 0 ? 1 : 0;
    const cabinCount = p.Cabin ? p.Cabin.trim().split(/\s+/).filter(Boolean).length : 0;
    const ticketPrefix = extractTicketPrefix(p.Ticket);
    const ageMissing = p.Age === null ? 1 : 0;
    const fareMissing = p.Fare === null ? 1 : 0;
    const fareNum = p.Fare !== null && Number.isFinite(p.Fare) ? Math.max(0, p.Fare) : fallbackFare;
    const fareLog = Math.log1p(fareNum);
    const farePerFamily = fareNum / Math.max(1, familySize);
    const ticketGroupSize = manifestCounts.ticketCounts[p.Ticket || 'UNKNOWN'] ?? 1;
    const surnameGroupSize = manifestCounts.surnameCounts[surname || 'UNKNOWN'] ?? 1;
    const farePerTicketMember = fareNum / Math.max(1, ticketGroupSize);

    const kTps = `${title}|${p.Pclass}|${p.Sex}`;
    const kTs = `${title}|${p.Sex}`;
    const kPs = `${p.Pclass}|${p.Sex}`;
    const ageFilled =
      p.Age !== null && Number.isFinite(p.Age)
        ? p.Age
        : (ageMedians.tps[kTps] ?? ageMedians.ts[kTs] ?? ageMedians.ps[kPs] ?? ageMedians.all);

    const child = ageFilled < 16 ? 1 : 0;
    const infant = ageFilled < 5 ? 1 : 0;
    const senior = ageFilled >= 60 ? 1 : 0;
    const ageTimesClass = ageFilled * p.Pclass;
    const ageBin = getAgeBin(ageFilled);
    const fareBin = getFareBin(p.Fare, fareBinEdges);
    const embarked = p.Embarked || 'Unknown';
    const pclassSex = `${p.Pclass}_${p.Sex}`;
    const ageClass = `${p.Pclass}_${title}`;
    const sexPclassEmbarked = `${p.Sex}_${p.Pclass}_${embarked}`;
    const familyWomenChildren = p.Sex === 'female' || (p.Age !== null && p.Age < 16) ? 1 : 0;
    const mother =
      p.Sex === 'female' && p.Parch > 0 && p.Age !== null && p.Age > 18 && title === 'Mrs' ? 1 : 0;

    return {
      raw: p,
      Surname: surname,
      Title: title,
      FamilySize: familySize,
      IsAlone: isAlone,
      FamilyType: familyType,
      Deck: deck,
      CabinKnown: cabinKnown,
      CabinCount: cabinCount,
      TicketPrefix: ticketPrefix,
      AgeMissing: ageMissing,
      FareMissing: fareMissing,
      FareLog: fareLog,
      FarePerFamily: farePerFamily,
      TicketGroupSize: ticketGroupSize,
      SurnameGroupSize: surnameGroupSize,
      FarePerTicketMember: farePerTicketMember,
      AgeFilled: ageFilled,
      Child: child,
      Infant: infant,
      Senior: senior,
      AgeTimesClass: ageTimesClass,
      AgeBin: ageBin,
      FareBin: fareBin,
      PclassSex: pclassSex,
      AgeClass: ageClass,
      SexPclassEmbarked: sexPclassEmbarked,
      FamilyWomenChildren: familyWomenChildren,
      Mother: mother,
      TicketSurvivalRate: 0.3838,
      TicketKnownGroupN: 0,
      SurnameSurvivalRate: 0.3838,
      SurnameKnownGroupN: 0,
    };
  });
}

export interface TargetEncodingStats {
  prior: number;
  ticketStats: Record<string, [number, number]>;
  surnameStats: Record<string, [number, number]>;
}

export function fitTargetEncoding(refRows: EngineeredPassenger[], refY: number[]): TargetEncodingStats {
  let sumAll = 0;
  const ticketStats: Record<string, [number, number]> = {};
  const surnameStats: Record<string, [number, number]> = {};
  for (let i = 0; i < refRows.length; i++) {
    const y = refY[i];
    sumAll += y;
    const tk = refRows[i].raw.Ticket || 'UNKNOWN';
    const sn = refRows[i].Surname || 'UNKNOWN';
    if (!ticketStats[tk]) ticketStats[tk] = [0, 0];
    ticketStats[tk][0] += y;
    ticketStats[tk][1] += 1;
    if (!surnameStats[sn]) surnameStats[sn] = [0, 0];
    surnameStats[sn][0] += y;
    surnameStats[sn][1] += 1;
  }
  return {
    prior: refY.length > 0 ? sumAll / refY.length : 0.3838,
    ticketStats,
    surnameStats,
  };
}

export function applyTargetEncoding(
  rows: EngineeredPassenger[],
  stats: TargetEncodingStats,
  ticketAlpha: number,
  surnameAlpha: number,
  leaveOneOut: boolean,
  ownY?: number[],
): EngineeredPassenger[] {
  return rows.map((row, idx) => {
    const tk = row.raw.Ticket || 'UNKNOWN';
    const sn = row.Surname || 'UNKNOWN';
    const tStat = stats.ticketStats[tk] ?? [0, 0];
    const sStat = stats.surnameStats[sn] ?? [0, 0];
    const y = leaveOneOut && ownY ? ownY[idx] : 0;
    const tSum = leaveOneOut ? tStat[0] - y : tStat[0];
    const tCnt = leaveOneOut ? Math.max(0, tStat[1] - 1) : tStat[1];
    const sSum = leaveOneOut ? sStat[0] - y : sStat[0];
    const sCnt = leaveOneOut ? Math.max(0, sStat[1] - 1) : sStat[1];
    return {
      ...row,
      TicketSurvivalRate: (tSum + ticketAlpha * stats.prior) / (tCnt + ticketAlpha),
      TicketKnownGroupN: tCnt,
      SurnameSurvivalRate: (sSum + surnameAlpha * stats.prior) / (sCnt + surnameAlpha),
      SurnameKnownGroupN: sCnt,
    };
  });
}

export const NUMERIC_COLS = [
  'Pclass',
  'AgeFilled',
  'SibSp',
  'Parch',
  'FareNum',
  'FamilySize',
  'IsAlone',
  'CabinKnown',
  'CabinCount',
  'AgeMissing',
  'FareMissing',
  'FareLog',
  'FarePerFamily',
  'TicketGroupSize',
  'SurnameGroupSize',
  'FarePerTicketMember',
  'AgeTimesClass',
  'FamilyWomenChildren',
  'Mother',
  'Child',
  'Infant',
  'Senior',
  'AgeBin',
  'FareBin',
  'TicketSurvivalRate',
  'TicketKnownGroupN',
  'SurnameSurvivalRate',
  'SurnameKnownGroupN',
] as const;

export const CAT_COLS = [
  'Sex',
  'Embarked',
  'Title',
  'FamilyType',
  'Deck',
  'TicketPrefix',
  'PclassSex',
  'AgeClass',
  'SexPclassEmbarked',
] as const;

function readNumeric(row: EngineeredPassenger, col: string): number {
  switch (col) {
    case 'Pclass': return row.raw.Pclass;
    case 'AgeFilled': return row.AgeFilled;
    case 'SibSp': return row.raw.SibSp;
    case 'Parch': return row.raw.Parch;
    case 'FareNum': return row.raw.Fare !== null && Number.isFinite(row.raw.Fare) ? row.raw.Fare : NaN;
    case 'FamilySize': return row.FamilySize;
    case 'IsAlone': return row.IsAlone;
    case 'CabinKnown': return row.CabinKnown;
    case 'CabinCount': return row.CabinCount;
    case 'AgeMissing': return row.AgeMissing;
    case 'FareMissing': return row.FareMissing;
    case 'FareLog': return row.FareLog;
    case 'FarePerFamily': return row.FarePerFamily;
    case 'TicketGroupSize': return row.TicketGroupSize;
    case 'SurnameGroupSize': return row.SurnameGroupSize;
    case 'FarePerTicketMember': return row.FarePerTicketMember;
    case 'AgeTimesClass': return row.AgeTimesClass;
    case 'FamilyWomenChildren': return row.FamilyWomenChildren;
    case 'Mother': return row.Mother;
    case 'Child': return row.Child;
    case 'Infant': return row.Infant;
    case 'Senior': return row.Senior;
    case 'AgeBin': return row.AgeBin;
    case 'FareBin': return row.FareBin;
    case 'TicketSurvivalRate': return row.TicketSurvivalRate;
    case 'TicketKnownGroupN': return row.TicketKnownGroupN;
    case 'SurnameSurvivalRate': return row.SurnameSurvivalRate;
    case 'SurnameKnownGroupN': return row.SurnameKnownGroupN;
    default: return 0;
  }
}

function readCat(row: EngineeredPassenger, col: string): string {
  switch (col) {
    case 'Sex': return row.raw.Sex;
    case 'Embarked': return row.raw.Embarked || '';
    case 'Title': return row.Title;
    case 'FamilyType': return row.FamilyType;
    case 'Deck': return row.Deck;
    case 'TicketPrefix': return row.TicketPrefix;
    case 'PclassSex': return row.PclassSex;
    case 'AgeClass': return row.AgeClass;
    case 'SexPclassEmbarked': return row.SexPclassEmbarked;
    default: return '';
  }
}

export function classifyFeatureGroup(
  featureName: string,
): 'Manifest' | 'Demographic' | 'Target Encoding' | 'Interaction' | 'Cabin & Ticket' {
  if (featureName.includes('SurvivalRate') || featureName.includes('KnownGroupN')) {
    return 'Target Encoding';
  }
  if (
    featureName.includes('GroupSize') ||
    featureName.includes('Family') ||
    featureName.includes('IsAlone') ||
    featureName.includes('SibSp') ||
    featureName.includes('Parch')
  ) {
    return 'Manifest';
  }
  if (
    featureName.includes('Deck') ||
    featureName.includes('Cabin') ||
    featureName.includes('TicketPrefix') ||
    featureName.includes('Fare')
  ) {
    return 'Cabin & Ticket';
  }
  if (
    featureName.includes('PclassSex') ||
    featureName.includes('AgeClass') ||
    featureName.includes('AgeTimesClass') ||
    featureName.includes('SexPclassEmbarked') ||
    featureName.includes('FamilyWomenChildren') ||
    featureName.includes('Mother')
  ) {
    return 'Interaction';
  }
  return 'Demographic';
}

export interface FittedPreprocessor {
  numericCols: string[];
  catCols: string[];
  featureNames: string[];
  numericMedians: number[];
  numericMeans: number[];
  numericStds: number[];
  catModes: string[];
  catVocabs: string[][];
}

export function fitPreprocessor(rows: EngineeredPassenger[]): FittedPreprocessor {
  const numericCols = [...NUMERIC_COLS];
  const catCols = [...CAT_COLS];
  const numericMedians: number[] = [];
  const numericMeans: number[] = [];
  const numericStds: number[] = [];

  for (const col of numericCols) {
    const valid: number[] = [];
    for (const r of rows) {
      const v = readNumeric(r, col);
      if (Number.isFinite(v)) valid.push(v);
    }
    const med = valid.length > 0 ? median(valid) : 0;
    numericMedians.push(med);
    const filled = rows.map((r) => {
      const v = readNumeric(r, col);
      return Number.isFinite(v) ? v : med;
    });
    const mean = filled.reduce((a, b) => a + b, 0) / Math.max(1, filled.length);
    const variance =
      filled.reduce((a, b) => a + (b - mean) * (b - mean), 0) / Math.max(1, filled.length);
    const std = Math.sqrt(variance) || 1;
    numericMeans.push(mean);
    numericStds.push(std);
  }

  const catModes: string[] = [];
  const catVocabs: string[][] = [];
  const featureNames: string[] = [...numericCols];

  for (const col of catCols) {
    const counts = new Map<string, number>();
    for (const r of rows) {
      const v = readCat(r, col);
      if (v) counts.set(v, (counts.get(v) ?? 0) + 1);
    }
    let mode = '';
    let bestCount = -1;
    for (const [k, c] of counts.entries()) {
      if (c > bestCount) {
        bestCount = c;
        mode = k;
      }
    }
    catModes.push(mode);
    // Keep categories appearing >= 2 times to prevent overfitting rare one-off prefixes
    const vocab = [...counts.entries()]
      .filter(([, c]) => c >= 2 || col !== 'TicketPrefix')
      .map(([k]) => k)
      .sort();
    catVocabs.push(vocab);
    for (const val of vocab) {
      featureNames.push(`${col}=${val}`);
    }
  }

  return {
    numericCols,
    catCols,
    featureNames,
    numericMedians,
    numericMeans,
    numericStds,
    catModes,
    catVocabs,
  };
}

export function transformMatrix(
  rows: EngineeredPassenger[],
  prep: Pick<
    FittedPreprocessor,
    | 'numericCols'
    | 'catCols'
    | 'featureNames'
    | 'numericMedians'
    | 'numericMeans'
    | 'numericStds'
    | 'catModes'
    | 'catVocabs'
  >,
): Float64Array[] {
  const nCols = prep.featureNames.length;
  return rows.map((row) => {
    const vec = new Float64Array(nCols);
    let offset = 0;
    for (let i = 0; i < prep.numericCols.length; i++) {
      const raw = readNumeric(row, prep.numericCols[i]);
      const val = Number.isFinite(raw) ? raw : prep.numericMedians[i];
      vec[offset++] = (val - prep.numericMeans[i]) / (prep.numericStds[i] || 1);
    }
    for (let i = 0; i < prep.catCols.length; i++) {
      const raw = readCat(row, prep.catCols[i]) || prep.catModes[i];
      const vocab = prep.catVocabs[i];
      for (let j = 0; j < vocab.length; j++) {
        vec[offset++] = raw === vocab[j] ? 1 : 0;
      }
    }
    return vec;
  });
}

/**
 * Union-Find connected components grouping passengers sharing either Ticket OR Surname.
 */
export function computeConnectedGroups(rows: RawPassenger[]): {
  groupIds: number[];
  groupCount: number;
  largestGroupSize: number;
} {
  const n = rows.length;
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;

  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  const union = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  const byTicket = new Map<string, number>();
  const bySurname = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const tk = rows[i].Ticket;
    if (tk) {
      const prev = byTicket.get(tk);
      if (prev !== undefined) union(prev, i);
      else byTicket.set(tk, i);
    }
    const sn = extractSurname(rows[i].Name);
    if (sn) {
      const prev = bySurname.get(sn);
      if (prev !== undefined) union(prev, i);
      else bySurname.set(sn, i);
    }
  }

  const sizes = new Map<number, number>();
  const rawIds = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const r = find(i);
    rawIds[i] = r;
    sizes.set(r, (sizes.get(r) ?? 0) + 1);
  }
  const remap = new Map<number, number>();
  let nextId = 0;
  let largest = 0;
  const groupIds = rawIds.map((r) => {
    let mapped = remap.get(r);
    if (mapped === undefined) {
      mapped = nextId++;
      remap.set(r, mapped);
      const sz = sizes.get(r) ?? 1;
      if (sz > largest) largest = sz;
    }
    return mapped;
  });

  return { groupIds, groupCount: nextId, largestGroupSize: largest };
}

export function buildEdaBreakdowns(trainRows: EngineeredPassenger[], y: number[]) {
  const summarize = (keyFn: (r: EngineeredPassenger) => string, minCount = 1, maxItems = 12): GroupSurvivalStat[] => {
    const map = new Map<string, { total: number; survived: number }>();
    for (let i = 0; i < trainRows.length; i++) {
      const key = keyFn(trainRows[i]);
      const entry = map.get(key) ?? { total: 0, survived: 0 };
      entry.total++;
      entry.survived += y[i];
      map.set(key, entry);
    }
    return [...map.entries()]
      .filter(([, v]) => v.total >= minCount)
      .map(([label, v]) => ({
        label,
        total: v.total,
        survived: v.survived,
        rate: v.survived / v.total,
      }))
      .sort((a, b) => b.total - a.total)
      .slice(0, maxItems);
  };

  const ageBandLabels = ['0–5', '6–12', '13–18', '19–25', '26–35', '36–50', '51–65', '66+'];
  const fareBandLabels = ['Q1 Lowest', 'Q2 Low', 'Q3 Mid', 'Q4 High', 'Q5 Highest'];

  return {
    pclassSex: summarize((r) => `Class ${r.raw.Pclass} · ${r.raw.Sex === 'female' ? 'Female' : 'Male'}`, 1, 6).sort(
      (a, b) => a.label.localeCompare(b.label),
    ),
    title: summarize((r) => r.Title, 1, 8),
    familyType: summarize((r) => r.FamilyType, 1, 4).sort((a, b) => b.rate - a.rate),
    deck: summarize((r) => (r.Deck === 'U' ? 'Unknown' : `Deck ${r.Deck}`), 3, 9).sort((a, b) =>
      a.label.localeCompare(b.label),
    ),
    embarked: summarize(
      (r) =>
        r.raw.Embarked === 'C'
          ? 'Cherbourg (C)'
          : r.raw.Embarked === 'Q'
            ? 'Queenstown (Q)'
            : r.raw.Embarked === 'S'
              ? 'Southampton (S)'
              : 'Unknown',
      1,
      4,
    ),
    ageBand: summarize((r) => ageBandLabels[r.AgeBin] ?? '26–35', 1, 8).sort(
      (a, b) => ageBandLabels.indexOf(a.label) - ageBandLabels.indexOf(b.label),
    ),
    fareBand: summarize((r) => fareBandLabels[r.FareBin] ?? 'Q3 Mid', 1, 5).sort(
      (a, b) => fareBandLabels.indexOf(a.label) - fareBandLabels.indexOf(b.label),
    ),
  };
}

export function buildSinglePassengerVector(
  raw: RawPassenger,
  bundle: SerializedFittedModels,
): { engineered: EngineeredPassenger; vector: Float64Array } {
  const manifestCounts: ManifestCounts = {
    ticketCounts: bundle.manifestTicketCounts,
    surnameCounts: bundle.manifestSurnameCounts,
  };
  const eng = addManifestFeatures([raw], manifestCounts, bundle.ageMedians, bundle.fareBinEdges);
  const stats: TargetEncodingStats = {
    prior: bundle.prior,
    ticketStats: bundle.ticketTargetStats,
    surnameStats: bundle.surnameTargetStats,
  };
  const withTe = applyTargetEncoding(eng, stats, bundle.ticketAlpha, bundle.surnameAlpha, false)[0];
  const vec = transformMatrix([withTe], bundle)[0];
  return { engineered: withTe, vector: vec };
}
