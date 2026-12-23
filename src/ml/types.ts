export type ModelName =
  | 'GradientBoosting'
  | 'RandomForest'
  | 'ExtraTrees'
  | 'XGBoost'
  | 'LogisticRegression';

export const MODEL_NAMES: ModelName[] = [
  'GradientBoosting',
  'RandomForest',
  'ExtraTrees',
  'XGBoost',
  'LogisticRegression',
];

export const MODEL_LABELS: Record<ModelName, string> = {
  GradientBoosting: 'Gradient Boosting',
  RandomForest: 'Random Forest',
  ExtraTrees: 'Extra Trees',
  XGBoost: 'XGBoost',
  LogisticRegression: 'Logistic Regression',
};

export const MODEL_SHORT_LABELS: Record<ModelName, string> = {
  GradientBoosting: 'GB',
  RandomForest: 'RF',
  ExtraTrees: 'ET',
  XGBoost: 'XGB',
  LogisticRegression: 'LR',
};

export const MODEL_COLORS: Record<ModelName, string> = {
  GradientBoosting: '#1E3A5F',
  RandomForest: '#0D6E6E',
  ExtraTrees: '#475569',
  XGBoost: '#B45309',
  LogisticRegression: '#6366F1',
};

export const DEFAULT_BLEND_WEIGHTS: Record<ModelName, number> = {
  GradientBoosting: 0.35,
  RandomForest: 0.2,
  ExtraTrees: 0.15,
  XGBoost: 0.2,
  LogisticRegression: 0.1,
};

export interface RawPassenger {
  PassengerId: number;
  Survived?: number | null;
  Pclass: number;
  Name: string;
  Sex: 'male' | 'female';
  Age: number | null;
  SibSp: number;
  Parch: number;
  Ticket: string;
  Fare: number | null;
  Cabin: string;
  Embarked: string;
}

export interface EngineeredPassenger {
  raw: RawPassenger;
  Surname: string;
  Title: string;
  FamilySize: number;
  IsAlone: number;
  FamilyType: 'Alone' | 'Small' | 'Large';
  Deck: string;
  CabinKnown: number;
  CabinCount: number;
  TicketPrefix: string;
  AgeMissing: number;
  FareMissing: number;
  FareLog: number;
  FarePerFamily: number;
  TicketGroupSize: number;
  SurnameGroupSize: number;
  FarePerTicketMember: number;
  AgeFilled: number;
  Child: number;
  Infant: number;
  Senior: number;
  AgeTimesClass: number;
  AgeBin: number;
  FareBin: number;
  PclassSex: string;
  AgeClass: string;
  SexPclassEmbarked: string;
  FamilyWomenChildren: number;
  Mother: number;
  TicketSurvivalRate: number;
  TicketKnownGroupN: number;
  SurnameSurvivalRate: number;
  SurnameKnownGroupN: number;
}

export interface MetricSummary {
  split: 'Stratified 5-fold' | 'Connected-group 5-fold';
  model: ModelName;
  accuracy: number;
  rocAuc: number;
  logLoss: number;
  precision: number;
  recall: number;
  f1: number;
  predictedSurvivors: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
}

export interface ConfusionCounts {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface FeatureImportanceEntry {
  feature: string;
  importance: number;
  group: 'Manifest' | 'Demographic' | 'Target Encoding' | 'Interaction' | 'Cabin & Ticket';
}

export interface GroupSurvivalStat {
  label: string;
  total: number;
  survived: number;
  rate: number;
}

export interface TrainPassengerRecord {
  id: number;
  split: 'train';
  raw: RawPassenger;
  survived: number;
  surname: string;
  title: string;
  deck: string;
  familySize: number;
  familyType: 'Alone' | 'Small' | 'Large';
  ticketGroupSize: number;
  surnameGroupSize: number;
  ageFilled: number;
  farePerTicketMember: number;
  ticketSurvivalRate: number;
  surnameSurvivalRate: number;
  oofStrat: Record<ModelName, number>;
  oofGroup: Record<ModelName, number>;
  groupId: number;
}

export interface TestPassengerRecord {
  id: number;
  split: 'test';
  raw: RawPassenger;
  surname: string;
  title: string;
  deck: string;
  familySize: number;
  familyType: 'Alone' | 'Small' | 'Large';
  ticketGroupSize: number;
  surnameGroupSize: number;
  ageFilled: number;
  farePerTicketMember: number;
  ticketSurvivalRate: number;
  surnameSurvivalRate: number;
  probs: Record<ModelName, number>;
}

export interface NotebookReferenceRow {
  split: 'Stratified 5-fold' | 'Connected-group 5-fold';
  model: ModelName;
  accuracy: number;
  rocAuc: number;
  logLoss: number;
  testSurvivors?: number;
}

export const NOTEBOOK_REFERENCE_RESULTS: NotebookReferenceRow[] = [
  { split: 'Stratified 5-fold', model: 'GradientBoosting', accuracy: 0.83726, rocAuc: 0.896, logLoss: 0.37965, testSurvivors: 150 },
  { split: 'Stratified 5-fold', model: 'RandomForest', accuracy: 0.84287, rocAuc: 0.89048, logLoss: 0.39002, testSurvivors: 159 },
  { split: 'Stratified 5-fold', model: 'ExtraTrees', accuracy: 0.80808, rocAuc: 0.86453, logLoss: 0.58774, testSurvivors: 173 },
  { split: 'Stratified 5-fold', model: 'XGBoost', accuracy: 0.84287, rocAuc: 0.88935, logLoss: 0.37831, testSurvivors: 152 },
  { split: 'Stratified 5-fold', model: 'LogisticRegression', accuracy: 0.83277, rocAuc: 0.88761, logLoss: 0.3956, testSurvivors: 146 },
  { split: 'Connected-group 5-fold', model: 'GradientBoosting', accuracy: 0.79574, rocAuc: 0.8467, logLoss: 0.43828 },
  { split: 'Connected-group 5-fold', model: 'RandomForest', accuracy: 0.81145, rocAuc: 0.86223, logLoss: 0.44381 },
  { split: 'Connected-group 5-fold', model: 'ExtraTrees', accuracy: 0.76768, rocAuc: 0.83138, logLoss: 0.71897 },
  { split: 'Connected-group 5-fold', model: 'XGBoost', accuracy: 0.80247, rocAuc: 0.84457, logLoss: 0.44576 },
  { split: 'Connected-group 5-fold', model: 'LogisticRegression', accuracy: 0.79349, rocAuc: 0.84509, logLoss: 0.46924 },
];

export const NOTEBOOK_REFERENCE_BLEND = {
  accuracyAt050: 0.84175,
  rocAuc: 0.89342,
  bestThreshold: 0.49,
  bestThresholdAccuracy: 0.844,
  testSurvivorsAt050: 148,
};

export interface ModelConfig {
  seed: number;
  ticketAlpha: number;
  surnameAlpha: number;
  gbEstimators: number;
  xgbEstimators: number;
  rfTrees: number;
  etTrees: number;
  lrC: number;
}

export const DEFAULT_MODEL_CONFIG: ModelConfig = {
  seed: 42,
  ticketAlpha: 2.5,
  surnameAlpha: 5.0,
  gbEstimators: 110,
  xgbEstimators: 120,
  rfTrees: 65,
  etTrees: 65,
  lrC: 0.7,
};

export interface SerializedTreeNode {
  f: number; // feature index (-1 for leaf)
  t: number; // threshold
  l: number; // left child index (-1 if leaf)
  r: number; // right child index (-1 if leaf)
  v: number; // leaf value (probability or log-odds delta)
}

export interface SerializedFittedModels {
  numericCols: string[];
  catCols: string[];
  featureNames: string[];
  numericMedians: number[];
  numericMeans: number[];
  numericStds: number[];
  catModes: string[];
  catVocabs: string[][];
  fareBinEdges: number[];
  prior: number;
  ageMedians: {
    tps: Record<string, number>;
    ts: Record<string, number>;
    ps: Record<string, number>;
    all: number;
  };
  manifestTicketCounts: Record<string, number>;
  manifestSurnameCounts: Record<string, number>;
  ticketTargetStats: Record<string, [number, number]>;
  surnameTargetStats: Record<string, [number, number]>;
  ticketAlpha: number;
  surnameAlpha: number;
  lrWeights: number[];
  lrBias: number;
  rfTrees: SerializedTreeNode[][];
  etTrees: SerializedTreeNode[][];
  gbInit: number;
  gbLr: number;
  gbTrees: SerializedTreeNode[][];
  xgbInit: number;
  xgbLr: number;
  xgbTrees: SerializedTreeNode[][];
}

export interface ModelArtifact {
  createdAt: string;
  durationMs: number;
  datasetSource: string;
  trainCount: number;
  testCount: number;
  manifestCount: number;
  survivalBaseRate: number;
  config: ModelConfig;
  cvMetrics: MetricSummary[];
  rocCurvesStrat: Record<ModelName, RocPoint[]>;
  rocCurvesGroup: Record<ModelName, RocPoint[]>;
  featureImportances: FeatureImportanceEntry[];
  lrCoefficients: { feature: string; weight: number; group: string }[];
  edaBreakdowns: {
    pclassSex: GroupSurvivalStat[];
    title: GroupSurvivalStat[];
    familyType: GroupSurvivalStat[];
    deck: GroupSurvivalStat[];
    embarked: GroupSurvivalStat[];
    ageBand: GroupSurvivalStat[];
    fareBand: GroupSurvivalStat[];
  };
  connectedGroupCount: number;
  largestGroupSize: number;
  trainRecords: TrainPassengerRecord[];
  testRecords: TestPassengerRecord[];
  fittedBundle: SerializedFittedModels;
}

export interface PassengerContribution {
  feature: string;
  valueLabel: string;
  impact: number; // log-odds contribution relative to average passenger
}

export interface LivePredictionResult {
  probabilities: Record<ModelName, number>;
  engineered: EngineeredPassenger;
  contributions: PassengerContribution[];
}
