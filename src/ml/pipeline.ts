import {
  addManifestFeatures,
  applyTargetEncoding,
  buildEdaBreakdowns,
  buildManifestCounts,
  buildSinglePassengerVector,
  classifyFeatureGroup,
  computeConnectedGroups,
  computeFareBinEdges,
  fitAgeMedians,
  fitPreprocessor,
  fitTargetEncoding,
  transformMatrix,
} from './features.ts';
import {
  computeClassificationStats,
  computeLogLoss,
  computeRocAuc,
  computeRocCurve,
} from './metrics.ts';
import {
  createRng,
  fitBoostedTrees,
  fitForest,
  fitLogisticRegression,
  predictBoosted,
  predictForest,
  predictLogistic,
} from './models.ts';
import {
  MODEL_NAMES,
  type FeatureImportanceEntry,
  type LivePredictionResult,
  type MetricSummary,
  type ModelArtifact,
  type ModelConfig,
  type ModelName,
  type PassengerContribution,
  type RawPassenger,
  type RocPoint,
  type SerializedFittedModels,
  type TestPassengerRecord,
  type TrainPassengerRecord,
} from './types.ts';

function makeStratifiedFolds(y: number[], k: number, seed: number): number[] {
  const rng = createRng(seed);
  const pos: number[] = [];
  const neg: number[] = [];
  for (let i = 0; i < y.length; i++) {
    if (y[i] === 1) pos.push(i);
    else neg.push(i);
  }
  const shuffle = (arr: number[]) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = arr[i];
      arr[i] = arr[j];
      arr[j] = t;
    }
  };
  shuffle(pos);
  shuffle(neg);
  const foldOf = new Array<number>(y.length).fill(0);
  pos.forEach((idx, i) => {
    foldOf[idx] = i % k;
  });
  neg.forEach((idx, i) => {
    foldOf[idx] = i % k;
  });
  return foldOf;
}

/**
 * Load-balanced GroupKFold matching sklearn.model_selection.GroupKFold behavior.
 */
function makeGroupFolds(groupIds: number[], k: number): number[] {
  const counts = new Map<number, number>();
  for (const g of groupIds) counts.set(g, (counts.get(g) ?? 0) + 1);
  const sortedGroups = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  const foldLoads = new Array<number>(k).fill(0);
  const groupToFold = new Map<number, number>();
  for (const [gid, size] of sortedGroups) {
    let bestFold = 0;
    for (let f = 1; f < k; f++) {
      if (foldLoads[f] < foldLoads[bestFold]) bestFold = f;
    }
    groupToFold.set(gid, bestFold);
    foldLoads[bestFold] += size;
  }
  return groupIds.map((g) => groupToFold.get(g) ?? 0);
}

function emptyOof(n: number): Record<ModelName, number[]> {
  return {
    GradientBoosting: new Array<number>(n).fill(0),
    RandomForest: new Array<number>(n).fill(0),
    ExtraTrees: new Array<number>(n).fill(0),
    XGBoost: new Array<number>(n).fill(0),
    LogisticRegression: new Array<number>(n).fill(0),
  };
}

function aggregateImportances(
  featureNames: string[],
  rawByModel: Record<ModelName, number[]>,
): FeatureImportanceEntry[] {
  const d = featureNames.length;
  // Aggregate one-hot encoded categorical importances back to their base column name for readability
  const baseScores = new Map<string, number>();
  const weights: Record<ModelName, number> = {
    GradientBoosting: 0.35,
    RandomForest: 0.25,
    ExtraTrees: 0.15,
    XGBoost: 0.25,
    LogisticRegression: 0,
  };

  for (let j = 0; j < d; j++) {
    const rawName = featureNames[j];
    const baseName = rawName.includes('=') ? rawName.split('=')[0] : rawName;
    let score = 0;
    for (const m of ['GradientBoosting', 'RandomForest', 'ExtraTrees', 'XGBoost'] as ModelName[]) {
      score += weights[m] * (rawByModel[m][j] ?? 0);
    }
    baseScores.set(baseName, (baseScores.get(baseName) ?? 0) + score);
  }

  return [...baseScores.entries()]
    .map(([feature, importance]) => ({
      feature,
      importance: Number(importance.toFixed(5)),
      group: classifyFeatureGroup(feature),
    }))
    .sort((a, b) => b.importance - a.importance)
    .slice(0, 18);
}

export interface PipelineProgress {
  phase: string;
  progress: number; // 0..100
}

export function runTitanicPipeline(
  rawTrain: RawPassenger[],
  rawTest: RawPassenger[],
  config: ModelConfig,
  datasetSource = 'Kaggle Titanic Manifest (train.csv · 891, test.csv · 418)',
  onProgress?: (p: PipelineProgress) => void,
): ModelArtifact {
  const started = Date.now();
  const y = rawTrain.map((r) => (r.Survived === 1 ? 1 : 0));
  const manifest = [...rawTrain, ...rawTest];
  const manifestCounts = buildManifestCounts(manifest);

  const { groupIds, groupCount, largestGroupSize } = computeConnectedGroups(rawTrain);
  const stratFoldOf = makeStratifiedFolds(y, 5, config.seed);
  const groupFoldOf = makeGroupFolds(groupIds, 5);

  const oofStrat = emptyOof(rawTrain.length);
  const oofGroup = emptyOof(rawTrain.length);

  const runCv = (
    foldOf: number[],
    targetOof: Record<ModelName, number[]>,
    label: 'Stratified 5-fold' | 'Connected-group 5-fold',
    baseProgress: number,
  ) => {
    for (let fold = 0; fold < 5; fold++) {
      onProgress?.({
        phase: `${label}: fold ${fold + 1} of 5`,
        progress: Math.round(baseProgress + (fold / 5) * 38),
      });
      const trIdx: number[] = [];
      const vaIdx: number[] = [];
      for (let i = 0; i < rawTrain.length; i++) {
        if (foldOf[i] === fold) vaIdx.push(i);
        else trIdx.push(i);
      }
      const trRows = trIdx.map((i) => rawTrain[i]);
      const trY = trIdx.map((i) => y[i]);
      const vaRows = vaIdx.map((i) => rawTrain[i]);

      const ageMedians = fitAgeMedians(trRows);
      const fareEdges = computeFareBinEdges(trRows, 5);
      const trEngBase = addManifestFeatures(trRows, manifestCounts, ageMedians, fareEdges);
      const vaEngBase = addManifestFeatures(vaRows, manifestCounts, ageMedians, fareEdges);

      const teStats = fitTargetEncoding(trEngBase, trY);
      const trEng = applyTargetEncoding(
        trEngBase,
        teStats,
        config.ticketAlpha,
        config.surnameAlpha,
        true,
        trY,
      );
      const vaEng = applyTargetEncoding(
        vaEngBase,
        teStats,
        config.ticketAlpha,
        config.surnameAlpha,
        false,
      );

      const prep = fitPreprocessor(trEng);
      const Xtr = transformMatrix(trEng, prep);
      const Xva = transformMatrix(vaEng, prep);

      const lr = fitLogisticRegression(Xtr, trY, config.lrC);
      const rf = fitForest(Xtr, trY, config.rfTrees, false, config.seed + fold * 13);
      const et = fitForest(Xtr, trY, config.etTrees, true, config.seed + 100 + fold * 17);
      const gb = fitBoostedTrees(Xtr, trY, {
        nEstimators: config.gbEstimators,
        learningRate: 0.048,
        maxDepth: 2,
        minSamplesLeaf: 5,
        minChildWeight: 1.0,
        regLambda: 1.5,
        subsample: 0.9,
        colsampleBytree: 0.85,
        seed: config.seed + 200 + fold * 19,
      });
      const xgb = fitBoostedTrees(Xtr, trY, {
        nEstimators: config.xgbEstimators,
        learningRate: 0.052,
        maxDepth: 2,
        minSamplesLeaf: 4,
        minChildWeight: 3.0,
        regLambda: 5.5,
        subsample: 0.85,
        colsampleBytree: 0.85,
        seed: config.seed + 300 + fold * 23,
      });

      for (let i = 0; i < vaIdx.length; i++) {
        const origIdx = vaIdx[i];
        const xv = Xva[i];
        targetOof.LogisticRegression[origIdx] = predictLogistic(lr, xv);
        targetOof.RandomForest[origIdx] = predictForest(rf.trees, xv);
        targetOof.ExtraTrees[origIdx] = predictForest(et.trees, xv);
        targetOof.GradientBoosting[origIdx] = predictBoosted(gb.init, gb.learningRate, gb.trees, xv);
        targetOof.XGBoost[origIdx] = predictBoosted(xgb.init, xgb.learningRate, xgb.trees, xv);
      }
    }
  };

  runCv(stratFoldOf, oofStrat, 'Stratified 5-fold', 5);
  runCv(groupFoldOf, oofGroup, 'Connected-group 5-fold', 43);

  onProgress?.({ phase: 'Fitting full-data ensemble on 891 passengers', progress: 84 });

  // Full-data fit (test labels are never accessed)
  const fullAgeMedians = fitAgeMedians(rawTrain);
  const fullFareEdges = computeFareBinEdges(rawTrain, 5);
  const fullTrBase = addManifestFeatures(rawTrain, manifestCounts, fullAgeMedians, fullFareEdges);
  const fullTeBase = addManifestFeatures(rawTest, manifestCounts, fullAgeMedians, fullFareEdges);
  const fullTeStats = fitTargetEncoding(fullTrBase, y);
  const fullTrEng = applyTargetEncoding(
    fullTrBase,
    fullTeStats,
    config.ticketAlpha,
    config.surnameAlpha,
    true,
    y,
  );
  const fullTeEng = applyTargetEncoding(
    fullTeBase,
    fullTeStats,
    config.ticketAlpha,
    config.surnameAlpha,
    false,
  );

  const fullPrep = fitPreprocessor(fullTrEng);
  const XFull = transformMatrix(fullTrEng, fullPrep);
  const XTest = transformMatrix(fullTeEng, fullPrep);

  const fullLr = fitLogisticRegression(XFull, y, config.lrC);
  const fullRf = fitForest(XFull, y, config.rfTrees, false, config.seed);
  const fullEt = fitForest(XFull, y, config.etTrees, true, config.seed + 100);
  const fullGb = fitBoostedTrees(XFull, y, {
    nEstimators: config.gbEstimators,
    learningRate: 0.048,
    maxDepth: 2,
    minSamplesLeaf: 5,
    minChildWeight: 1.0,
    regLambda: 1.5,
    subsample: 0.9,
    colsampleBytree: 0.85,
    seed: config.seed + 200,
  });
  const fullXgb = fitBoostedTrees(XFull, y, {
    nEstimators: config.xgbEstimators,
    learningRate: 0.052,
    maxDepth: 2,
    minSamplesLeaf: 4,
    minChildWeight: 3.0,
    regLambda: 5.5,
    subsample: 0.85,
    colsampleBytree: 0.85,
    seed: config.seed + 300,
  });

  const testProbs: Record<ModelName, number[]> = {
    GradientBoosting: XTest.map((x) => predictBoosted(fullGb.init, fullGb.learningRate, fullGb.trees, x)),
    RandomForest: XTest.map((x) => predictForest(fullRf.trees, x)),
    ExtraTrees: XTest.map((x) => predictForest(fullEt.trees, x)),
    XGBoost: XTest.map((x) => predictBoosted(fullXgb.init, fullXgb.learningRate, fullXgb.trees, x)),
    LogisticRegression: XTest.map((x) => predictLogistic(fullLr, x)),
  };

  const cvMetrics: MetricSummary[] = [];
  const rocCurvesStrat = {} as Record<ModelName, RocPoint[]>;
  const rocCurvesGroup = {} as Record<ModelName, RocPoint[]>;

  for (const name of MODEL_NAMES) {
    const sStats = computeClassificationStats(y, oofStrat[name], 0.5);
    const sTestSurvivors = testProbs[name].filter((p) => p >= 0.5).length;
    cvMetrics.push({
      split: 'Stratified 5-fold',
      model: name,
      accuracy: Number(sStats.accuracy.toFixed(5)),
      rocAuc: Number(computeRocAuc(y, oofStrat[name]).toFixed(5)),
      logLoss: Number(computeLogLoss(y, oofStrat[name]).toFixed(5)),
      precision: Number(sStats.precision.toFixed(5)),
      recall: Number(sStats.recall.toFixed(5)),
      f1: Number(sStats.f1.toFixed(5)),
      predictedSurvivors: sTestSurvivors,
    });
    rocCurvesStrat[name] = computeRocCurve(y, oofStrat[name]);

    const gStats = computeClassificationStats(y, oofGroup[name], 0.5);
    cvMetrics.push({
      split: 'Connected-group 5-fold',
      model: name,
      accuracy: Number(gStats.accuracy.toFixed(5)),
      rocAuc: Number(computeRocAuc(y, oofGroup[name]).toFixed(5)),
      logLoss: Number(computeLogLoss(y, oofGroup[name]).toFixed(5)),
      precision: Number(gStats.precision.toFixed(5)),
      recall: Number(gStats.recall.toFixed(5)),
      f1: Number(gStats.f1.toFixed(5)),
      predictedSurvivors: sTestSurvivors,
    });
    rocCurvesGroup[name] = computeRocCurve(y, oofGroup[name]);
  }

  const featureImportances = aggregateImportances(fullPrep.featureNames, {
    GradientBoosting: fullGb.importances,
    RandomForest: fullRf.importances,
    ExtraTrees: fullEt.importances,
    XGBoost: fullXgb.importances,
    LogisticRegression: new Array<number>(fullPrep.featureNames.length).fill(0),
  });

  const lrCoefficients = fullPrep.featureNames
    .map((feature, idx) => ({
      feature,
      weight: Number(fullLr.weights[idx].toFixed(4)),
      group: classifyFeatureGroup(feature.split('=')[0]),
    }))
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
    .slice(0, 18);

  const round4 = (v: number) => Number(v.toFixed(4));

  const trainRecords: TrainPassengerRecord[] = rawTrain.map((raw, i) => ({
    id: raw.PassengerId,
    split: 'train',
    raw,
    survived: y[i],
    surname: fullTrEng[i].Surname,
    title: fullTrEng[i].Title,
    deck: fullTrEng[i].Deck,
    familySize: fullTrEng[i].FamilySize,
    familyType: fullTrEng[i].FamilyType,
    ticketGroupSize: fullTrEng[i].TicketGroupSize,
    surnameGroupSize: fullTrEng[i].SurnameGroupSize,
    ageFilled: Number(fullTrEng[i].AgeFilled.toFixed(1)),
    farePerTicketMember: Number(fullTrEng[i].FarePerTicketMember.toFixed(2)),
    ticketSurvivalRate: round4(fullTrEng[i].TicketSurvivalRate),
    surnameSurvivalRate: round4(fullTrEng[i].SurnameSurvivalRate),
    oofStrat: {
      GradientBoosting: round4(oofStrat.GradientBoosting[i]),
      RandomForest: round4(oofStrat.RandomForest[i]),
      ExtraTrees: round4(oofStrat.ExtraTrees[i]),
      XGBoost: round4(oofStrat.XGBoost[i]),
      LogisticRegression: round4(oofStrat.LogisticRegression[i]),
    },
    oofGroup: {
      GradientBoosting: round4(oofGroup.GradientBoosting[i]),
      RandomForest: round4(oofGroup.RandomForest[i]),
      ExtraTrees: round4(oofGroup.ExtraTrees[i]),
      XGBoost: round4(oofGroup.XGBoost[i]),
      LogisticRegression: round4(oofGroup.LogisticRegression[i]),
    },
    groupId: groupIds[i],
  }));

  const testRecords: TestPassengerRecord[] = rawTest.map((raw, i) => ({
    id: raw.PassengerId,
    split: 'test',
    raw,
    surname: fullTeEng[i].Surname,
    title: fullTeEng[i].Title,
    deck: fullTeEng[i].Deck,
    familySize: fullTeEng[i].FamilySize,
    familyType: fullTeEng[i].FamilyType,
    ticketGroupSize: fullTeEng[i].TicketGroupSize,
    surnameGroupSize: fullTeEng[i].SurnameGroupSize,
    ageFilled: Number(fullTeEng[i].AgeFilled.toFixed(1)),
    farePerTicketMember: Number(fullTeEng[i].FarePerTicketMember.toFixed(2)),
    ticketSurvivalRate: round4(fullTeEng[i].TicketSurvivalRate),
    surnameSurvivalRate: round4(fullTeEng[i].SurnameSurvivalRate),
    probs: {
      GradientBoosting: round4(testProbs.GradientBoosting[i]),
      RandomForest: round4(testProbs.RandomForest[i]),
      ExtraTrees: round4(testProbs.ExtraTrees[i]),
      XGBoost: round4(testProbs.XGBoost[i]),
      LogisticRegression: round4(testProbs.LogisticRegression[i]),
    },
  }));

  const fittedBundle: SerializedFittedModels = {
    numericCols: fullPrep.numericCols,
    catCols: fullPrep.catCols,
    featureNames: fullPrep.featureNames,
    numericMedians: fullPrep.numericMedians.map((v) => Number(v.toFixed(5))),
    numericMeans: fullPrep.numericMeans.map((v) => Number(v.toFixed(5))),
    numericStds: fullPrep.numericStds.map((v) => Number(v.toFixed(5))),
    catModes: fullPrep.catModes,
    catVocabs: fullPrep.catVocabs,
    fareBinEdges: fullFareEdges,
    prior: Number(fullTeStats.prior.toFixed(5)),
    ageMedians: fullAgeMedians,
    manifestTicketCounts: manifestCounts.ticketCounts,
    manifestSurnameCounts: manifestCounts.surnameCounts,
    ticketTargetStats: fullTeStats.ticketStats,
    surnameTargetStats: fullTeStats.surnameStats,
    ticketAlpha: config.ticketAlpha,
    surnameAlpha: config.surnameAlpha,
    lrWeights: fullLr.weights.map((v) => Number(v.toFixed(5))),
    lrBias: Number(fullLr.bias.toFixed(5)),
    rfTrees: fullRf.trees,
    etTrees: fullEt.trees,
    gbInit: Number(fullGb.init.toFixed(5)),
    gbLr: fullGb.learningRate,
    gbTrees: fullGb.trees,
    xgbInit: Number(fullXgb.init.toFixed(5)),
    xgbLr: fullXgb.learningRate,
    xgbTrees: fullXgb.trees,
  };

  onProgress?.({ phase: 'Validation complete', progress: 100 });

  return {
    createdAt: new Date().toISOString(),
    durationMs: Date.now() - started,
    datasetSource,
    trainCount: rawTrain.length,
    testCount: rawTest.length,
    manifestCount: manifest.length,
    survivalBaseRate: Number((y.reduce<number>((a, v) => a + v, 0) / Math.max(1, y.length)).toFixed(5)),
    config,
    cvMetrics,
    rocCurvesStrat,
    rocCurvesGroup,
    featureImportances,
    lrCoefficients,
    edaBreakdowns: buildEdaBreakdowns(fullTrEng, y),
    connectedGroupCount: groupCount,
    largestGroupSize,
    trainRecords,
    testRecords,
    fittedBundle,
  };
}

export function predictSinglePassenger(
  raw: RawPassenger,
  bundle: SerializedFittedModels,
): LivePredictionResult {
  const { engineered, vector } = buildSinglePassengerVector(raw, bundle);
  const probabilities: Record<ModelName, number> = {
    LogisticRegression: predictLogistic(
      { weights: bundle.lrWeights, bias: bundle.lrBias },
      vector,
    ),
    RandomForest: predictForest(bundle.rfTrees, vector),
    ExtraTrees: predictForest(bundle.etTrees, vector),
    GradientBoosting: predictBoosted(bundle.gbInit, bundle.gbLr, bundle.gbTrees, vector),
    XGBoost: predictBoosted(bundle.xgbInit, bundle.xgbLr, bundle.xgbTrees, vector),
  };

  // Group Logistic Regression feature contributions back to human-readable passenger attributes
  const groupedImpacts = new Map<string, number>();
  for (let j = 0; j < bundle.featureNames.length; j++) {
    const fName = bundle.featureNames[j];
    const contrib = bundle.lrWeights[j] * vector[j];
    if (Math.abs(contrib) < 0.005) continue;
    const base = fName.includes('=') ? fName.split('=')[0] : fName;
    groupedImpacts.set(base, (groupedImpacts.get(base) ?? 0) + contrib);
  }

  const labelFor = (key: string): string => {
    switch (key) {
      case 'Sex': return raw.Sex === 'female' ? 'Female' : 'Male';
      case 'Pclass': return `Class ${raw.Pclass}`;
      case 'PclassSex': return `Class ${raw.Pclass} · ${raw.Sex}`;
      case 'Title': return engineered.Title;
      case 'AgeFilled': return `${engineered.AgeFilled.toFixed(1)} yrs`;
      case 'AgeTimesClass': return `${engineered.AgeTimesClass.toFixed(0)} (Age × Class)`;
      case 'FamilySize': return `${engineered.FamilySize} aboard (${engineered.FamilyType})`;
      case 'FamilyType': return engineered.FamilyType;
      case 'Deck': return engineered.Deck === 'U' ? 'Unknown deck' : `Deck ${engineered.Deck}`;
      case 'CabinKnown': return engineered.CabinKnown ? 'Cabin recorded' : 'Cabin unrecorded';
      case 'FareLog':
      case 'FareNum': return `£${(raw.Fare ?? 0).toFixed(2)}`;
      case 'FarePerTicketMember': return `£${engineered.FarePerTicketMember.toFixed(2)} / member`;
      case 'TicketSurvivalRate': return `${(engineered.TicketSurvivalRate * 100).toFixed(0)}% (n=${engineered.TicketKnownGroupN})`;
      case 'SurnameSurvivalRate': return `${(engineered.SurnameSurvivalRate * 100).toFixed(0)}% (n=${engineered.SurnameKnownGroupN})`;
      case 'Embarked': return raw.Embarked || 'Unknown';
      case 'SexPclassEmbarked': return `${raw.Sex} · Class ${raw.Pclass} · ${raw.Embarked || 'U'}`;
      case 'AgeClass': return `Class ${raw.Pclass} · ${engineered.Title}`;
      case 'TicketGroupSize': return `${engineered.TicketGroupSize} on ticket`;
      case 'SurnameGroupSize': return `${engineered.SurnameGroupSize} share surname`;
      default: return key;
    }
  };

  const contributions: PassengerContribution[] = [...groupedImpacts.entries()]
    .map(([feature, impact]) => ({
      feature,
      valueLabel: labelFor(feature),
      impact: Number(impact.toFixed(4)),
    }))
    .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
    .slice(0, 10);

  return { probabilities, engineered, contributions };
}
