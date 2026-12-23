import fs from 'node:fs';
import path from 'node:path';
import { parseTitanicCsv } from '../src/ml/csv.ts';
import { blendProbabilities, computeAccuracy, computeRocAuc } from '../src/ml/metrics.ts';
import { runTitanicPipeline } from '../src/ml/pipeline.ts';
import { DEFAULT_BLEND_WEIGHTS, DEFAULT_MODEL_CONFIG } from '../src/ml/types.ts';

const trainCsv = fs.readFileSync(path.resolve('src/data/train.csv'), 'utf-8');
const testCsv = fs.readFileSync(path.resolve('src/data/test.csv'), 'utf-8');

const rawTrain = parseTitanicCsv(trainCsv, true);
const rawTest = parseTitanicCsv(testCsv, false);

console.log(`Loaded ${rawTrain.length} train passengers, ${rawTest.length} test passengers.`);

const artifact = runTitanicPipeline(
  rawTrain,
  rawTest,
  DEFAULT_MODEL_CONFIG,
  'Kaggle Titanic Manifest (train.csv · 891, test.csv · 418)',
  (p) => console.log(`[${p.progress}%] ${p.phase}`),
);

console.log('\nVALIDATION SUMMARY');
for (const row of artifact.cvMetrics) {
  console.log(
    `${row.split.padEnd(23)} ${row.model.padEnd(20)} acc=${row.accuracy.toFixed(5)} auc=${row.rocAuc.toFixed(5)} logloss=${row.logLoss.toFixed(5)} test_surv=${row.predictedSurvivors}`,
  );
}

const y = artifact.trainRecords.map((r) => r.survived);
const blendOof = blendProbabilities(
  artifact.trainRecords.map((r) => r.oofStrat),
  DEFAULT_BLEND_WEIGHTS,
);
const blendTest = blendProbabilities(
  artifact.testRecords.map((r) => r.probs),
  DEFAULT_BLEND_WEIGHTS,
);
console.log(
  `\nSTRATIFIED OOF BLEND  acc@0.50=${computeAccuracy(y, blendOof, 0.5).toFixed(5)} auc=${computeRocAuc(y, blendOof).toFixed(5)} test_surv=${blendTest.filter((p) => p >= 0.5).length}`,
);
console.log(`Total runtime: ${artifact.durationMs} ms`);

const outPath = path.resolve('src/data/defaultArtifact.json');
fs.writeFileSync(outPath, JSON.stringify(artifact));
const stats = fs.statSync(outPath);
console.log(`Wrote ${outPath} (${(stats.size / 1024).toFixed(1)} KB)`);
