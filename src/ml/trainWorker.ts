import { runTitanicPipeline } from './pipeline.ts';
import type { ModelConfig, RawPassenger } from './types.ts';

interface TrainRequest {
  rawTrain: RawPassenger[];
  rawTest: RawPassenger[];
  config: ModelConfig;
  datasetSource: string;
}

self.onmessage = (event: MessageEvent<TrainRequest>) => {
  try {
    const { rawTrain, rawTest, config, datasetSource } = event.data;
    const artifact = runTitanicPipeline(rawTrain, rawTest, config, datasetSource, (progress) => {
      self.postMessage({ type: 'progress', payload: progress });
    });
    self.postMessage({ type: 'done', payload: artifact });
  } catch (err) {
    self.postMessage({
      type: 'error',
      payload: err instanceof Error ? err.message : 'Training failed.',
    });
  }
};
