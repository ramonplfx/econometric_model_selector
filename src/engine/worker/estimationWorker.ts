import * as Comlink from 'comlink';
import { runEstimation, type ProgressUpdate } from '../search/combinations';
import type {
  ArdlSearchConfig,
  Dataset,
  EstimationRunResult,
  OlsSearchConfig,
} from '../types';

let cancelled = false;

const workerApi = {
  cancel() {
    cancelled = true;
  },
  estimate(
    dataset: Dataset,
    config: OlsSearchConfig | ArdlSearchConfig,
    onProgress?: (update: ProgressUpdate) => void,
  ): EstimationRunResult {
    cancelled = false;
    return runEstimation(dataset, config, onProgress, () => cancelled);
  },
};

export type EstimationWorkerApi = typeof workerApi;

Comlink.expose(workerApi);
