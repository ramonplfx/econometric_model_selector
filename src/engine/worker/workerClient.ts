import * as Comlink from 'comlink';
import type { ProgressUpdate } from '../search/combinations';
import type { ArdlSearchConfig, Dataset, EstimationRunResult, OlsSearchConfig } from '../types';
import type { EstimationWorkerApi } from './estimationWorker';

export class EstimationWorkerClient {
  private worker: Worker | null = null;
  private proxy: Comlink.Remote<EstimationWorkerApi> | null = null;

  private ensureWorker(): Comlink.Remote<EstimationWorkerApi> {
    if (!this.worker || !this.proxy) {
      this.worker = new Worker(
        new URL('./estimationWorker.ts', import.meta.url),
        { type: 'module' },
      );
      this.proxy = Comlink.wrap<EstimationWorkerApi>(this.worker);
    }
    return this.proxy;
  }

  async run(
    dataset: Dataset,
    config: OlsSearchConfig | ArdlSearchConfig,
    onProgress?: (update: ProgressUpdate) => void,
  ): Promise<EstimationRunResult> {
    const api = this.ensureWorker();
    const proxiedCallback = onProgress ? Comlink.proxy(onProgress) : undefined;
    return api.estimate(dataset, config, proxiedCallback);
  }

  async cancel(): Promise<void> {
    if (this.proxy) {
      await this.proxy.cancel();
    }
  }

  terminate(): void {
    this.worker?.terminate();
    this.worker = null;
    this.proxy = null;
  }
}
