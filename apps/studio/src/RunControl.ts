import { StopSignal, type PauseControl, type Value } from '@eidovel/core';

export type RunState = 'idle' | 'running' | 'paused' | 'waiting' | 'done' | 'stopped' | 'error';

/** Each run owns its gates, so stopping one can never resume the next run. */
export class RunControl implements PauseControl {
  private stopped = false;
  readonly abort = new AbortController();
  private paused = false;
  private firstGate = true;
  private release?: () => void;
  private input?: { resolve: (value: Value) => void; reject: (error: Error) => void };

  constructor(
    public stepping: boolean,
    private readonly setState: (state: RunState) => void,
  ) {}

  isStopped = () => this.stopped;

  async waitIfPaused() {
    // Let the first block highlight before pausing for the first Step press.
    if (this.stepping && !this.firstGate && !this.stopped) {
      this.paused = true;
      this.setState('paused');
    }
    this.firstGate = false;
    await this.waitBetweenEpochs();
  }

  async waitBetweenEpochs() {
    if (this.paused && !this.stopped) {
      await new Promise<void>((resolve) => {
        this.release = resolve;
      });
    }
  }

  pause() {
    if (this.stopped || this.input) return;
    this.paused = true;
    this.setState('paused');
  }

  resume(stepping: boolean) {
    if (this.stopped || this.input) return;
    this.stepping = stepping;
    this.paused = false;
    this.setState('running');
    this.release?.();
    this.release = undefined;
  }

  waitForInput() {
    if (this.stopped) return Promise.reject(new StopSignal());
    this.setState('waiting');
    return new Promise<Value>((resolve, reject) => {
      this.input = { resolve, reject };
    });
  }

  answer(value: Value) {
    if (!this.input || this.stopped) return;
    this.setState('running');
    this.input.resolve(value);
    this.input = undefined;
  }

  stop() {
    this.stopped = true;
    this.abort.abort();
    this.input?.reject(new StopSignal());
    this.input = undefined;
    this.release?.();
    this.release = undefined;
  }
}
