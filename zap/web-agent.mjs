// DSH owns the picker and the visible transcript. The local runner owns private KV.
import { durableStream } from './web-responses.mjs';
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

export const name = 'inkling-zap-web';
export const inject = ['llm'];
export const provider = 'local-inkling-zap';
export const model = 'inkling-2-mini:zap';
export const baseURL = 'http://127.0.0.1:18269/v1';
const selected = o => o.provider === provider && o.model === model;
const local = file => fileURLToPath(new URL(file, import.meta.url));

export function apply(ctx) {
  let runner;
  function start() {
    if (runner) return runner.ready;
    const folder = mkdtempSync(join(tmpdir(), 'dsh-inkling-zap-'));
    const runDir = join(folder, 'run');
    const proc = spawn(local('./launch.sh'), [
      '--web-sessions', '--run-dir', runDir, '--port', new URL(baseURL).port,
      '--ttl', '1800', '--context-limit', '180224',
      '--memory-head', local('./study/results/autonomy/memory-head.npz'),
      '--desk-adapter', local('./study/results/focused-desk'),
    ], {stdio: ['ignore','ignore','inherit'], env: {...process.env, INKLING_ZAP_PARENT_PID: String(process.pid)}});
    const current = {proc, capability: null, closed: false};
    runner = current;
    proc.on('error', error => ctx.logger.warn('Inkling Zap startup: %s', error.message));
    proc.once('close', () => {
      current.closed = true;
      if (runner === current) runner = undefined;
      rmSync(folder, {recursive:true, force:true});
    });
    current.ready = (async () => {
      const until = Date.now() + 30000;
      while (!current.closed && Date.now() < until) {
        try {
          const capability = readFileSync(join(runDir, 'capability'), 'utf8').trim();
          const res = await fetch(baseURL + '/models', {
            headers: {Authorization: 'Bearer ' + capability}, signal: AbortSignal.timeout(1500),
          });
          if (res.ok && (await res.json()).data.some(item => item.id === model)) {
            current.capability = capability;
            return;
          }
        } catch { /* The private socket and capability become available during startup. */ }
        await sleep(100);
      }
      proc.kill();
      throw Error('The local Inkling Zap runner could not start on port ' + new URL(baseURL).port);
    })();
    return current.ready;
  }

  ctx.on('llm/stream', (options, next) => {
    if (!selected(options)) return next();
    return (async function* () {
      await start();
      options.signal?.throwIfAborted();
      yield* durableStream(options, baseURL, runner.capability, next);
    })();
  });

  ctx.on('llm-pi-ai/request-headers', (request, headers, next) => {
    const result = next();
    if (!selected(request)) return result;
    if (request.baseURL.replace(/\/$/, '') !== baseURL || !runner?.capability) {
      throw Error('Inkling Zap requires its private loopback runner');
    }
    result.set('Authorization', 'Bearer ' + runner.capability);
    if (request.purpose || !request.sessionId) result.set('X-Inkling-Auxiliary', '1');
    else result.set('X-Inkling-Chat', String(request.sessionId));
    return result;
  });
  ctx.on('dispose', () => runner?.proc.kill());
}
