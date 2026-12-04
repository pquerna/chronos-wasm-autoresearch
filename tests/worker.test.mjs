import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {createWorker} from '../worker/handler.mjs';

const env = {
  ARTIFACTS: { async get() { assert.fail('invalid requests must not load the model'); } },
};
const ctx = { waitUntil() {} };
const worker = createWorker(null, null);
const call = (path, init) => worker.fetch(new Request(`http://localhost${path}`, init), env, ctx);
const post = (body, headers = {'content-type': 'application/json'}) => call('/forecast', {method: 'POST', body, headers});

test('liveness, paths, and methods', async () => {
  assert.deepEqual(await (await call('/health')).json(), {status: 'ok'});
  assert.equal((await call('/')).status, 404);
  const response = await call('/forecast');
  assert.equal(response.status, 405);
  assert.equal(response.headers.get('allow'), 'POST');
});

test('accepts only bounded univariate input (1..8192 context, 1..1024 horizon, >=1 observed)', async () => {
  assert.equal((await post('{}', {})).status, 415);
  for (const input of [
    null,
    [],
    {},
    {history: [], horizon: 1},
    {history: Array(8193).fill(1), horizon: 1},
    {history: Array(16).fill(null), horizon: 7},
    {history: Array(16).fill('1'), horizon: 1},
    {history: Array(16).fill(1e80), horizon: 1},
    {history: Array(16).fill(0), horizon: false},
    {history: Array(16).fill(0), horizon: 0},
    {history: Array(16).fill(0), horizon: 1025},
    {history: Array(16).fill(0), horizon: 2.5},
    {history: Array(16).fill(0), horizon: 7, covariates: []},
  ]) {
    assert.equal((await post(JSON.stringify(input))).status, 400, JSON.stringify(input));
  }
  assert.equal((await post('{')).status, 400);
  assert.equal((await post(new Uint8Array([0xc0, 0x80]))).status, 400);
});

test('enforces the 256 KiB body limit independent of Content-Length', async () => {
  let sent = 0;
  const body = new ReadableStream({
    pull(controller) {
      if (++sent <= 130) controller.enqueue(new Uint8Array(2048).fill(32));
      else controller.close();
    },
  });
  const response = await call('/forecast', {method: 'POST', body, duplex: 'half', headers: {'content-type': 'application/json'}});
  assert.equal(response.status, 413);
});

test('WASM ABI rejects uninitialized forecasts and bad artifacts', async () => {
  const wasm = await fs.readFile(new URL('../worker/generated/engine.wasm', import.meta.url));
  const {instance: {exports: e}} = await WebAssembly.instantiate(wasm);
  assert.equal(e.forecast(16, 1), 0);
  assert.equal(e.reserve_weights(0), 0);
  assert.equal(e.reserve_weights(109 * 1024 * 1024), 0);
  assert.ok(e.reserve_weights(16));
  assert.equal(e.reserve_weights(16), 0);
  assert.equal(e.finish_weights(), 0);
});
