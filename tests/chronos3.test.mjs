import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {
  createChronos3Worker,
  createChronos3FrontWorker,
  createChronos3BackWorker,
  QUANTILES_103,
  WORKERS_AI_EMBED_MODEL,
} from '../worker/chronos3-handler.mjs';

const ctx = {waitUntil() {}};
const neverLoadEnv = {
  ARTIFACTS: {async get() { assert.fail('invalid requests must not load the model'); }},
};

test('Chronos-3 worker validates paths, methods, and request payloads before loading weights', async () => {
  const worker = createChronos3Worker(null, {model: 'amazon/chronos-3-mini', variant: 'mini', format: 'C3EDGE01'});
  const call = (path, init, env = neverLoadEnv) => worker.fetch(new Request(`http://localhost${path}`, init), env, ctx);
  const post = (body, headers = {'content-type': 'application/json'}) =>
    call('/forecast', {method: 'POST', body, headers});

  const health = await (await call('/health')).json();
  assert.equal(health.status, 'ok');
  assert.equal(health.variant, 'mini');
  assert.equal((await call('/')).status, 404);
  const getForecast = await call('/forecast');
  assert.equal(getForecast.status, 405);
  assert.equal(getForecast.headers.get('allow'), 'POST');

  assert.equal((await post('{}', {})).status, 415);
  for (const bad of [
    null,
    [],
    {},
    {history: [], horizon: 1},
    {history: [null, null], horizon: 4},
    {history: [1, 2], horizon: 0},
    {history: [1, 2], horizon: 1025},
    {history: [1, 2], series: [[1, 2]], horizon: 4},
    {series: [[1, 2], [3]], horizon: 4},
    {series: [[1, 2]], targets: 2, horizon: 4},
    {series: [[1, 2], [3, 4]], targets: 2, horizon: 600},
    {history: [1, 2], horizon: 4, quantiles: [0.5, 0.1]},
    {history: [1, 2], horizon: 4, mode: 'turbo'},
    {history: [1, 2], horizon: 4, steering: {statements: [{type: 'unknown', sentence: 'hi'}]}},
    {history: [1, 2], horizon: 4, unknown_field: true},
    // Cap parity with engine/src/chronos3.rs (MAX_ROWS=8, MAX_TEXT_SLOTS=42, MAX_TOTAL_TEXT_VECS=96, MAX_ROW_TOKENS=768)
    {series: Array.from({length: 9}, () => [1, 2, 3, 4]), horizon: 4},
    {history: [1, 2, 3, 4], horizon: 4, steering: {embeds: [{slots: 42, f16_b64: Buffer.alloc(42 * 1024 * 2).toString('base64')}]}},
    {
      series: [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]],
      horizon: 4,
      steering: {
        embeds: [
          {slots: 33, f16_b64: Buffer.alloc(33 * 1024 * 2).toString('base64')},
          {slots: 32, f16_b64: Buffer.alloc(32 * 1024 * 2).toString('base64')},
          {slots: 32, f16_b64: Buffer.alloc(32 * 1024 * 2).toString('base64')},
        ],
      },
    },
    {
      series: Array.from({length: 7}, () => [1, 2, 3, 4]),
      horizon: 4,
      steering: {
        statements: [
          {type: 'spike', sentence: 'First spike'},
          {type: 'jump', sentence: 'Second jump'},
        ],
      },
    },
    {series: Array.from({length: 8}, () => Array.from({length: 2048}, (_, i) => i + 1)), horizon: 4},
  ]) {
    assert.equal((await post(JSON.stringify(bad))).status, 400, JSON.stringify(bad));
  }

  // Natural-language steering without AI binding returns 503 cleanly
  const noAi = await post(JSON.stringify({
    history: [1, 2, 3, 4],
    horizon: 4,
    steering: {text: 'Traffic spikes tomorrow'},
  }));
  assert.equal(noAi.status, 503);
});

test('Chronos-3 back shard rejects invalid paths and malformed handoff payloads', async () => {
  const back = createChronos3BackWorker(null, {model: 'amazon/chronos-3-small', variant: 'small-back', format: 'C3EDGE01'});
  const call = (path, init) => back.fetch(new Request(`http://localhost${path}`, init), neverLoadEnv, ctx);

  assert.equal((await (await call('/health')).json()).status, 'ok');
  assert.equal((await call('/forecast')).status, 404);
  assert.equal((await call('/shard')).status, 405);
  assert.equal((await call('/shard', {method: 'POST', body: new Uint8Array(10)})).status, 400);
  assert.equal((await call('/shard', {method: 'POST', body: new Uint8Array(64)})).status, 400);
});

test('All three Chronos-3 WASM binaries enforce expected weight sizes and ABI guards', async () => {
  const specs = [
    ['engine-c3-mini.wasm', 1, 50_243_656],
    ['engine-c3-small-front.wasm', 2, 84_939_952],
    ['engine-c3-small-back.wasm', 3, 84_390_056],
  ];
  for (const [file, expectedVid, expectedBytes] of specs) {
    const wasm = await fs.readFile(new URL(`../worker/generated/${file}`, import.meta.url));
    const {instance: {exports: e}} = await WebAssembly.instantiate(wasm);
    assert.equal(e.variant_id(), expectedVid, file);
    assert.equal(e.expected_weight_bytes(), expectedBytes, file);
    assert.equal(e.reserve_weights(0), 0, file);
    assert.equal(e.reserve_weights(16), 0, file);
    assert.equal(e.finish_weights(), 0, file);
    assert.equal(e.run_forecast(1, 1, 16, 4, 0, 0), 0, file);
    assert.equal(e.run_forecast_accurate(1, 1, 16, 4), 0, file);
    assert.equal(e.run_back(64), 0, file);
  }
});

function makeDiskEnv(extra = {}) {
  return {
    LOCAL_DIAGNOSTICS: '1',
    ARTIFACT_DISK: {
      async fetch(url) {
        const key = new URL(url).pathname.replace(/^\/+/, '');
        const binPath = new URL(`../.cache/artifacts/${key}`, import.meta.url);
        const bytes = await fs.readFile(binPath);
        return new Response(bytes, {headers: {'content-length': String(bytes.byteLength)}});
      },
    },
    ...extra,
  };
}

test('Chronos-3 mini (1-Worker) and small (2-Worker Service Binding) run all modes within 96 MB cap', async (t) => {
  const miniMetaPath = new URL('../worker/generated/artifact-c3-mini.json', import.meta.url);
  const frontMetaPath = new URL('../worker/generated/artifact-c3-small-front.json', import.meta.url);
  const backMetaPath = new URL('../worker/generated/artifact-c3-small-back.json', import.meta.url);
  if (!existsSync(miniMetaPath) || !existsSync(frontMetaPath) || !existsSync(backMetaPath)) {
    t.skip('Chronos-3 artifact metadata not present (run model/pack_chronos3.py locally)');
    return;
  }
  const miniMeta = JSON.parse(await fs.readFile(miniMetaPath, 'utf8'));
  const frontMeta = JSON.parse(await fs.readFile(frontMetaPath, 'utf8'));
  const backMeta = JSON.parse(await fs.readFile(backMetaPath, 'utf8'));
  for (const m of [miniMeta, frontMeta, backMeta]) {
    if (!existsSync(new URL(`../.cache/artifacts/${m.key}`, import.meta.url))) {
      t.skip(`Packed artifact ${m.key} not present in .cache/artifacts/`);
      return;
    }
  }

  const [miniMod, frontMod, backMod] = await Promise.all([
    WebAssembly.compile(await fs.readFile(new URL('../worker/generated/engine-c3-mini.wasm', import.meta.url))),
    WebAssembly.compile(await fs.readFile(new URL('../worker/generated/engine-c3-small-front.wasm', import.meta.url))),
    WebAssembly.compile(await fs.readFile(new URL('../worker/generated/engine-c3-small-back.wasm', import.meta.url))),
  ]);

  let aiCalls = 0;
  const mockAI = {
    async run(model, {text}) {
      assert.equal(model, WORKERS_AI_EMBED_MODEL);
      aiCalls += 1;
      const data = text.map((_, idx) => {
        const v = new Array(1024).fill(0);
        v[idx % 1024] = 1.0;
        return v;
      });
      return {shape: [text.length, 1024], data};
    },
  };

  const miniWorker = createChronos3Worker(miniMod, miniMeta);
  const backWorker = createChronos3BackWorker(backMod, backMeta);
  const frontWorker = createChronos3FrontWorker(frontMod, frontMeta);

  const backEnv = makeDiskEnv();
  const miniEnv = makeDiskEnv({AI: mockAI});
  const frontEnv = makeDiskEnv({
    AI: mockAI,
    CHRONOS_BACK: {
      fetch(url, init) {
        return backWorker.fetch(new Request(url, init), backEnv, ctx);
      },
    },
  });

  const post = (worker, env, payload) =>
    worker.fetch(
      new Request('http://localhost/forecast', {
        method: 'POST',
        headers: {'content-type': 'application/json'},
        body: JSON.stringify(payload),
      }),
      env,
      ctx,
    );

  // 1. Max-size 8192/1024 + AggregationHead on mini
  const h8192 = Array.from({length: 8192}, (_, i) => (i % 199 === 0 ? null : 100 + 15 * Math.sin(i / 12)));
  const rMiniMax = await post(miniWorker, miniEnv, {history: h8192, horizon: 1024, aggregation: true, quantiles: 'all'});
  assert.equal(rMiniMax.status, 200);
  const miniLinear = Number(rMiniMax.headers.get('x-chronos-linear-bytes'));
  assert.ok(miniLinear < 96_000_000, `mini linear ${miniLinear} exceeded 96 MB cap`);
  const jMiniMax = await rMiniMax.json();
  assert.equal(jMiniMax.quantiles.length, QUANTILES_103.length);
  assert.equal(jMiniMax.values.length, 1024);
  assert.equal(jMiniMax.aggregations.sum.length, 103);
  assert.ok(jMiniMax.aggregations.min[51] <= jMiniMax.aggregations.max[51]);

  // Verify oversized steering/rows return 400 cleanly with zero isolate corruption
  const probePayload = {history: [10, 11, 12, 13, 14, 15, 16, 17], horizon: 4};
  const rProbeBefore = await (await post(miniWorker, miniEnv, probePayload)).json();
  const rOver = await post(miniWorker, miniEnv, {
    series: [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]],
    horizon: 4,
    steering: {
      embeds: [
        {slots: 33, f16_b64: Buffer.alloc(33 * 1024 * 2).toString('base64')},
        {slots: 32, f16_b64: Buffer.alloc(32 * 1024 * 2).toString('base64')},
        {slots: 32, f16_b64: Buffer.alloc(32 * 1024 * 2).toString('base64')},
      ],
    },
  });
  assert.equal(rOver.status, 400);
  const rProbeAfter = await (await post(miniWorker, miniEnv, probePayload)).json();
  assert.deepEqual(rProbeAfter.values, rProbeBefore.values);

  // 2. Multivariate + known-future covariates + accurate TTA mode on mini
  const s0 = Array.from({length: 96}, (_, i) => 50 + 10 * Math.sin((2 * Math.PI * i) / 24));
  const s1 = Array.from({length: 96}, (_, i) => Math.cos((2 * Math.PI * i) / 24));
  const fut1 = Array.from({length: 24}, (_, i) => Math.cos((2 * Math.PI * (96 + i)) / 24));
  const rMiniMv = await post(miniWorker, miniEnv, {
    series: [s0, s1],
    targets: 1,
    future_covariates: [null, fut1],
    horizon: 24,
    mode: 'accurate',
  });
  assert.equal(rMiniMv.status, 200);
  const jMiniMv = await rMiniMv.json();
  assert.equal(jMiniMv.values.length, 24);
  assert.equal(jMiniMv.values[0].length, 9);

  // 2b. Non-upsampled accurate (ctxLen=1025 > 1024) + mixed floored/non-floored multitarget accurate
  const h1025 = Array.from({length: 1025}, (_, i) => 20 + 5 * Math.sin(i / 10));
  const rAccNoUp = await post(miniWorker, miniEnv, {history: h1025, horizon: 16, mode: 'accurate'});
  assert.equal(rAccNoUp.status, 200);
  const jAccNoUp = await rAccNoUp.json();
  assert.equal(jAccNoUp.values.length, 16);
  assert.ok(jAccNoUp.values.every(row => row.every(Number.isFinite)));

  const rAccMixed = await post(miniWorker, miniEnv, {
    series: [
      Array.from({length: 64}, (_, i) => Math.max(0, Math.round(4 + 4 * Math.sin(i / 4)))),
      Array.from({length: 64}, (_, i) => -5 + 3 * Math.cos(i / 4)),
    ],
    targets: 2,
    horizon: 16,
    mode: 'accurate',
  });
  assert.equal(rAccMixed.status, 200);
  const jAccMixed = await rAccMixed.json();
  assert.equal(jAccMixed.values.length, 2);
  assert.equal(jAccMixed.values[0].length, 16);
  assert.ok(jAccMixed.values.every(t => t.every(row => row.every(Number.isFinite))));

  // 3. Natural-language statement steering with Workers AI + bounds + 2-Worker Service Binding
  const rSmallSteer = await post(frontWorker, frontEnv, {
    history: s0,
    horizon: 24,
    steering: {
      statements: [
        {
          type: 'level_shift',
          sentence: 'After failover at <marker_0>, traffic settles near 80.0.',
          episodes: [[0, 23]],
          value_hints: [80.0],
          floor: 0.0,
        },
      ],
    },
  });
  assert.equal(rSmallSteer.status, 200);
  const jSmallSteer = await rSmallSteer.json();
  assert.equal(jSmallSteer.values.length, 24);
  assert.ok(jSmallSteer.values.every(row => row.every(v => Number.isFinite(v) && v >= 0)));
  assert.ok(aiCalls >= 1);

  // 4. Max-size 8192/1024 + AggregationHead on 2-Worker small (front -> back Service Binding)
  const rSmallMax = await post(frontWorker, frontEnv, {history: h8192, horizon: 1024, aggregation: true});
  assert.equal(rSmallMax.status, 200);
  const frontLinear = Number(rSmallMax.headers.get('x-chronos-linear-bytes'));
  const backLinear = Number(rSmallMax.headers.get('x-chronos-back-linear-bytes'));
  const handoffBytes = Number(rSmallMax.headers.get('x-chronos-handoff-bytes'));
  assert.ok(frontLinear < 96_000_000, `small-front linear ${frontLinear} exceeded 96 MB cap`);
  assert.ok(backLinear < 96_000_000, `small-back linear ${backLinear} exceeded 96 MB cap`);
  assert.ok(handoffBytes > 800_000 && handoffBytes < 1_000_000);
  const jSmallMax = await rSmallMax.json();
  assert.equal(jSmallMax.values.length, 1024);
  assert.equal(jSmallMax.aggregations.sum.length, 9);
});
