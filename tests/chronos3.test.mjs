import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {
  createChronos3Worker,
  createChronos3FrontWorker,
  createChronos3BackWorker,
  createChronos3AggWorker,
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

function loadArtifactEnv() {
  const miniMetaPath = new URL('../worker/generated/artifact-c3-mini.json', import.meta.url);
  const frontMetaPath = new URL('../worker/generated/artifact-c3-small-front.json', import.meta.url);
  const backMetaPath = new URL('../worker/generated/artifact-c3-small-back.json', import.meta.url);
  if (!existsSync(miniMetaPath) || !existsSync(frontMetaPath) || !existsSync(backMetaPath)) {
    return null;
  }
  return {miniMetaPath, frontMetaPath, backMetaPath};
}

async function readMiniArtifacts(t) {
  const paths = loadArtifactEnv();
  if (!paths) {
    t.skip('Chronos-3 artifact metadata not present (run model/pack_chronos3.py locally)');
    return null;
  }
  const miniMeta = JSON.parse(await fs.readFile(paths.miniMetaPath, 'utf8'));
  const binUrl = new URL(`../.cache/artifacts/${miniMeta.key}`, import.meta.url);
  if (!existsSync(binUrl)) {
    t.skip(`Packed artifact ${miniMeta.key} not present in .cache/artifacts/`);
    return null;
  }
  const miniWasm = await fs.readFile(new URL('../worker/generated/engine-c3-mini.wasm', import.meta.url));
  return {miniMeta, miniWasm, binUrl};
}

function interpQuantilesFrom103(allValues, requested) {
  return allValues.map(step103 =>
    requested.map(qTarget => {
      const exactIdx = QUANTILES_103.findIndex(q => Math.abs(q - qTarget) < 1e-9);
      if (exactIdx >= 0) return step103[exactIdx];
      if (qTarget <= QUANTILES_103[0]) return step103[0];
      if (qTarget >= QUANTILES_103[QUANTILES_103.length - 1]) return step103[QUANTILES_103.length - 1];
      let lo = 0;
      let hi = QUANTILES_103.length - 1;
      while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (QUANTILES_103[mid] <= qTarget) lo = mid;
        else hi = mid;
      }
      const ql = QUANTILES_103[lo];
      const qh = QUANTILES_103[hi];
      const w = (qTarget - ql) / (qh - ql);
      return step103[lo] + w * (step103[hi] - step103[lo]);
    }),
  );
}

function assertMonotoneFinite(values) {
  for (const step of values) {
    for (let i = 0; i < step.length; i++) {
      assert.ok(Number.isFinite(step[i]), `non-finite forecast value: ${step[i]}`);
      if (i > 0) {
        assert.ok(step[i] >= step[i - 1], `quantile crossing at ${i}: ${step[i - 1]} > ${step[i]}`);
      }
    }
  }
}

test('Chronos-3 mini narrow set_quantile_range, f32_mat_bias_4out, and applyPostProcessing match quantiles="all"', async (t) => {
  const loaded = await readMiniArtifacts(t);
  if (!loaded) return;
  const miniMod = await WebAssembly.compile(loaded.miniWasm);
  const miniWorker = createChronos3Worker(miniMod, loaded.miniMeta);
  const miniEnv = makeDiskEnv();
  const post = payload =>
    miniWorker.fetch(
      new Request('http://localhost/forecast', {
        method: 'POST',
        headers: {'content-type': 'application/json'},
        body: JSON.stringify(payload),
      }),
      miniEnv,
      ctx,
    );

  const narrowBands = [[0.5], [0.001], [0.999], [0.003, 0.333, 0.997], [0.25, 0.25, 0.75]];
  const cases = [
    {
      name: 'fast+clip+snap',
      base: {
        history: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12],
        horizon: 5,
        mode: 'fast',
        clip_nonnegative: true,
        snap_integers: true,
      },
    },
    {
      name: 'accurate-upsampled',
      base: {
        history: [12.5, 14.2, -3.1, 8.7, 15.0, 11.4, 9.8, 17.3, 13.6, 16.1],
        horizon: 5,
        mode: 'accurate',
      },
    },
    {
      name: 'accurate-non-upsampled',
      base: {
        history: Array.from({length: 1025}, (_, i) => Math.max(0, Math.round(20 + 10 * Math.sin(i / 7)))),
        horizon: 5,
        mode: 'accurate',
        clip_nonnegative: true,
        snap_integers: true,
      },
    },
  ];

  for (const tc of cases) {
    const rAll = await post({...tc.base, quantiles: 'all'});
    assert.equal(rAll.status, 200, tc.name);
    const jAll = await rAll.json();
    assertMonotoneFinite(jAll.values);
    for (const qReq of narrowBands) {
      const rNarrow = await post({...tc.base, quantiles: qReq});
      assert.equal(rNarrow.status, 200, `${tc.name} ${JSON.stringify(qReq)}`);
      const jNarrow = await rNarrow.json();
      assert.deepEqual(jNarrow.quantiles, qReq);
      assertMonotoneFinite(jNarrow.values);
      const expected = interpQuantilesFrom103(jAll.values, qReq);
      assert.deepEqual(jNarrow.values, expected, `${tc.name} mismatch for ${JSON.stringify(qReq)}`);
    }
  }
});

test('Chronos-3 mini WASM ABI tests set_quantile_range, early-failure non-leak, and non-4-multiple/0-step agg', async (t) => {
  const loaded = await readMiniArtifacts(t);
  if (!loaded) return;
  const weights = await fs.readFile(loaded.binUrl);
  const {instance: {exports: e}} = await WebAssembly.instantiate(loaded.miniWasm);
  assert.equal(e.expected_weight_bytes(), weights.byteLength);
  const ptr = e.reserve_weights(weights.byteLength);
  assert.ok(ptr !== 0);
  new Uint8Array(e.memory.buffer, ptr, weights.byteLength).set(weights);
  assert.equal(e.finish_weights(), 1);

  const writeCtx = (vals, horizon) => {
    new Float32Array(e.memory.buffer, e.context_ptr(), vals.length).set(vals);
    new Float32Array(e.memory.buffer, e.future_cov_ptr(), horizon).fill(Number.NaN);
  };
  const readRes = horizon => new Float32Array(e.memory.buffer, e.result_ptr(), 103 * horizon);

  const lowCtx = [10, 12, 14, 16, 18, 20, 22, 24];
  const highCtx = [200, 210, 220, 230, 240, 250, 260, 270];
  const horizon = 4;

  // 1. Valid full band vs valid narrow band [51, 51]
  writeCtx(lowCtx, horizon);
  e.set_quantile_range(0, 102);
  assert.equal(e.run_forecast(1, 1, lowCtx.length, horizon, 0, 0), 1);
  const lowQ0 = readRes(horizon)[0];
  const lowQ102 = readRes(horizon)[102 * horizon];

  writeCtx(highCtx, horizon);
  e.set_quantile_range(51, 51);
  assert.equal(e.run_forecast(1, 1, highCtx.length, horizon, 0, 0), 1);
  assert.equal(readRes(horizon)[0], lowQ0, 'q0 outside narrow band [51, 51] should remain untouched');
  assert.equal(readRes(horizon)[102 * horizon], lowQ102, 'q102 outside narrow band [51, 51] should remain untouched');
  assert.ok(readRes(horizon)[51 * horizon] > 150, 'q51 inside narrow band [51, 51] should reflect highCtx');

  // 2. Out-of-bounds set_quantile_range falls back to 0..102
  for (const [lo, hi] of [[60, 70], [10, 40], [0, 103]]) {
    writeCtx(highCtx, horizon);
    e.set_quantile_range(0, 102);
    assert.equal(e.run_forecast(1, 1, highCtx.length, horizon, 0, 0), 1);
    const prevQ0 = readRes(horizon)[0];
    const prevQ102 = readRes(horizon)[102 * horizon];

    writeCtx(lowCtx, horizon);
    e.set_quantile_range(lo, hi);
    assert.equal(e.run_forecast(1, 1, lowCtx.length, horizon, 0, 0), 1);
    assert.notEqual(readRes(horizon)[0], prevQ0, `fallback (${lo}, ${hi}) should decode q0`);
    assert.notEqual(readRes(horizon)[102 * horizon], prevQ102, `fallback (${lo}, ${hi}) should decode q102`);
  }

  // 3. Early-failure run_forecast must NOT leak narrow [51, 51] band to subsequent default call
  writeCtx(lowCtx, horizon);
  e.set_quantile_range(0, 102);
  assert.equal(e.run_forecast(1, 1, lowCtx.length, horizon, 0, 0), 1);
  const beforeFailQ0 = readRes(horizon)[0];
  const beforeFailQ102 = readRes(horizon)[102 * horizon];

  e.set_quantile_range(51, 51);
  assert.equal(e.run_forecast(9, 1, lowCtx.length, horizon, 0, 0), 0); // fails run_front_stage

  writeCtx(highCtx, horizon);
  assert.equal(e.run_forecast(1, 1, highCtx.length, horizon, 0, 0), 1);
  assert.notEqual(readRes(horizon)[0], beforeFailQ0, 'failed run_forecast leaked narrow q_lo');
  assert.notEqual(readRes(horizon)[102 * horizon], beforeFailQ102, 'failed run_forecast leaked narrow q_hi');
  assert.ok(readRes(horizon)[0] > 100 && readRes(horizon)[102 * horizon] > 100);

  // 4. Early-failure run_forecast_accurate must NOT leak narrow [51, 51] band to subsequent default call
  writeCtx(lowCtx, horizon);
  e.set_quantile_range(0, 102);
  assert.equal(e.run_forecast_accurate(1, 1, lowCtx.length, horizon), 1);
  const accBeforeFailQ0 = readRes(horizon)[0];
  const accBeforeFailQ102 = readRes(horizon)[102 * horizon];

  e.set_quantile_range(51, 51);
  assert.equal(e.run_forecast_accurate(9, 1, lowCtx.length, horizon), 0); // fails dimension validation

  writeCtx(highCtx, horizon);
  assert.equal(e.run_forecast_accurate(1, 1, highCtx.length, horizon), 1);
  assert.notEqual(readRes(horizon)[0], accBeforeFailQ0, 'failed run_forecast_accurate leaked narrow q_lo');
  assert.notEqual(readRes(horizon)[102 * horizon], accBeforeFailQ102, 'failed run_forecast_accurate leaked narrow q_hi');
  assert.ok(readRes(horizon)[0] > 100 && readRes(horizon)[102 * horizon] > 100);

  // 5. HTTP checks for non-4-multiple horizons (1, 5, 17), zero-step aggregation, and exact text cap acceptance
  const miniMod = await WebAssembly.compile(loaded.miniWasm);
  const miniWorker = createChronos3Worker(miniMod, loaded.miniMeta);
  const miniEnv = makeDiskEnv();
  const post = payload =>
    miniWorker.fetch(
      new Request('http://localhost/forecast', {
        method: 'POST',
        headers: {'content-type': 'application/json'},
        body: JSON.stringify(payload),
      }),
      miniEnv,
      ctx,
    );

  const baseHist = Array.from({length: 32}, (_, i) => 20 + 5 * Math.sin(i / 4));
  for (const h of [1, 5, 17]) {
    const rFastAgg = await post({history: baseHist, horizon: h, aggregation: true, quantiles: 'all'});
    assert.equal(rFastAgg.status, 200, `fast agg h=${h}`);
    const jFastAgg = await rFastAgg.json();
    assert.equal(jFastAgg.values.length, h);
    assertMonotoneFinite(jFastAgg.values);
    assert.equal(jFastAgg.aggregations.sum.length, 103);
    for (let q = 0; q < 103; q++) {
      assert.ok(Number.isFinite(jFastAgg.aggregations.sum[q]));
      assert.ok(jFastAgg.aggregations.min[q] <= jFastAgg.aggregations.max[q]);
    }

    const rAcc = await post({history: baseHist, horizon: h, mode: 'accurate'});
    assert.equal(rAcc.status, 200, `accurate upsampled h=${h}`);
    const jAcc = await rAcc.json();
    assert.equal(jAcc.values.length, h);
    assertMonotoneFinite(jAcc.values);
  }

  // Zero-step aggregation masks (num_steps == 0)
  for (const mask of [[0, 0, 0, 0], [0, 0, 0, 0, 0]]) {
    const rZeroAgg = await post({history: baseHist, horizon: mask.length, aggregation: {mask}});
    assert.equal(rZeroAgg.status, 200);
    const jZeroAgg = await rZeroAgg.json();
    assertMonotoneFinite(jZeroAgg.values);
    assert.deepEqual(jZeroAgg.aggregations.sum, new Array(9).fill(0));
    for (let q = 0; q < 9; q++) {
      assert.ok(Number.isFinite(jZeroAgg.aggregations.min[q]));
      assert.ok(Number.isFinite(jZeroAgg.aggregations.max[q]));
    }
  }

  // Positive boundary acceptance for MAX_TEXT_SLOTS=42 (41 + tag) and MAX_TOTAL_TEXT_VECS=96 ([41, 41, 14] + row_tags)
  const rTextBound = await post({
    series: [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]],
    targets: 1,
    horizon: 4,
    steering: {
      embeds: [
        {slots: 41, f16_b64: Buffer.alloc(41 * 1024 * 2).toString('base64')},
        {slots: 41, f16_b64: Buffer.alloc(41 * 1024 * 2).toString('base64')},
        {slots: 14, f16_b64: Buffer.alloc(14 * 1024 * 2).toString('base64')},
      ],
      row_tags: [0, -1, -1],
    },
  });
  assert.equal(rTextBound.status, 200);
  const jTextBound = await rTextBound.json();
  assert.equal(jTextBound.values.length, 4);
  assertMonotoneFinite(jTextBound.values);
});

test('Chronos-3 small 2-Worker handles MAX_ROW_TOKENS=768, sparse/null covariates, and accurate TTA under 96 MB', async (t) => {
  const paths = loadArtifactEnv();
  if (!paths) {
    t.skip('Chronos-3 artifact metadata not present (run model/pack_chronos3.py locally)');
    return;
  }
  const frontMeta = JSON.parse(await fs.readFile(paths.frontMetaPath, 'utf8'));
  const backMeta = JSON.parse(await fs.readFile(paths.backMetaPath, 'utf8'));
  for (const m of [frontMeta, backMeta]) {
    if (!existsSync(new URL(`../.cache/artifacts/${m.key}`, import.meta.url))) {
      t.skip(`Packed artifact ${m.key} not present in .cache/artifacts/`);
      return;
    }
  }

  const [frontMod, backMod] = await Promise.all([
    WebAssembly.compile(await fs.readFile(new URL('../worker/generated/engine-c3-small-front.wasm', import.meta.url))),
    WebAssembly.compile(await fs.readFile(new URL('../worker/generated/engine-c3-small-back.wasm', import.meta.url))),
  ]);
  const backWorker = createChronos3BackWorker(backMod, backMeta);
  const frontWorker = createChronos3FrontWorker(frontMod, frontMeta);
  const backEnv = makeDiskEnv();
  const frontEnv = makeDiskEnv({
    CHRONOS_BACK: {
      fetch(url, init) {
        return backWorker.fetch(new Request(url, init), backEnv, ctx);
      },
    },
  });
  const post = payload =>
    frontWorker.fetch(
      new Request('http://localhost/forecast', {
        method: 'POST',
        headers: {'content-type': 'application/json'},
        body: JSON.stringify(payload),
      }),
      frontEnv,
      ctx,
    );

  // 1. 8x1408/64 + agg = 8 * (4 + 88 + 4) = 768 == MAX_ROW_TOKENS with staggered sparse & all-null covariates
  const series8x1408 = [
    Array.from({length: 1408}, (_, i) => 50 + 8 * Math.sin(i / 16)),
    Array.from({length: 1408}, (_, i) => 10 + 3 * Math.cos(i / 12)),
    Array.from({length: 1408}, (_, i) => (i < 64 ? 1.0 : null)), // only early patches active (triggers n_active == 1 later)
    Array.from({length: 1408}, (_, i) => (i >= 1344 ? 2.0 : null)),
    Array.from({length: 1408}, () => null), // all-null covariate row
    Array.from({length: 1408}, () => null),
    Array.from({length: 1408}, (_, i) => (i % 64 === 0 ? i / 100 : null)),
    Array.from({length: 1408}, (_, i) => (i % 128 === 0 ? -i / 200 : null)),
  ];
  const r8x = await post({series: series8x1408, targets: 2, horizon: 64, aggregation: true});
  assert.equal(r8x.status, 200);
  const fLin1 = Number(r8x.headers.get('x-chronos-linear-bytes'));
  const bLin1 = Number(r8x.headers.get('x-chronos-back-linear-bytes'));
  assert.ok(fLin1 > 0 && fLin1 < 96_000_000, `small-front 8x1408 linear ${fLin1} >= 96 MB`);
  assert.ok(bLin1 > 0 && bLin1 < 96_000_000, `small-back 8x1408 linear ${bLin1} >= 96 MB`);
  const j8x = await r8x.json();
  assert.equal(j8x.values.length, 2);
  assert.equal(j8x.values[0].length, 64);
  assertMonotoneFinite(j8x.values[0]);
  assertMonotoneFinite(j8x.values[1]);
  assert.equal(j8x.aggregations.length, 2);

  // 2. 2x5600/400 + agg = 2 * (4 + 350 + 25) = 758 <= MAX_ROW_TOKENS
  const r2x = await post({
    series: [
      Array.from({length: 5600}, (_, i) => 100 + 20 * Math.sin(i / 24)),
      Array.from({length: 5600}, (_, i) => Math.cos(i / 24)),
    ],
    targets: 1,
    horizon: 400,
    aggregation: true,
  });
  assert.equal(r2x.status, 200);
  const fLin2 = Number(r2x.headers.get('x-chronos-linear-bytes'));
  const bLin2 = Number(r2x.headers.get('x-chronos-back-linear-bytes'));
  assert.ok(fLin2 > 0 && fLin2 < 96_000_000, `small-front 2x5600 linear ${fLin2} >= 96 MB`);
  assert.ok(bLin2 > 0 && bLin2 < 96_000_000, `small-back 2x5600 linear ${bLin2} >= 96 MB`);
  const j2x = await r2x.json();
  assert.equal(j2x.values.length, 400);
  assertMonotoneFinite(j2x.values);

  // 3. c3-small mode: "accurate" (upsampled & non-upsampled)
  const rSmallAccUp = await post({
    series: [
      Array.from({length: 64}, (_, i) => 30 + 6 * Math.sin(i / 6)),
      Array.from({length: 64}, (_, i) => Math.cos(i / 6)),
    ],
    targets: 1,
    future_covariates: [null, Array.from({length: 16}, (_, i) => Math.cos((64 + i) / 6))],
    horizon: 16,
    mode: 'accurate',
  });
  assert.equal(rSmallAccUp.status, 200);
  const jSmallAccUp = await rSmallAccUp.json();
  assert.equal(jSmallAccUp.values.length, 16);
  assertMonotoneFinite(jSmallAccUp.values);

  const rSmallAccNoUp = await post({
    history: Array.from({length: 1025}, (_, i) => 40 + 5 * Math.sin(i / 8)),
    horizon: 16,
    mode: 'accurate',
  });
  assert.equal(rSmallAccNoUp.status, 200);
  const jSmallAccNoUp = await rSmallAccNoUp.json();
  assert.equal(jSmallAccNoUp.values.length, 16);
  assertMonotoneFinite(jSmallAccNoUp.values);
  const fLin3 = Number(rSmallAccNoUp.headers.get('x-chronos-linear-bytes'));
  const bLin3 = Number(rSmallAccNoUp.headers.get('x-chronos-back-linear-bytes'));
  assert.ok(fLin3 > 0 && fLin3 < 96_000_000);
  assert.ok(bLin3 > 0 && bLin3 < 96_000_000);
});

test('Chronos-3 small-1w + lazy small-agg sidecar enforce ABI, R2 byte-range loading, and 501 guard', async () => {
  const aggWasmPath = new URL('../worker/generated/engine-c3-small-agg.wasm', import.meta.url);
  const w1WasmPath = new URL('../worker/generated/engine-c3-small-1w.wasm', import.meta.url);
  if (!existsSync(aggWasmPath) || !existsSync(w1WasmPath)) {
    return;
  }
  const aggMod = await WebAssembly.compile(await fs.readFile(aggWasmPath));
  const {exports: aggExp} = new WebAssembly.Instance(aggMod);
  assert.equal(aggExp.variant_id(), 5);
  assert.equal(aggExp.expected_weight_bytes(), 23_607_112);
  assert.equal(aggExp.reserve_weights(1024), 0, 'wrong size must be rejected');
  assert.equal(aggExp.run_agg(16), 0, 'uninitialized run_agg must return 0');

  const w1Mod = await WebAssembly.compile(await fs.readFile(w1WasmPath));
  const {exports: w1Exp} = new WebAssembly.Instance(w1Mod);
  assert.equal(w1Exp.variant_id(), 4);
  assert.equal(w1Exp.expected_weight_bytes(), 0);
  assert.equal(w1Exp.reserve_weights(90_000_000), 0, 'oversize weight reserve must be rejected');

  // Standalone c3-small-1w without CHRONOS_AGG returns 501 before loading weights
  const fakeMeta = {
    key: `chronos-3/${'a'.repeat(64)}.bin`,
    sha256: 'b'.repeat(64),
    size: 86_066_320,
    variant: 'small-1w',
    variantId: 4,
    model: 'amazon/chronos-3-small',
    format: 'C3EDGE01',
    rangeOffset: 0,
    totalSize: 109_673_432,
    totalSha256: 'a'.repeat(64),
    aggVariantId: 5,
    aggOffset: 86_066_320,
    aggSize: 23_607_112,
    aggSha256: 'c'.repeat(64),
  };
  const w1Standalone = createChronos3Worker(w1Mod, fakeMeta);
  const r501 = await w1Standalone.fetch(
    new Request('http://localhost/forecast', {
      method: 'POST',
      headers: {'content-type': 'application/json'},
      body: JSON.stringify({history: [1, 2, 3, 4], horizon: 4, aggregation: true}),
    }),
    neverLoadEnv,
    ctx,
  );
  assert.equal(r501.status, 501);

  // Sidecar worker validates /agg method, path, magic, and passes exact R2 range {offset, length}
  const aggWorker = createChronos3AggWorker(aggMod, fakeMeta);
  const r404 = await aggWorker.fetch(new Request('http://localhost/nope', {method: 'POST'}), neverLoadEnv, ctx);
  assert.equal(r404.status, 404);
  const rBadMagic = await aggWorker.fetch(
    new Request('http://localhost/agg', {method: 'POST', body: new Uint8Array(24)}),
    neverLoadEnv,
    ctx,
  );
  assert.equal(rBadMagic.status, 400);

  let seenRange = null;
  const mockR2Env = {
    ARTIFACTS: {
      async get(key, opts) {
        seenRange = {key, range: opts?.range ?? null};
        return null; // triggers 503 after verifying exact range args
      },
    },
  };
  const validHdr = new Uint8Array(24);
  validHdr.set(new TextEncoder().encode('C3AGG001'), 0);
  const r503 = await aggWorker.fetch(
    new Request('http://localhost/agg', {method: 'POST', body: validHdr}),
    mockR2Env,
    ctx,
  );
  assert.equal(r503.status, 503);
  assert.deepEqual(seenRange, {
    key: fakeMeta.key,
    range: {offset: fakeMeta.aggOffset, length: fakeMeta.aggSize},
  });
});
