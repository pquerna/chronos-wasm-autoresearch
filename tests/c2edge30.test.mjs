import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {existsSync} from 'node:fs';

const WASM_PATH = new URL('../worker/generated/engine.wasm', import.meta.url);
const META_PATH = new URL('../worker/generated/artifact.json', import.meta.url);

test('C2EDGE30 stays within empirical 96 MB Workers WASM_SAFE_CAP at 8192 context / 1024 horizon', async (t) => {
  if (!existsSync(META_PATH)) {
    t.skip('packed artifact.json not present (run model/pack.py locally to verify full weights)');
    return;
  }
  const meta = JSON.parse(await fs.readFile(META_PATH, 'utf8'));
  const binPath = new URL(`../.cache/artifacts/${meta.key}`, import.meta.url);
  if (!existsSync(binPath)) {
    t.skip('packed artifact binary not present in .cache/artifacts/');
    return;
  }
  assert.equal(meta.format, 'C2EDGE30');
  assert.equal(meta.size, 88_732_816);
  const wasm = await fs.readFile(WASM_PATH);
  const bin = await fs.readFile(binPath);
  const {instance: {exports: e}} = await WebAssembly.instantiate(wasm);

  const ptr = e.reserve_weights(bin.length);
  assert.ok(ptr > 0);
  new Uint8Array(e.memory.buffer, ptr, bin.length).set(bin);
  assert.equal(e.finish_weights(), 1);

  // Full 8,192-context / 1,024-horizon forecast (including missing NaN values)
  const hp = e.history_ptr();
  const h = new Float32Array(e.memory.buffer, hp, 8192);
  for (let i = 0; i < 8192; i++) {
    h[i] = i % 97 === 0 ? Number.NaN : Math.sin(i / 13) + 0.2 * Math.cos(i / 7);
  }
  assert.equal(e.forecast(8192, 1024), 1);
  assert.ok(
    e.memory.buffer.byteLength <= 96_000_000,
    `WASM linear memory ${e.memory.buffer.byteLength} exceeded 96,000,000 byte cap`,
  );

  const out = new Float64Array(e.memory.buffer, e.result_ptr(), 1024 * 9);
  assert.ok(out.every(Number.isFinite));
  assert.ok(out[0] <= out[8], 'expected p10 <= p90 at step 0');
});
