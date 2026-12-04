const MAX_BODY = 16 * 1024;
const MAX_ARTIFACT = 108 * 1024 * 1024;
const ARTIFACT_CHUNK = 128 * 1024;
const LEVELS = [0.1, 0.5, 0.9];

class InputError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.status = status;
  }
}

async function readInput(request, contract) {
  const {maxContext, maxHorizon, maxBody, minContext = 16} = contract;
  if (!/^application\/json\s*(?:;|$)/i.test(request.headers.get('content-type') ?? '')) {
    throw new InputError('Content-Type must be application/json', 415);
  }
  if (Number(request.headers.get('content-length')) > maxBody) {
    throw new InputError('Request body too large', 413);
  }
  if (!request.body) throw new InputError('Request body required');
  const reader = request.body.getReader();
  const decoder = new TextDecoder('utf-8', {fatal: true});
  let bytes = 0;
  let text = '';
  let data;
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      bytes += value.byteLength;
      if (bytes > maxBody) throw new InputError('Request body too large', 413);
      text += decoder.decode(value, {stream: true});
    }
    data = JSON.parse(text + decoder.decode());
  } catch (error) {
    await reader.cancel().catch(() => {});
    if (error instanceof InputError) throw error;
    throw new InputError('Invalid JSON');
  } finally {
    reader.releaseLock();
  }
  if (!data || typeof data !== 'object' || Object.keys(data).some(key => key !== 'history' && key !== 'horizon')) {
    throw new InputError('Provide only history and horizon');
  }
  const {history, horizon} = data;
  if (!Array.isArray(history) || history.length < minContext || history.length > maxContext ||
      !history.every(value => (contract.supportMissing && value === null) || (typeof value === 'number' && Number.isFinite(Math.fround(value))))) {
    throw new InputError(`history must contain ${minContext}–${maxContext} numbers representable as finite float32`);
  }
  if (!Number.isInteger(horizon) || horizon < 1 || horizon > maxHorizon) {
    throw new InputError(`horizon must be an integer in [1, ${maxHorizon}]`);
  }
  return {history, horizon};
}

async function loadModel(module, artifact, env) {
  // A local FP32 diagnostic build is not a production/isolate-memory candidate.
  const artifactLimit = env.LOCAL_DIAGNOSTICS === '1' && artifact.format === 'C2FP32B1'
    ? 512 * 1024 * 1024
    : env.LOCAL_DIAGNOSTICS === '1' && ['C2FULLG1', 'C2DUAL01', 'C2DUAL02', 'C2DUAL03'].includes(artifact.format)
      ? 512 * 1024 * 1024 : MAX_ARTIFACT;
  if (!Number.isSafeInteger(artifact.size) || artifact.size < 8 || artifact.size > artifactLimit ||
      !/^[a-f0-9]{64}$/.test(artifact.sha256) || artifact.key !== `chronos-2/${artifact.sha256}.bin`) {
    throw new Error('Invalid build artifact metadata');
  }
  // The local disk service substitutes for R2 only as the artifact source.
  let size, body;
  if (env.ARTIFACTS) {
    const object = await env.ARTIFACTS.get(artifact.key);
    if (object) ({size, body} = object);
  } else if (env.ARTIFACT_DISK) {
    const response = await env.ARTIFACT_DISK.fetch(`http://artifact/${artifact.key}`);
    if (response.ok) {
      size = Number(response.headers.get('content-length'));
      body = response.body;
    } else {
      await response.body?.cancel();
    }
  }
  if (size !== artifact.size || !body) {
    await body?.cancel();
    throw new Error('Missing or wrong-size model artifact');
  }
  const {exports} = new WebAssembly.Instance(module);
  const pointer = exports.reserve_weights(size);
  if (!pointer) throw new Error('Cannot reserve model memory');
  const target = new Uint8Array(exports.memory.buffer, pointer, size);
  const digest = new crypto.DigestStream('SHA-256');
  const writer = digest.getWriter();
  // Handle rejection also if the stream has to be aborted before digesting.
  const checksum = digest.digest.then(bytes => new Uint8Array(bytes).toHex(), () => null);
  const reader = body.getReader({mode: 'byob'});
  let buffer = new Uint8Array(ARTIFACT_CHUNK);
  let offset = 0;
  try {
    while (true) {
      const {done, value} = await reader.read(buffer);
      if (done) break;
      if (offset + value.byteLength > size) throw new Error('Oversize artifact stream');
      target.set(value, offset);
      offset += value.byteLength;
      await writer.write(value);
      // BYOB transfers the backing store to the returned view. Reuse the
      // fixed-size allocation rather than queueing model-sized JS chunks.
      buffer = new Uint8Array(value.buffer);
    }
    await writer.close();
    if (offset !== size || await checksum !== artifact.sha256 || !exports.finish_weights()) {
      throw new Error('Invalid model artifact');
    }
  } catch (error) {
    await Promise.allSettled([reader.cancel(), writer.abort()]);
    throw error;
  } finally {
    reader.releaseLock();
    writer.releaseLock();
  }
  return exports;
}

export function createWorker(module, artifact, contract = {maxContext: 512, maxHorizon: 64, maxBody: MAX_BODY, quantiles: LEVELS}) {
  const levels = contract.quantiles;
  let engine;
  let loading;
  return {
    async fetch(request, env, ctx) {
      const path = new URL(request.url).pathname;
      if (path === '/health' && request.method === 'GET') {
        return Response.json({status: 'ok'}); // Liveness, not model readiness.
      }
      if (path !== '/forecast') return Response.json({error: 'Not found'}, {status: 404});
      if (request.method !== 'POST') return Response.json({error: 'Method not allowed'}, {status: 405, headers: {allow: 'POST'}});
      let input;
      try {
        input = await readInput(request, contract);
      } catch (error) {
        if (!(error instanceof InputError)) throw error;
        return Response.json({error: error.message}, {status: error.status});
      }
      if (!engine) {
        if (!loading) {
          loading = loadModel(module, artifact, env).then(value => { engine = value; }).finally(() => { loading = undefined; });
          // The initializer owns its artifact I/O; keep it alive if that client disconnects.
          ctx.waitUntil(loading.catch(() => {}));
        }
        try {
          await loading;
        } catch (error) {
          console.error('Chronos-2 initialization failed:', error);
          return Response.json({error: 'Model unavailable'}, {status: 503});
        }
      }
      const {history, horizon} = input;
      // No awaits between writing input and copying output: one isolate's
      // scratch space is exclusive to the synchronous WASM call.
      new Float32Array(engine.memory.buffer, engine.history_ptr(), history.length).set(
        contract.supportMissing ? history.map(x => x === null ? NaN : x) : history);
      if (!engine.forecast(history.length, horizon)) {
        return Response.json({error: 'Model produced no finite forecast'}, {status: 500});
      }
      const output = new Float64Array(engine.memory.buffer, engine.result_ptr(), horizon * levels.length);
      const values = Array.from({length: horizon}, (_, t) => Array.from(output.subarray(levels.length * t, levels.length * (t + 1))));
      const options = env.LOCAL_DIAGNOSTICS === '1' ? {headers: {'x-chronos-linear-bytes': String(engine.memory.buffer.byteLength)}} : undefined;
      return Response.json({quantiles: levels, values}, options);
    },
  };
}
