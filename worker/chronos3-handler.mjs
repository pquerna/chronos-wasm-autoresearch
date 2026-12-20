const MAX_BODY = 1024 * 1024;
const MAX_SHARD_BODY = 7 * 1024 * 1024;
const MAX_ARTIFACT = 108 * 1024 * 1024;
const ARTIFACT_CHUNK = 128 * 1024;
const MAX_PENDING = 16;

const MAX_ROWS = 8;
const MAX_TARGETS = 4;
const MAX_CONTEXT = 8192;
const MAX_HORIZON = 1024;
const MAX_TARGET_HORIZON = 1024;
const PATCH = 16;
const MAX_TEXT_SLOTS = 42;
const MAX_TOKENS = 621;
const MAX_ROW_TOKENS = 768;
const MAX_TOTAL_TEXT_VECS = 96;
const TEXT_EMBED_DIM = 1024;
const Q_COUNT = 103;
const UPSAMPLING_FACTOR = 4;
const UPSAMPLING_MAX_HISTORY = 1024;

export const WORKERS_AI_EMBED_MODEL = '@cf/qwen/qwen3-embedding-0.6b';
export const WORKERS_AI_EMBED_SCALE = 95.0;

export const QUANTILES_103 = Object.freeze([
  0.001,
  0.005,
  ...Array.from({length: 99}, (_, i) => Number(((i + 1) / 100).toFixed(2))),
  0.995,
  0.999,
]);

export const DEFAULT_QUANTILES = Object.freeze([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]);
const QUANTILE_INDEX_MAP = new Map(QUANTILES_103.map((v, i) => [v, i]));

export const STATEMENT_TYPES = Object.freeze([
  'spike',
  'jump',
  'level_shift',
  'mean_trend',
  'volatility_regime',
  'volatility_burst',
  'periodic_volatility',
  'seasonality',
  'amplitude_trend',
  'censor',
  'waypoint',
]);

const INT_RATIO_RE = /(?<![\d.])(\d+)(?![.\d])(?=(\s*of the (?:context|visible) (?:range|span)|x\b))/g;

class InputError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.status = status;
  }
}

function toHex(buffer) {
  return Array.from(new Uint8Array(buffer), b => b.toString(16).padStart(2, '0')).join('');
}

function f16ToF32(h) {
  const s = (h >> 15) & 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  let v;
  if (e === 0) {
    v = m === 0 ? 0 : (m / 1024) * 2 ** -14;
  } else if (e === 31) {
    v = m === 0 ? Infinity : NaN;
  } else {
    v = (1 + m / 1024) * 2 ** (e - 15);
  }
  return s ? -v : v;
}

function decodeBase64F16(b64, expectedCount) {
  let raw;
  try {
    raw = atob(b64);
  } catch {
    throw new InputError('Invalid base64 in steering f16_b64');
  }
  if (raw.length !== expectedCount * 2) {
    throw new InputError(`steering f16_b64 byte length mismatch: expected ${expectedCount * 2}, got ${raw.length}`);
  }
  const out = new Float32Array(expectedCount);
  for (let i = 0; i < expectedCount; i++) {
    const lo = raw.charCodeAt(i * 2);
    const hi = raw.charCodeAt(i * 2 + 1);
    out[i] = f16ToF32(lo | (hi << 8));
  }
  return out;
}

function parseFloat32Row(row, expectedLen, errMsg, requireObserved) {
  if (!Array.isArray(row) || row.length !== expectedLen) {
    throw new InputError(errMsg);
  }
  const out = new Float32Array(expectedLen);
  let hasObs = false;
  for (let i = 0; i < expectedLen; i++) {
    const v = row[i];
    if (v === null) {
      out[i] = NaN;
    } else if (typeof v === 'number') {
      out[i] = v;
      if (!Number.isFinite(out[i])) {
        throw new InputError(errMsg);
      }
      hasObs = true;
    } else {
      throw new InputError(errMsg);
    }
  }
  if (requireObserved && !hasObs) {
    throw new InputError(errMsg);
  }
  return out;
}

function normalizeRatios(sentence) {
  return sentence.replace(INT_RATIO_RE, '$1.0');
}

function buildPositionRow(st, contextLength, predictionLength) {
  const n = contextLength + predictionLength;
  const row = new Float32Array(n);
  const episodes = st.episodes ?? [];
  if (st.type === 'seasonality' && st.period_steps > 0) {
    const period = st.period_steps;
    for (let t = 0; t < n; t++) {
      row[t] = (t / period) % 1.0;
    }
    return row;
  }
  if (st.type === 'censor' && episodes.length === 0) {
    row.fill(1.0);
    return row;
  }
  const effEpisodes = st.type === 'jump' ? episodes.map(([a]) => [a, a]) : episodes;
  for (const [start, end] of effEpisodes) {
    const lo = Math.max(0, start + contextLength);
    const hi = Math.min(n - 1, end + contextLength);
    for (let i = lo; i <= hi; i++) row[i] = 1.0;
  }
  return row;
}

function parseQuantiles(raw) {
  if (raw === undefined) return DEFAULT_QUANTILES;
  if (raw === 'all') return QUANTILES_103;
  if (!Array.isArray(raw) || raw.length === 0 || raw.length > Q_COUNT) {
    throw new InputError(`quantiles must be "all" or an array of 1–${Q_COUNT} numbers in [0.001, 0.999]`);
  }
  const out = [];
  for (let i = 0; i < raw.length; i++) {
    const q = raw[i];
    if (typeof q !== 'number' || !Number.isFinite(q) || q < 0.001 || q > 0.999) {
      throw new InputError('Each quantile must be a finite number in [0.001, 0.999]');
    }
    if (i > 0 && q < raw[i - 1]) {
      throw new InputError('quantiles must be in ascending order');
    }
    out.push(q);
  }
  return out;
}

function parseAggregation(raw, horizon) {
  if (raw === undefined || raw === false || raw === null) return null;
  const mask = new Uint8Array(horizon);
  if (raw === true) {
    mask.fill(1);
    return mask;
  }
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    throw new InputError('aggregation must be a boolean or an object with mask or indices');
  }
  if (raw.mask !== undefined) {
    if (!Array.isArray(raw.mask) || raw.mask.length !== horizon) {
      throw new InputError(`aggregation.mask must be an array of length ${horizon}`);
    }
    for (let i = 0; i < horizon; i++) {
      const v = raw.mask[i];
      if (v !== 0 && v !== 1 && v !== true && v !== false) {
        throw new InputError('aggregation.mask entries must be booleans or 0/1');
      }
      mask[i] = v ? 1 : 0;
    }
    return mask;
  }
  if (raw.indices !== undefined) {
    if (!Array.isArray(raw.indices) || raw.indices.length === 0) {
      throw new InputError('aggregation.indices must be a non-empty array of integers');
    }
    for (const idx of raw.indices) {
      if (!Number.isInteger(idx) || idx < 0 || idx >= horizon) {
        throw new InputError(`aggregation.indices values must be integers in [0, ${horizon - 1}]`);
      }
      mask[idx] = 1;
    }
    return mask;
  }
  mask.fill(1);
  return mask;
}

function parseSteering(raw, baseRows, nTargets, horizon) {
  if (raw === undefined || raw === null) return null;
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    throw new InputError('steering must be an object');
  }

  // Mode A: pre-embedded vectors (exact upstream Qwen3 last_hidden_state parity)
  if (raw.embeds !== undefined) {
    if (!Array.isArray(raw.embeds) || raw.embeds.length === 0 || raw.embeds.length > MAX_ROWS) {
      throw new InputError(`steering.embeds must be an array of 1–${MAX_ROWS} row entries`);
    }
    if (raw.embeds.length !== baseRows) {
      throw new InputError(`steering.embeds length (${raw.embeds.length}) must match total series rows (${baseRows})`);
    }
    const rowEmbeds = [];
    let totalVecs = 0;
    for (let r = 0; r < raw.embeds.length; r++) {
      const entry = raw.embeds[r];
      if (entry === null) {
        rowEmbeds.push(new Float32Array(0));
      } else if (Array.isArray(entry)) {
        if (entry.length > MAX_TEXT_SLOTS - 1) {
          throw new InputError(`steering.embeds[${r}] exceeds ${MAX_TEXT_SLOTS - 1} slots`);
        }
        const flat = new Float32Array(entry.length * TEXT_EMBED_DIM);
        for (let s = 0; s < entry.length; s++) {
          const vec = entry[s];
          if (!Array.isArray(vec) || vec.length !== TEXT_EMBED_DIM) {
            throw new InputError(`steering.embeds[${r}][${s}] must have length ${TEXT_EMBED_DIM}`);
          }
          for (let d = 0; d < TEXT_EMBED_DIM; d++) {
            const v = vec[d];
            if (typeof v !== 'number' || !Number.isFinite(v)) {
              throw new InputError('steering.embeds values must be finite numbers');
            }
            flat[s * TEXT_EMBED_DIM + d] = v;
          }
        }
        totalVecs += entry.length;
        rowEmbeds.push(flat);
      } else if (typeof entry === 'object' && typeof entry.f16_b64 === 'string' && Number.isInteger(entry.slots)) {
        if (entry.slots < 0 || entry.slots > MAX_TEXT_SLOTS - 1) {
          throw new InputError(`steering.embeds[${r}].slots must be in [0, ${MAX_TEXT_SLOTS - 1}]`);
        }
        const flat = decodeBase64F16(entry.f16_b64, entry.slots * TEXT_EMBED_DIM);
        totalVecs += entry.slots;
        rowEmbeds.push(flat);
      } else {
        throw new InputError('Each steering.embeds entry must be null, number[][], or {slots, f16_b64}');
      }
    }
    if (totalVecs > MAX_TOTAL_TEXT_VECS) {
      throw new InputError(`Total text embedding slots (${totalVecs}) exceeds ${MAX_TOTAL_TEXT_VECS}`);
    }
    const rowTags = new Int32Array(baseRows).fill(-1);
    if (raw.row_tags !== undefined) {
      if (!Array.isArray(raw.row_tags) || raw.row_tags.length !== baseRows) {
        throw new InputError(`steering.row_tags must have length ${baseRows}`);
      }
      for (let r = 0; r < baseRows; r++) {
        const tag = raw.row_tags[r];
        if (!Number.isInteger(tag) || tag < -1 || tag >= STATEMENT_TYPES.length) {
          throw new InputError(`steering.row_tags[${r}] must be an integer in [-1, ${STATEMENT_TYPES.length - 1}]`);
        }
        rowTags[r] = tag;
      }
    }
    const scaleHints = new Float32Array(baseRows).fill(NaN);
    if (raw.scale_hints !== undefined) {
      if (!Array.isArray(raw.scale_hints) || raw.scale_hints.length !== baseRows) {
        throw new InputError(`steering.scale_hints must have length ${baseRows}`);
      }
      for (let r = 0; r < baseRows; r++) {
        const h = raw.scale_hints[r];
        if (h !== null && (typeof h !== 'number' || !Number.isFinite(h))) {
          throw new InputError('steering.scale_hints entries must be finite numbers or null');
        }
        scaleHints[r] = h === null ? NaN : h;
      }
    }
    return {kind: 'preembedded', rowEmbeds, rowTags, scaleHints, floor: null, ceiling: null};
  }

  // Mode B: Natural language via Cloudflare Workers AI (@cf/qwen/qwen3-embedding-0.6b)
  const scale = raw.scale === undefined ? WORKERS_AI_EMBED_SCALE : raw.scale;
  if (typeof scale !== 'number' || !Number.isFinite(scale) || scale <= 0 || scale > 1000) {
    throw new InputError('steering.scale must be a finite number in (0, 1000]');
  }

  if (typeof raw.text === 'string' && raw.statements === undefined) {
    const trimmed = raw.text.trim();
    if (!trimmed || trimmed.length > 4096) {
      throw new InputError('steering.text must be a non-empty string up to 4096 characters');
    }
    const hints = [];
    if (raw.value_hints !== undefined) {
      if (!Array.isArray(raw.value_hints) || !raw.value_hints.every(v => typeof v === 'number' && Number.isFinite(v))) {
        throw new InputError('steering.value_hints must be an array of finite numbers');
      }
      hints.push(...raw.value_hints);
    }
    return {
      kind: 'ai_plain',
      text: normalizeRatios(trimmed),
      scale,
      valueHints: hints,
      floor: typeof raw.floor === 'number' && Number.isFinite(raw.floor) ? raw.floor : null,
      ceiling: typeof raw.ceiling === 'number' && Number.isFinite(raw.ceiling) ? raw.ceiling : null,
    };
  }

  if (!Array.isArray(raw.statements) || raw.statements.length === 0) {
    throw new InputError('steering requires embeds, text, or a non-empty statements array');
  }
  if (baseRows + raw.statements.length > MAX_ROWS) {
    throw new InputError(`series rows (${baseRows}) + steering.statements (${raw.statements.length}) exceeds ${MAX_ROWS}`);
  }
  const statements = [];
  for (let i = 0; i < raw.statements.length; i++) {
    const st = raw.statements[i];
    if (!st || typeof st !== 'object' || Array.isArray(st)) {
      throw new InputError(`steering.statements[${i}] must be an object`);
    }
    const typeIdx = STATEMENT_TYPES.indexOf(st.type);
    if (typeIdx === -1) {
      throw new InputError(`steering.statements[${i}].type must be one of: ${STATEMENT_TYPES.join(', ')}`);
    }
    if (typeof st.sentence !== 'string' || !st.sentence.trim() || st.sentence.length > 2048) {
      throw new InputError(`steering.statements[${i}].sentence must be a non-empty string up to 2048 chars`);
    }
    let variateIdx = null;
    if (st.variate !== undefined && st.variate !== null) {
      if (!Number.isInteger(st.variate) || st.variate < 0 || st.variate >= baseRows) {
        throw new InputError(`steering.statements[${i}].variate must be an integer in [0, ${baseRows - 1}]`);
      }
      variateIdx = st.variate;
    }
    const episodes = [];
    if (st.episodes !== undefined) {
      if (!Array.isArray(st.episodes)) {
        throw new InputError(`steering.statements[${i}].episodes must be an array`);
      }
      for (const ep of st.episodes) {
        let a, b;
        if (Array.isArray(ep) && ep.length === 2) {
          [a, b] = ep;
        } else if (ep && typeof ep === 'object' && 'start' in ep && 'end' in ep) {
          a = ep.start;
          b = ep.end;
        } else {
          throw new InputError(`steering.statements[${i}].episodes items must be [start, end] or {start, end}`);
        }
        if (!Number.isInteger(a) || !Number.isInteger(b) || a > b) {
          throw new InputError(`Invalid episode [${a}, ${b}] in steering.statements[${i}]`);
        }
        episodes.push([a, b]);
      }
    }
    const valueHints = [];
    if (st.value_hints !== undefined) {
      if (!Array.isArray(st.value_hints) || !st.value_hints.every(v => typeof v === 'number' && Number.isFinite(v))) {
        throw new InputError(`steering.statements[${i}].value_hints must be finite numbers`);
      }
      valueHints.push(...st.value_hints);
    }
    const floor = st.floor === undefined || st.floor === null ? null : st.floor;
    const ceiling = st.ceiling === undefined || st.ceiling === null ? null : st.ceiling;
    if (floor !== null && (typeof floor !== 'number' || !Number.isFinite(floor))) {
      throw new InputError(`steering.statements[${i}].floor must be finite`);
    }
    if (ceiling !== null && (typeof ceiling !== 'number' || !Number.isFinite(ceiling))) {
      throw new InputError(`steering.statements[${i}].ceiling must be finite`);
    }
    if (floor !== null && ceiling !== null && floor > ceiling) {
      throw new InputError(`steering.statements[${i}] floor exceeds ceiling`);
    }
    const periodSteps = st.period_steps === undefined || st.period_steps === null ? null : st.period_steps;
    if (periodSteps !== null && (typeof periodSteps !== 'number' || !Number.isFinite(periodSteps) || periodSteps <= 0)) {
      throw new InputError(`steering.statements[${i}].period_steps must be positive`);
    }
    statements.push({
      type: st.type,
      typeIdx,
      sentence: normalizeRatios(st.sentence.trim()),
      variateIdx,
      episodes,
      valueHints,
      floor,
      ceiling,
      period_steps: periodSteps,
    });
  }
  return {kind: 'ai_statements', statements, scale};
}

function assertTokenBudget(nRows, ctxLen, horizon, maxTextSlots = 1) {
  const c = Math.ceil(ctxLen / PATCH);
  const f = Math.ceil(horizon / PATCH);
  const totalTokens = 3 + maxTextSlots + c + f;
  if (totalTokens > MAX_TOKENS || nRows * totalTokens > MAX_ROW_TOKENS) {
    throw new InputError(
      `Token budget exceeded: rows=${nRows}, tokens_per_row=${totalTokens} (max ${MAX_TOKENS}, max total ${MAX_ROW_TOKENS})`,
    );
  }
}

const ALLOWED_KEYS = new Set([
  'history',
  'series',
  'targets',
  'future_covariates',
  'horizon',
  'quantiles',
  'aggregation',
  'mode',
  'steering',
  'clip_nonnegative',
  'snap_integers',
]);

async function readForecastInput(request) {
  if (!/^application\/json\s*(?:;|$)/i.test(request.headers.get('content-type') ?? '')) {
    throw new InputError('Content-Type must be application/json', 415);
  }
  if (Number(request.headers.get('content-length')) > MAX_BODY) {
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
      if (bytes > MAX_BODY) throw new InputError('Request body too large', 413);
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

  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw new InputError('Request body must be a JSON object');
  }
  for (const key of Object.keys(data)) {
    if (!ALLOWED_KEYS.has(key)) {
      throw new InputError(`Unsupported field: ${key}`);
    }
  }

  const {horizon} = data;
  if (!Number.isInteger(horizon) || horizon < 1 || horizon > MAX_HORIZON) {
    throw new InputError(`horizon must be an integer in [1, ${MAX_HORIZON}]`);
  }

  let contextRows;
  let ctxLen;
  let nTargets;
  let isUnivariateShorthand = false;
  if (data.history !== undefined && data.series !== undefined) {
    throw new InputError('Provide either history or series, not both');
  } else if (data.history !== undefined) {
    isUnivariateShorthand = true;
    if (!Array.isArray(data.history) || data.history.length < 1 || data.history.length > MAX_CONTEXT) {
      throw new InputError(`history must contain 1–${MAX_CONTEXT} finite float32 values (with at least one observed value)`);
    }
    ctxLen = data.history.length;
    nTargets = data.targets === undefined ? 1 : data.targets;
    if (!Number.isInteger(nTargets) || nTargets !== 1) {
      throw new InputError('targets must be an integer in [1, 1]');
    }
    if (nTargets * horizon > MAX_TARGET_HORIZON) {
      throw new InputError(`targets * horizon (${nTargets * horizon}) exceeds ${MAX_TARGET_HORIZON}`);
    }
    contextRows = [
      parseFloat32Row(
        data.history,
        ctxLen,
        `history must contain 1–${MAX_CONTEXT} finite float32 values (with at least one observed value)`,
        true,
      ),
    ];
  } else if (data.series !== undefined) {
    if (!Array.isArray(data.series) || data.series.length < 1 || data.series.length > MAX_ROWS) {
      throw new InputError(`series must be an array of 1–${MAX_ROWS} rows`);
    }
    const nRows = data.series.length;
    ctxLen = Array.isArray(data.series[0]) ? data.series[0].length : 0;
    if (ctxLen < 1 || ctxLen > MAX_CONTEXT) {
      throw new InputError(`Each series row must contain 1–${MAX_CONTEXT} values`);
    }
    nTargets = data.targets === undefined ? 1 : data.targets;
    if (!Number.isInteger(nTargets) || nTargets < 1 || nTargets > Math.min(MAX_TARGETS, nRows)) {
      throw new InputError(`targets must be an integer in [1, ${Math.min(MAX_TARGETS, nRows)}]`);
    }
    if (nTargets * horizon > MAX_TARGET_HORIZON) {
      throw new InputError(`targets * horizon (${nTargets * horizon}) exceeds ${MAX_TARGET_HORIZON}`);
    }
    contextRows = new Array(nRows);
    for (let r = 0; r < nRows; r++) {
      contextRows[r] = parseFloat32Row(
        data.series[r],
        ctxLen,
        r < nTargets
          ? `series[${r}] must contain ${ctxLen} finite float32 values or nulls (with at least one observed value)`
          : `series[${r}] must contain ${ctxLen} finite float32 values or nulls`,
        r < nTargets,
      );
    }
  } else {
    throw new InputError('Provide history or series, plus horizon');
  }

  const nRows = contextRows.length;
  let futureCov = null;
  const fcInput = data.future_covariates;
  if (fcInput !== undefined && fcInput !== null) {
    if (!Array.isArray(fcInput) || fcInput.length > nRows) {
      throw new InputError(`future_covariates must be an array of up to ${nRows} rows`);
    }
    futureCov = new Array(nRows);
    for (let r = 0; r < nRows; r++) {
      const fc = r < fcInput.length ? fcInput[r] : null;
      if (fc === null || fc === undefined) {
        futureCov[r] = null;
      } else {
        futureCov[r] = parseFloat32Row(
          fc,
          horizon,
          `future_covariates[${r}] must be null or an array of ${horizon} finite numbers/nulls`,
          false,
        );
      }
    }
  }

  const mode = data.mode ?? 'fast';
  if (mode !== 'fast' && mode !== 'accurate') {
    throw new InputError('mode must be "fast" or "accurate"');
  }

  const quantiles = parseQuantiles(data.quantiles);
  const aggMask = parseAggregation(data.aggregation, horizon);
  const steering = parseSteering(data.steering, nRows, nTargets, horizon);

  let totalRows = nRows;
  let maxTextSlots = 1;
  if (steering) {
    if (steering.kind === 'preembedded') {
      const anyTags = steering.rowTags.some(tag => tag >= 0);
      for (const embeds of steering.rowEmbeds) {
        const cnt = embeds.length / TEXT_EMBED_DIM;
        maxTextSlots = Math.max(maxTextSlots, cnt + (anyTags ? 1 : 0));
      }
    } else if (steering.kind === 'ai_statements') {
      totalRows += steering.statements.length;
      maxTextSlots = 2;
    }
  }
  assertTokenBudget(totalRows, ctxLen, horizon, maxTextSlots);

  const clipNonnegative = data.clip_nonnegative ?? false;
  const snapIntegers = data.snap_integers ?? false;
  if (typeof clipNonnegative !== 'boolean' || typeof snapIntegers !== 'boolean') {
    throw new InputError('clip_nonnegative and snap_integers must be booleans');
  }

  return {
    contextRows,
    futureCov,
    nTargets,
    ctxLen,
    horizon,
    quantiles,
    aggMask,
    mode,
    steering,
    clipNonnegative,
    snapIntegers,
    isUnivariateShorthand,
  };
}

async function resolveSteering(input, env) {
  const {contextRows, futureCov, nTargets, ctxLen, horizon, steering} = input;
  if (!steering) {
    return {
      contextRows,
      futureCov,
      hasText: false,
      textEmbeds: null,
      textCounts: null,
      rowTags: null,
      scaleHints: null,
      floor: null,
      ceiling: null,
      aiMs: 0,
    };
  }

  if (steering.kind === 'preembedded') {
    const nRows = contextRows.length;
    const textCounts = new Uint32Array(nRows);
    let total = 0;
    for (let r = 0; r < nRows; r++) {
      const cnt = steering.rowEmbeds[r].length / TEXT_EMBED_DIM;
      textCounts[r] = cnt;
      total += cnt;
    }
    const textEmbeds = new Float32Array(total * TEXT_EMBED_DIM);
    let off = 0;
    for (let r = 0; r < nRows; r++) {
      textEmbeds.set(steering.rowEmbeds[r], off);
      off += steering.rowEmbeds[r].length;
    }
    return {
      contextRows,
      futureCov,
      hasText: true,
      textEmbeds,
      textCounts,
      rowTags: steering.rowTags,
      scaleHints: steering.scaleHints,
      floor: steering.floor,
      ceiling: steering.ceiling,
      aiMs: 0,
    };
  }

  if (!env.AI || typeof env.AI.run !== 'function') {
    throw new InputError(
      'Natural-language text steering requires the Cloudflare Workers AI binding (AI) or pre-embedded steering.embeds',
      503,
    );
  }

  const baseN = contextRows.length;
  const allContext = [...contextRows];
  const allFuture = futureCov ? [...futureCov] : new Array(baseN).fill(null);
  let texts;
  let rowTags;
  const rowHints = Array.from({length: baseN}, () => []);
  let floor = null;
  let ceiling = null;

  if (steering.kind === 'ai_plain') {
    texts = Array.from({length: baseN}, (_, i) =>
      i < nTargets ? `This is variate <variate_${i}>. ${steering.text}` : `This is variate <variate_${i}>.`,
    );
    rowTags = new Int32Array(baseN).fill(-1);
    if (steering.valueHints.length > 0) rowHints[0].push(...steering.valueHints);
    if (steering.floor !== null || steering.ceiling !== null) {
      floor = Array.from({length: nTargets}, () => new Float32Array(horizon).fill(steering.floor ?? -Infinity));
      ceiling = Array.from({length: nTargets}, () => new Float32Array(horizon).fill(steering.ceiling ?? Infinity));
    }
  } else {
    const ordered = [...steering.statements].sort((a, b) => (a.variateIdx ?? 0) - (b.variateIdx ?? 0));
    texts = new Array(baseN + ordered.length);
    for (let i = 0; i < baseN; i++) {
      const seenSeason = new Set();
      const parts = [];
      for (const st of ordered) {
        const applies = st.variateIdx === i || (st.variateIdx === null && i < nTargets);
        if (!applies) continue;
        if (st.type === 'seasonality') {
          if (seenSeason.has(st.sentence)) continue;
          seenSeason.add(st.sentence);
        }
        parts.push(st.sentence);
      }
      texts[i] = `This is variate <variate_${i}>.` + (parts.length ? ` ${parts.join(' ')}` : '');
    }
    rowTags = new Int32Array(baseN + ordered.length).fill(-1);
    for (let k = 0; k < ordered.length; k++) {
      const st = ordered[k];
      const vIdx = st.variateIdx ?? 0;
      texts[baseN + k] = `This is <marker_${k}> of <variate_${vIdx}>.`;
      rowTags[baseN + k] = st.typeIdx;
      const posRow = buildPositionRow(st, ctxLen, horizon);
      allContext.push(posRow.subarray(0, ctxLen));
      allFuture.push(posRow.subarray(ctxLen, ctxLen + horizon));
      if (st.valueHints.length > 0) rowHints[vIdx].push(...st.valueHints);
      if (st.floor !== null || st.ceiling !== null) {
        if (!floor) {
          floor = Array.from({length: nTargets}, () => new Float32Array(horizon).fill(-Infinity));
          ceiling = Array.from({length: nTargets}, () => new Float32Array(horizon).fill(Infinity));
        }
        const held = new Uint8Array(horizon);
        if (st.episodes.length === 0) {
          held.fill(1);
        } else {
          for (const [start, end] of st.episodes) {
            const lo = Math.max(0, start);
            const hi = Math.min(horizon - 1, end);
            for (let t = lo; t <= hi; t++) held[t] = 1;
          }
        }
        const targetsToBound = st.variateIdx === null
          ? Array.from({length: nTargets}, (_, i) => i)
          : st.variateIdx < nTargets ? [st.variateIdx] : [];
        for (const ti of targetsToBound) {
          for (let t = 0; t < horizon; t++) {
            if (!held[t]) continue;
            if (st.floor !== null && st.floor > floor[ti][t]) floor[ti][t] = st.floor;
            if (st.ceiling !== null && st.ceiling < ceiling[ti][t]) ceiling[ti][t] = st.ceiling;
          }
        }
      }
    }
  }

  const t0 = performance.now();
  const aiResult = await env.AI.run(WORKERS_AI_EMBED_MODEL, {text: texts});
  const aiMs = performance.now() - t0;
  const vectors = aiResult?.data;
  if (!Array.isArray(vectors) || vectors.length !== texts.length) {
    throw new Error('Unexpected Workers AI embedding response');
  }

  const nRows = allContext.length;
  const textCounts = new Uint32Array(nRows).fill(1);
  const textEmbeds = new Float32Array(nRows * TEXT_EMBED_DIM);
  const scale = steering.scale;
  for (let r = 0; r < nRows; r++) {
    const vec = vectors[r];
    if (!Array.isArray(vec) || vec.length !== TEXT_EMBED_DIM) {
      throw new Error(`Unexpected Workers AI embedding dim: ${vec?.length}`);
    }
    const base = r * TEXT_EMBED_DIM;
    for (let d = 0; d < TEXT_EMBED_DIM; d++) {
      textEmbeds[base + d] = vec[d] * scale;
    }
  }

  const scaleHints = new Float32Array(nRows).fill(NaN);
  for (let r = 0; r < baseN; r++) {
    if (rowHints[r].length === 0) continue;
    let sum = 0;
    let cnt = 0;
    for (const v of allContext[r]) {
      if (Number.isFinite(v)) {
        sum += v;
        cnt += 1;
      }
    }
    const mean = cnt > 0 ? sum / cnt : 0;
    let best = rowHints[r][0];
    let bestDist = Math.abs(best - mean);
    for (let i = 1; i < rowHints[r].length; i++) {
      const dist = Math.abs(rowHints[r][i] - mean);
      if (dist > bestDist) {
        bestDist = dist;
        best = rowHints[r][i];
      }
    }
    scaleHints[r] = best;
  }

  return {
    contextRows: allContext,
    futureCov: allFuture,
    hasText: true,
    textEmbeds,
    textCounts,
    rowTags,
    scaleHints,
    floor,
    ceiling,
    aiMs,
  };
}

function findExactQuantileIdx(q) {
  const hit = QUANTILE_INDEX_MAP.get(q);
  if (hit !== undefined) return hit;
  let lo = 0;
  let hi = Q_COUNT - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const v = QUANTILES_103[mid];
    if (Math.abs(v - q) < 1e-9) return mid;
    if (v < q) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

function compileQuantileBrackets(requested) {
  const nReq = requested.length;
  const loIdx = new Int32Array(nReq);
  const hiIdx = new Int32Array(nReq);
  const weights = new Float64Array(nReq);
  let qLo = 51;
  let qHi = 51;
  for (let k = 0; k < nReq; k++) {
    const qTarget = requested[k];
    const exact = findExactQuantileIdx(qTarget);
    if (exact >= 0) {
      loIdx[k] = exact;
      hiIdx[k] = exact;
      weights[k] = 0;
      if (exact < qLo) qLo = exact;
      if (exact > qHi) qHi = exact;
      continue;
    }
    if (qTarget <= QUANTILES_103[0]) {
      loIdx[k] = 0;
      hiIdx[k] = 0;
      weights[k] = 0;
      qLo = 0;
      continue;
    }
    if (qTarget >= QUANTILES_103[Q_COUNT - 1]) {
      loIdx[k] = Q_COUNT - 1;
      hiIdx[k] = Q_COUNT - 1;
      weights[k] = 0;
      qHi = Q_COUNT - 1;
      continue;
    }
    let lo = 0;
    let hi = Q_COUNT - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (QUANTILES_103[mid] <= qTarget) lo = mid;
      else hi = mid;
    }
    const ql = QUANTILES_103[lo];
    const qh = QUANTILES_103[hi];
    if (qTarget === ql || ql === qh) {
      loIdx[k] = lo;
      hiIdx[k] = lo;
      weights[k] = 0;
      if (lo < qLo) qLo = lo;
      if (lo > qHi) qHi = lo;
    } else if (qTarget === qh) {
      loIdx[k] = hi;
      hiIdx[k] = hi;
      weights[k] = 0;
      if (hi < qLo) qLo = hi;
      if (hi > qHi) qHi = hi;
    } else {
      loIdx[k] = lo;
      hiIdx[k] = hi;
      weights[k] = (qTarget - ql) / (qh - ql);
      if (lo < qLo) qLo = lo;
      if (hi > qHi) qHi = hi;
    }
  }
  return {nReq, loIdx, hiIdx, weights, qLo, qHi};
}

function getQuantileBand(requested, isAccurate, hasAgg) {
  if (hasAgg || requested === QUANTILES_103) return [0, Q_COUNT - 1];
  let qLo, qHi;
  if (requested === DEFAULT_QUANTILES) {
    qLo = 11;
    qHi = 91;
  } else {
    ({qLo, qHi} = compileQuantileBrackets(requested));
  }
  if (isAccurate) {
    const sLo = Math.min(qLo, Q_COUNT - 1 - qHi, 51);
    const sHi = Math.max(qHi, Q_COUNT - 1 - qLo, 51);
    return [sLo, sHi];
  }
  return [qLo, qHi];
}

function extractRequestedQuantiles(raw103, nTargets, horizon, requested) {
  const perTarget = new Array(nTargets);
  if (requested === DEFAULT_QUANTILES) {
    const o0 = 11 * horizon;
    const o1 = 21 * horizon;
    const o2 = 31 * horizon;
    const o3 = 41 * horizon;
    const o4 = 51 * horizon;
    const o5 = 61 * horizon;
    const o6 = 71 * horizon;
    const o7 = 81 * horizon;
    const o8 = 91 * horizon;
    for (let r = 0; r < nTargets; r++) {
      const rBase = r * Q_COUNT * horizon;
      const b0 = rBase + o0;
      const b1 = rBase + o1;
      const b2 = rBase + o2;
      const b3 = rBase + o3;
      const b4 = rBase + o4;
      const b5 = rBase + o5;
      const b6 = rBase + o6;
      const b7 = rBase + o7;
      const b8 = rBase + o8;
      const rows = new Array(horizon);
      for (let t = 0; t < horizon; t++) {
        rows[t] = [
          raw103[b0 + t],
          raw103[b1 + t],
          raw103[b2 + t],
          raw103[b3 + t],
          raw103[b4 + t],
          raw103[b5 + t],
          raw103[b6 + t],
          raw103[b7 + t],
          raw103[b8 + t],
        ];
      }
      perTarget[r] = rows;
    }
    return perTarget;
  }
  if (requested === QUANTILES_103) {
    for (let r = 0; r < nTargets; r++) {
      const rBase = r * Q_COUNT * horizon;
      const rows = new Array(horizon);
      for (let t = 0; t < horizon; t++) {
        const stepVals = new Array(Q_COUNT);
        let off = rBase + t;
        for (let q = 0; q < Q_COUNT; q++) {
          stepVals[q] = raw103[off];
          off += horizon;
        }
        rows[t] = stepVals;
      }
      perTarget[r] = rows;
    }
    return perTarget;
  }

  const {nReq, loIdx, hiIdx, weights} = compileQuantileBrackets(requested);
  const loOff = new Int32Array(nReq);
  const hiOff = new Int32Array(nReq);
  for (let k = 0; k < nReq; k++) {
    loOff[k] = loIdx[k] * horizon;
    hiOff[k] = hiIdx[k] * horizon;
  }
  for (let r = 0; r < nTargets; r++) {
    const rBase = r * Q_COUNT * horizon;
    const rows = new Array(horizon);
    for (let t = 0; t < horizon; t++) {
      const rtBase = rBase + t;
      const stepVals = new Array(nReq);
      for (let k = 0; k < nReq; k++) {
        const vLo = raw103[rtBase + loOff[k]];
        const w = weights[k];
        stepVals[k] = w === 0 ? vLo : vLo + w * (raw103[rtBase + hiOff[k]] - vLo);
      }
      rows[t] = stepVals;
    }
    perTarget[r] = rows;
  }
  return perTarget;
}

function extractRequestedAgg(aggRaw, nTargets, requested) {
  const names = ['sum', 'max', 'min'];
  const perTarget = new Array(nTargets);
  if (requested === DEFAULT_QUANTILES) {
    for (let r = 0; r < nTargets; r++) {
      const obj = {};
      for (let a = 0; a < 3; a++) {
        const base = (r * 3 + a) * Q_COUNT;
        obj[names[a]] = [
          aggRaw[base + 11],
          aggRaw[base + 21],
          aggRaw[base + 31],
          aggRaw[base + 41],
          aggRaw[base + 51],
          aggRaw[base + 61],
          aggRaw[base + 71],
          aggRaw[base + 81],
          aggRaw[base + 91],
        ];
      }
      perTarget[r] = obj;
    }
    return perTarget;
  }
  if (requested === QUANTILES_103) {
    for (let r = 0; r < nTargets; r++) {
      const obj = {};
      for (let a = 0; a < 3; a++) {
        const base = (r * 3 + a) * Q_COUNT;
        obj[names[a]] = Array.from(aggRaw.subarray(base, base + Q_COUNT));
      }
      perTarget[r] = obj;
    }
    return perTarget;
  }

  const {nReq, loIdx, hiIdx, weights} = compileQuantileBrackets(requested);
  for (let r = 0; r < nTargets; r++) {
    const obj = {};
    for (let a = 0; a < 3; a++) {
      const base = (r * 3 + a) * Q_COUNT;
      const arr = new Array(nReq);
      for (let k = 0; k < nReq; k++) {
        const vLo = aggRaw[base + loIdx[k]];
        const w = weights[k];
        arr[k] = w === 0 ? vLo : vLo + w * (aggRaw[base + hiIdx[k]] - vLo);
      }
      obj[names[a]] = arr;
    }
    perTarget[r] = obj;
  }
  return perTarget;
}

function applyPostProcessing(raw103, contextRows, nTargets, horizon, {floor, ceiling, clipNonnegative, snapIntegers, qLo = 0, qHi = Q_COUNT - 1}) {
  if (!clipNonnegative && !snapIntegers && !floor && !ceiling) return;
  for (let r = 0; r < nTargets; r++) {
    const rBase = r * Q_COUNT * horizon;
    let doClip = clipNonnegative;
    let doSnap = snapIntegers;
    if (doClip || doSnap) {
      const ctx = contextRows[r];
      for (let i = 0; i < ctx.length; i++) {
        const v = ctx[i];
        if (!Number.isFinite(v)) continue;
        if (doClip && v < 0) doClip = false;
        if (doSnap && v !== Math.round(v)) doSnap = false;
        if (!doClip && !doSnap) break;
      }
    }
    const fl = floor ? floor[r] : null;
    const ce = ceiling ? ceiling[r] : null;
    if (!doClip && !doSnap && !fl && !ce) continue;
    for (let t = 0; t < horizon; t++) {
      const lo = fl ? fl[t] : -Infinity;
      const hi = ce ? ce[t] : Infinity;
      let prev = -Infinity;
      for (let q = qLo; q <= qHi; q++) {
        let v = raw103[rBase + q * horizon + t];
        if (doClip && v < 0) v = 0;
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        if (doSnap) v = Math.round(v);
        if (q > qLo && v < prev) v = prev;
        prev = v;
        raw103[rBase + q * horizon + t] = v;
      }
    }
  }
}

async function loadModel(module, artifact, env) {
  const keySha = artifact?.totalSha256 ?? artifact?.sha256;
  const hasRange = Number.isSafeInteger(artifact?.rangeOffset) && artifact.rangeOffset >= 0;
  if (!artifact || !Number.isSafeInteger(artifact.size) || artifact.size < 16 || artifact.size > MAX_ARTIFACT ||
      !/^[a-f0-9]{64}$/.test(artifact.sha256) || !/^[a-f0-9]{64}$/.test(keySha) ||
      artifact.key !== `chronos-3/${keySha}.bin`) {
    throw new Error('Invalid Chronos-3 build artifact metadata');
  }
  const size = artifact.size;
  let body;
  let skipBytes = 0;
  let sizeOk = false;
  if (env.ARTIFACTS) {
    const object = hasRange
      ? await env.ARTIFACTS.get(artifact.key, {range: {offset: artifact.rangeOffset, length: size}})
      : await env.ARTIFACTS.get(artifact.key);
    if (object) {
      sizeOk = hasRange
        ? object.size >= artifact.rangeOffset + size
        : object.size === size;
      body = object.body;
    }
  } else if (env.ARTIFACT_DISK) {
    const reqInit = hasRange
      ? {headers: {Range: `bytes=${artifact.rangeOffset}-${artifact.rangeOffset + size - 1}`}}
      : undefined;
    const response = await env.ARTIFACT_DISK.fetch(`http://artifact/${artifact.key}`, reqInit);
    if (response.ok) {
      const contentLen = Number(response.headers.get('content-length'));
      if (hasRange && response.status === 206) {
        sizeOk = contentLen === size;
      } else if (hasRange) {
        sizeOk = contentLen >= artifact.rangeOffset + size;
        skipBytes = artifact.rangeOffset;
      } else {
        sizeOk = contentLen === size;
      }
      body = response.body;
    } else {
      await response.body?.cancel();
    }
  }
  if (!sizeOk || !body) {
    await body?.cancel();
    throw new Error(`Missing or wrong-size Chronos-3 artifact: ${artifact.key}`);
  }
  const {exports} = new WebAssembly.Instance(module);
  const expectedBytes = exports.expected_weight_bytes();
  if (expectedBytes !== 0 && expectedBytes !== size) {
    await body.cancel();
    throw new Error(`Artifact byte size ${size} does not match WASM expected ${expectedBytes}`);
  }
  const pointer = exports.reserve_weights(size);
  if (!pointer) {
    await body.cancel();
    throw new Error('Cannot reserve Chronos-3 weight memory');
  }
  const target = new Uint8Array(exports.memory.buffer, pointer, size);
  const useDigestStream = typeof crypto.DigestStream === 'function';
  const digest = useDigestStream ? new crypto.DigestStream('SHA-256') : null;
  const writer = digest ? digest.getWriter() : null;
  const checksum = digest ? digest.digest.then(toHex, () => null) : null;
  const reader = body.getReader({mode: 'byob'});
  let buffer = new Uint8Array(ARTIFACT_CHUNK);
  let offset = 0;
  let skipped = 0;
  try {
    while (true) {
      const {done, value} = await reader.read(buffer);
      if (done) break;
      let slice = value;
      if (skipped < skipBytes) {
        const drop = Math.min(skipBytes - skipped, slice.byteLength);
        skipped += drop;
        if (drop === slice.byteLength) {
          buffer = new Uint8Array(value.buffer);
          continue;
        }
        slice = slice.subarray(drop);
      }
      if (hasRange && skipBytes > 0 && offset + slice.byteLength > size) {
        slice = slice.subarray(0, size - offset);
      } else if (offset + slice.byteLength > size) {
        throw new Error('Oversize Chronos-3 artifact stream');
      }
      target.set(slice, offset);
      offset += slice.byteLength;
      if (writer) await writer.write(slice);
      buffer = new Uint8Array(value.buffer);
      if (hasRange && skipBytes > 0 && offset === size) {
        await reader.cancel();
        break;
      }
    }
    if (writer) await writer.close();
    const gotSha = checksum ? await checksum : toHex(await crypto.subtle.digest('SHA-256', target));
    if (offset !== size || gotSha !== artifact.sha256 || !exports.finish_weights()) {
      throw new Error('Invalid Chronos-3 model artifact');
    }
  } catch (error) {
    await Promise.allSettled([reader.cancel(), writer ? writer.abort() : Promise.resolve()]);
    throw error;
  } finally {
    reader.releaseLock();
    if (writer) writer.releaseLock();
  }
  return exports;
}

function writeFrontInputs(engine, {contextRows, futureCov, ctxLen, horizon, hasText, textEmbeds, textCounts, rowTags, scaleHints, aggMask}) {
  const nRows = contextRows.length;
  if (
    !Number.isInteger(nRows) || nRows < 1 || nRows > MAX_ROWS ||
    !Number.isInteger(ctxLen) || ctxLen < 1 || ctxLen > MAX_CONTEXT ||
    !Number.isInteger(horizon) || horizon < 1 || horizon > MAX_HORIZON ||
    nRows * ctxLen > MAX_ROWS * MAX_CONTEXT ||
    nRows * horizon > MAX_ROWS * MAX_HORIZON ||
    (futureCov !== null && futureCov.length !== nRows)
  ) {
    throw new InputError('WASM front input dimensions exceed buffer capacity');
  }
  for (let r = 0; r < nRows; r++) {
    if (contextRows[r].length !== ctxLen || (futureCov !== null && futureCov[r] !== null && futureCov[r].length !== horizon)) {
      throw new InputError('WASM front row length mismatch');
    }
  }
  if (hasText) {
    if (
      !textCounts || textCounts.length !== nRows ||
      !rowTags || rowTags.length !== nRows ||
      !scaleHints || scaleHints.length !== nRows ||
      !textEmbeds
    ) {
      throw new InputError('WASM text input buffer length mismatch');
    }
    let totalVecs = 0;
    for (let r = 0; r < nRows; r++) {
      const cnt = textCounts[r];
      if (cnt > MAX_TEXT_SLOTS - 1) {
        throw new InputError(`WASM text slot count ${cnt} exceeds ${MAX_TEXT_SLOTS - 1}`);
      }
      totalVecs += cnt;
    }
    if (totalVecs > MAX_TOTAL_TEXT_VECS || textEmbeds.length !== totalVecs * TEXT_EMBED_DIM) {
      throw new InputError('WASM text embedding buffer exceeds capacity');
    }
  }
  if (aggMask && aggMask.length !== horizon) {
    throw new InputError('WASM aggregation mask length mismatch');
  }

  const ctxDst = new Float32Array(engine.memory.buffer, engine.context_ptr(), nRows * ctxLen);
  for (let r = 0; r < nRows; r++) {
    ctxDst.set(contextRows[r], r * ctxLen);
  }
  const futDst = new Float32Array(engine.memory.buffer, engine.future_cov_ptr(), nRows * horizon);
  if (futureCov === null) {
    futDst.fill(NaN);
  } else {
    for (let r = 0; r < nRows; r++) {
      if (futureCov[r] === null) {
        futDst.fill(NaN, r * horizon, (r + 1) * horizon);
      } else {
        futDst.set(futureCov[r], r * horizon);
      }
    }
  }
  if (hasText) {
    new Uint32Array(engine.memory.buffer, engine.text_counts_ptr(), nRows).set(textCounts);
    new Int32Array(engine.memory.buffer, engine.row_tags_ptr(), nRows).set(rowTags);
    new Float32Array(engine.memory.buffer, engine.scale_hints_ptr(), nRows).set(scaleHints);
    if (textEmbeds.length > 0) {
      new Float32Array(engine.memory.buffer, engine.text_embeds_ptr(), textEmbeds.length).set(textEmbeds);
    }
  }
  if (aggMask) {
    new Uint8Array(engine.memory.buffer, engine.agg_mask_ptr(), horizon).set(aggMask);
  }
}

function repeatInterleave(arr, factor) {
  const out = new Float32Array(arr.length * factor);
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    const base = i * factor;
    for (let k = 0; k < factor; k++) out[base + k] = v;
  }
  return out;
}

function negateArray(arr) {
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = -arr[i];
  return out;
}

function canUpsample(contextRows, horizon, nTargets, hasText, hasAgg) {
  if (hasText || hasAgg) return false;
  if (UPSAMPLING_FACTOR * horizon > MAX_HORIZON || nTargets * UPSAMPLING_FACTOR * horizon > MAX_TARGET_HORIZON) {
    return false;
  }
  const keep = Math.min(UPSAMPLING_MAX_HISTORY, MAX_CONTEXT / UPSAMPLING_FACTOR);
  const passCtxLen = Math.min(contextRows[0].length, keep) * UPSAMPLING_FACTOR;
  const passHorizon = horizon * UPSAMPLING_FACTOR;
  const totalTokens = 4 + Math.ceil(passCtxLen / PATCH) + Math.ceil(passHorizon / PATCH);
  if (totalTokens > MAX_TOKENS || contextRows.length * totalTokens > MAX_ROW_TOKENS) {
    return false;
  }
  let maxLen = 0;
  for (const row of contextRows) {
    let firstObs = -1;
    for (let i = 0; i < row.length; i++) {
      if (Number.isFinite(row[i])) {
        firstObs = i;
        break;
      }
    }
    const len = firstObs === -1 ? 0 : row.length - firstObs;
    if (len > maxLen) maxLen = len;
  }
  return maxLen > 0 && maxLen <= keep;
}

function buildRuntime({module, artifact, role}) {
  let engine;
  let loading;
  let pending = 0;
  let serial = Promise.resolve();

  async function ensureEngine(env, ctx) {
    if (engine) return engine;
    if (!loading) {
      loading = loadModel(module, artifact, env)
        .then(value => {
          engine = value;
        })
        .finally(() => {
          loading = undefined;
        });
      ctx.waitUntil(loading.catch(() => {}));
    }
    await loading;
    return engine;
  }

  async function executeSinglePass(eng, passParams, env, qLo = 0, qHi = Q_COUNT - 1) {
    const {contextRows, futureCov, nTargets, ctxLen, horizon, hasText, aggMask} = passParams;
    const nRows = contextRows.length;
    const hasAgg = aggMask !== null;
    writeFrontInputs(eng, passParams);
    if (role === 'mini' && typeof eng.set_quantile_range === 'function') {
      eng.set_quantile_range(qLo, qHi);
    }
    if (!eng.run_forecast(nRows, nTargets, ctxLen, horizon, hasText ? 1 : 0, hasAgg ? 1 : 0)) {
      throw new Error('Chronos-3 front/inference execution failed');
    }
    if (role === 'mini') {
      const raw103 = new Float32Array(eng.memory.buffer, eng.result_ptr(), nTargets * Q_COUNT * horizon);
      if (hasAgg && typeof eng.variant_id === 'function' && eng.variant_id() === 4) {
        if (!env.CHRONOS_AGG || typeof env.CHRONOS_AGG.fetch !== 'function') {
          throw new InputError('Aggregation requires the CHRONOS_AGG sidecar binding', 501);
        }
        const hLen = eng.handoff_len();
        const handoff = new Uint8Array(eng.memory.buffer, eng.handoff_ptr(), hLen).slice();
        const tAgg0 = performance.now();
        const resp = await env.CHRONOS_AGG.fetch('http://agg/agg', {
          method: 'POST',
          headers: {'content-type': 'application/octet-stream'},
          body: handoff,
        });
        const aggMs = performance.now() - tAgg0;
        if (!resp.ok) {
          const msg = await resp.text().catch(() => '');
          throw new Error(`Aggregation sidecar failed (${resp.status}): ${msg}`);
        }
        const aggLinearBytes = Number(resp.headers.get('x-chronos-linear-bytes') ?? '0');
        const buf = await resp.arrayBuffer();
        const expectedF32 = nTargets * 3 * Q_COUNT;
        if (buf.byteLength !== expectedF32 * 4) {
          throw new Error(`Unexpected agg sidecar byte length ${buf.byteLength}, expected ${expectedF32 * 4}`);
        }
        return {
          raw103: raw103.slice(),
          aggRaw: new Float32Array(buf),
          handoffBytes: hLen,
          backLinearBytes: aggLinearBytes,
          backMs: aggMs,
        };
      }
      const aggRaw = hasAgg
        ? new Float32Array(eng.memory.buffer, eng.agg_result_ptr(), nTargets * 3 * Q_COUNT)
        : null;
      return {raw103, aggRaw, handoffBytes: 0, backLinearBytes: 0, backMs: 0};
    }

    // 2-Worker small-front -> Service Binding -> small-back
    if (!env.CHRONOS_BACK || typeof env.CHRONOS_BACK.fetch !== 'function') {
      throw new Error('Missing CHRONOS_BACK service binding');
    }
    const hLen = eng.handoff_len();
    const handoff = new Uint8Array(eng.memory.buffer, eng.handoff_ptr(), hLen).slice();
    const tBack0 = performance.now();
    const resp = await env.CHRONOS_BACK.fetch('http://back/shard', {
      method: 'POST',
      headers: {'content-type': 'application/octet-stream'},
      body: handoff,
    });
    const backMs = performance.now() - tBack0;
    if (!resp.ok) {
      const msg = await resp.text().catch(() => '');
      throw new Error(`Back shard failed (${resp.status}): ${msg}`);
    }
    const backLinearBytes = Number(resp.headers.get('x-chronos-linear-bytes') ?? '0');
    const buf = await resp.arrayBuffer();
    const expectedF32 = nTargets * Q_COUNT * horizon + (hasAgg ? nTargets * 3 * Q_COUNT : 0);
    if (buf.byteLength !== expectedF32 * 4) {
      throw new Error(`Unexpected back shard byte length ${buf.byteLength}, expected ${expectedF32 * 4}`);
    }
    const allF32 = new Float32Array(buf);
    const nOut = nTargets * Q_COUNT * horizon;
    const raw103 = allF32.subarray(0, nOut);
    const aggRaw = hasAgg ? allF32.subarray(nOut) : null;
    return {raw103, aggRaw, handoffBytes: hLen, backLinearBytes, backMs};
  }

  async function executeWithMode(eng, resolved, input, env) {
    const {nTargets, ctxLen, horizon, aggMask, mode} = input;
    const basePass = {
      contextRows: resolved.contextRows,
      futureCov: resolved.futureCov,
      nTargets,
      ctxLen,
      horizon,
      hasText: resolved.hasText,
      textEmbeds: resolved.textEmbeds,
      textCounts: resolved.textCounts,
      rowTags: resolved.rowTags,
      scaleHints: resolved.scaleHints,
      aggMask,
    };

    const [qLo, qHi] = role === 'mini'
      ? getQuantileBand(input.quantiles, mode === 'accurate' && !resolved.hasText && aggMask === null, aggMask !== null)
      : [0, Q_COUNT - 1];

    if (mode !== 'accurate' || resolved.hasText || aggMask !== null) {
      const out = await executeSinglePass(eng, basePass, env, qLo, qHi);
      return {...out, qLo, qHi};
    }

    if (role === 'mini' && typeof eng.run_forecast_accurate === 'function') {
      writeFrontInputs(eng, basePass);
      if (typeof eng.set_quantile_range === 'function') eng.set_quantile_range(qLo, qHi);
      if (!eng.run_forecast_accurate(resolved.contextRows.length, nTargets, ctxLen, horizon)) {
        throw new Error('Chronos-3 accurate inference failed');
      }
      const raw103 = new Float32Array(eng.memory.buffer, eng.result_ptr(), nTargets * Q_COUNT * horizon);
      return {raw103, aggRaw: null, handoffBytes: 0, backLinearBytes: 0, backMs: 0, qLo, qHi};
    }

    // Accurate mode = Chronos-3 TTA (context_upsampling + symmetric_averaging)
    const doUpsample = canUpsample(resolved.contextRows, horizon, nTargets, resolved.hasText, aggMask !== null);
    let passCtx = resolved.contextRows;
    let passFut = resolved.futureCov;
    let passCtxLen = ctxLen;
    let passHorizon = horizon;

    if (doUpsample) {
      const keep = Math.min(UPSAMPLING_MAX_HISTORY, MAX_CONTEXT / UPSAMPLING_FACTOR);
      passCtx = resolved.contextRows.map(r => repeatInterleave(r.subarray(Math.max(0, r.length - keep)), UPSAMPLING_FACTOR));
      passFut = resolved.futureCov ? resolved.futureCov.map(r => (r ? repeatInterleave(r, UPSAMPLING_FACTOR) : null)) : null;
      passCtxLen = passCtx[0].length;
      passHorizon = horizon * UPSAMPLING_FACTOR;
    }

    const posRes = await executeSinglePass(eng, {
      ...basePass,
      contextRows: passCtx,
      futureCov: passFut,
      ctxLen: passCtxLen,
      horizon: passHorizon,
    }, env);

    // Check which targets are floored at zero (skip mirroring for those)
    const floored = resolved.contextRows.slice(0, nTargets).map(row => {
      let mn = Infinity;
      for (let i = 0; i < row.length; i++) {
        if (Number.isFinite(row[i]) && row[i] < mn) mn = row[i];
      }
      return mn === 0;
    });

    let combined = posRes.raw103;
    let handoffBytes = posRes.handoffBytes;
    let backLinearBytes = posRes.backLinearBytes;
    let backMs = posRes.backMs;

    if (!floored.every(Boolean)) {
      const negRes = await executeSinglePass(eng, {
        ...basePass,
        contextRows: passCtx.map(negateArray),
        futureCov: passFut ? passFut.map(r => (r ? negateArray(r) : null)) : null,
        ctxLen: passCtxLen,
        horizon: passHorizon,
      }, env);
      handoffBytes += negRes.handoffBytes;
      backLinearBytes = Math.max(backLinearBytes, negRes.backLinearBytes);
      backMs += negRes.backMs;

      const avg = new Float32Array(posRes.raw103.length);
      for (let r = 0; r < nTargets; r++) {
        const rBase = r * Q_COUNT * passHorizon;
        if (floored[r]) {
          avg.set(posRes.raw103.subarray(rBase, rBase + Q_COUNT * passHorizon), rBase);
        } else {
          for (let q = 0; q < Q_COUNT; q++) {
            const mirrorQ = Q_COUNT - 1 - q;
            for (let t = 0; t < passHorizon; t++) {
              const pVal = posRes.raw103[rBase + q * passHorizon + t];
              const nVal = -negRes.raw103[rBase + mirrorQ * passHorizon + t];
              avg[rBase + q * passHorizon + t] = 0.5 * (pVal + nVal);
            }
          }
        }
      }
      combined = avg;
    }

    if (doUpsample) {
      const down = new Float32Array(nTargets * Q_COUNT * horizon);
      for (let r = 0; r < nTargets; r++) {
        const srcBase = r * Q_COUNT * passHorizon;
        const dstBase = r * Q_COUNT * horizon;
        for (let q = 0; q < Q_COUNT; q++) {
          for (let t = 0; t < horizon; t++) {
            let s = 0;
            const o = srcBase + q * passHorizon + t * UPSAMPLING_FACTOR;
            for (let k = 0; k < UPSAMPLING_FACTOR; k++) s += combined[o + k];
            down[dstBase + q * horizon + t] = s / UPSAMPLING_FACTOR;
          }
        }
      }
      combined = down;
    }

    return {raw103: combined, aggRaw: null, handoffBytes, backLinearBytes, backMs};
  }

  return {
    async fetch(request, env, ctx) {
      const path = new URL(request.url).pathname;
      if (path === '/health' && request.method === 'GET') {
        return Response.json({
          status: 'ok',
          model: artifact?.model ?? `chronos-3-${role}`,
          variant: artifact?.variant ?? role,
          format: artifact?.format ?? 'C3EDGE01',
        });
      }

      if (role === 'small-agg') {
        if (path !== '/agg') return Response.json({error: 'Not found'}, {status: 404});
        if (request.method !== 'POST') return Response.json({error: 'Method not allowed'}, {status: 405, headers: {allow: 'POST'}});
        if (Number(request.headers.get('content-length')) > MAX_SHARD_BODY) {
          return Response.json({error: 'Aggregation handoff too large'}, {status: 413});
        }
        const buf = await request.arrayBuffer();
        if (buf.byteLength < 16 || buf.byteLength > MAX_SHARD_BODY) {
          return Response.json({error: 'Invalid aggregation handoff size'}, {status: 400});
        }
        const view = new DataView(buf);
        const magic = String.fromCharCode(...new Uint8Array(buf, 0, 8));
        if (magic !== 'C3AGG001') {
          return Response.json({error: 'Invalid aggregation handoff magic'}, {status: 400});
        }
        const nTargets = view.getUint32(8, true);

        if (pending >= MAX_PENDING) {
          return Response.json({error: 'Isolate busy'}, {status: 429});
        }
        pending += 1;
        const job = serial.then(async () => {
          let eng;
          try {
            eng = await ensureEngine(env, ctx);
          } catch (error) {
            console.error('Chronos-3 agg sidecar initialization failed:', error);
            return Response.json({error: 'Model unavailable'}, {status: 503});
          }
          if (buf.byteLength > eng.handoff_capacity()) {
            return Response.json({error: 'Handoff exceeds agg sidecar capacity'}, {status: 413});
          }
          new Uint8Array(eng.memory.buffer, eng.handoff_ptr(), buf.byteLength).set(new Uint8Array(buf));
          if (!eng.run_agg(buf.byteLength)) {
            return Response.json({error: 'Aggregation sidecar execution failed'}, {status: 500});
          }
          const nAgg = nTargets * 3 * Q_COUNT;
          const out = new Float32Array(eng.memory.buffer, eng.agg_result_ptr(), nAgg).slice();
          const headers = {'content-type': 'application/octet-stream'};
          if (env.LOCAL_DIAGNOSTICS === '1') {
            headers['x-chronos-linear-bytes'] = String(eng.memory.buffer.byteLength);
          }
          return new Response(out.buffer, {headers});
        });
        serial = job.catch(() => {});
        try {
          return await job;
        } finally {
          pending -= 1;
        }
      }

      if (role === 'small-back') {
        if (path !== '/shard') return Response.json({error: 'Not found'}, {status: 404});
        if (request.method !== 'POST') return Response.json({error: 'Method not allowed'}, {status: 405, headers: {allow: 'POST'}});
        if (Number(request.headers.get('content-length')) > MAX_SHARD_BODY) {
          return Response.json({error: 'Handoff payload too large'}, {status: 413});
        }
        const buf = await request.arrayBuffer();
        if (buf.byteLength < 40 || buf.byteLength > MAX_SHARD_BODY) {
          return Response.json({error: 'Invalid handoff payload size'}, {status: 400});
        }
        const view = new DataView(buf);
        const magic = String.fromCharCode(...new Uint8Array(buf, 0, 8));
        if (magic !== 'C3SHARD1') {
          return Response.json({error: 'Invalid handoff magic'}, {status: 400});
        }
        const nTargets = view.getUint32(12, true);
        const horizon = view.getUint32(32, true);
        const hasAgg = view.getUint32(36, true) !== 0;

        if (pending >= MAX_PENDING) {
          return Response.json({error: 'Isolate busy'}, {status: 429});
        }
        pending += 1;
        const job = serial.then(async () => {
          let eng;
          try {
            eng = await ensureEngine(env, ctx);
          } catch (error) {
            console.error('Chronos-3 back shard initialization failed:', error);
            return Response.json({error: 'Model unavailable'}, {status: 503});
          }
          if (buf.byteLength > eng.handoff_capacity()) {
            return Response.json({error: 'Handoff exceeds shard capacity'}, {status: 413});
          }
          new Uint8Array(eng.memory.buffer, eng.handoff_ptr(), buf.byteLength).set(new Uint8Array(buf));
          if (!eng.run_back(buf.byteLength)) {
            return Response.json({error: 'Back shard execution failed'}, {status: 500});
          }
          const nOut = nTargets * Q_COUNT * horizon;
          const nAgg = hasAgg ? nTargets * 3 * Q_COUNT : 0;
          const out = new Float32Array(nOut + nAgg);
          out.set(new Float32Array(eng.memory.buffer, eng.result_ptr(), nOut), 0);
          if (hasAgg) {
            out.set(new Float32Array(eng.memory.buffer, eng.agg_result_ptr(), nAgg), nOut);
          }
          const headers = {'content-type': 'application/octet-stream'};
          if (env.LOCAL_DIAGNOSTICS === '1') {
            headers['x-chronos-linear-bytes'] = String(eng.memory.buffer.byteLength);
          }
          return new Response(out.buffer, {headers});
        });
        serial = job.catch(() => {});
        try {
          return await job;
        } finally {
          pending -= 1;
        }
      }

      // Front or Mini worker: POST /forecast
      if (path !== '/forecast') return Response.json({error: 'Not found'}, {status: 404});
      if (request.method !== 'POST') return Response.json({error: 'Method not allowed'}, {status: 405, headers: {allow: 'POST'}});

      let input;
      try {
        input = await readForecastInput(request);
      } catch (error) {
        if (!(error instanceof InputError)) throw error;
        return Response.json({error: error.message}, {status: error.status});
      }
      if (input.aggMask !== null && artifact?.variantId === 4 && (!env.CHRONOS_AGG || typeof env.CHRONOS_AGG.fetch !== 'function')) {
        return Response.json({error: 'Aggregation requires the CHRONOS_AGG sidecar binding'}, {status: 501});
      }

      let resolved;
      try {
        resolved = await resolveSteering(input, env);
      } catch (error) {
        if (error instanceof InputError) {
          return Response.json({error: error.message}, {status: error.status});
        }
        console.error('Chronos-3 text steering embedding failed:', error);
        return Response.json({error: 'Text steering embedding failed'}, {status: 502});
      }

      if (pending >= MAX_PENDING) {
        return Response.json({error: 'Isolate busy'}, {status: 429});
      }
      pending += 1;
      const job = serial.then(async () => {
        let eng;
        try {
          eng = await ensureEngine(env, ctx);
        } catch (error) {
          console.error(`Chronos-3 (${role}) initialization failed:`, error);
          return Response.json({error: 'Model unavailable'}, {status: 503});
        }
        let res;
        try {
          res = await executeWithMode(eng, resolved, input, env);
        } catch (error) {
          console.error(`Chronos-3 (${role}) inference failed:`, error);
          return Response.json({error: 'Model inference failed'}, {status: 500});
        }
        applyPostProcessing(res.raw103, resolved.contextRows, input.nTargets, input.horizon, {
          floor: resolved.floor,
          ceiling: resolved.ceiling,
          clipNonnegative: input.clipNonnegative,
          snapIntegers: input.snapIntegers,
          qLo: res.qLo ?? 0,
          qHi: res.qHi ?? Q_COUNT - 1,
        });

        const perTarget = extractRequestedQuantiles(res.raw103, input.nTargets, input.horizon, input.quantiles);
        const body = {
          quantiles: input.quantiles,
          values: input.nTargets === 1 ? perTarget[0] : perTarget,
        };
        if (res.aggRaw) {
          const perTargetAgg = extractRequestedAgg(res.aggRaw, input.nTargets, input.quantiles);
          body.aggregations = input.nTargets === 1 ? perTargetAgg[0] : perTargetAgg;
        }
        const headers = {};
        if (env.LOCAL_DIAGNOSTICS === '1') {
          headers['x-chronos-linear-bytes'] = String(eng.memory.buffer.byteLength);
          if (res.handoffBytes > 0) headers['x-chronos-handoff-bytes'] = String(res.handoffBytes);
          if (res.backLinearBytes > 0) headers['x-chronos-back-linear-bytes'] = String(res.backLinearBytes);
          if (res.backMs > 0) headers['x-chronos-back-ms'] = res.backMs.toFixed(2);
          if (resolved.aiMs > 0) headers['x-chronos-ai-ms'] = resolved.aiMs.toFixed(2);
        }
        return Response.json(body, Object.keys(headers).length ? {headers} : undefined);
      });
      serial = job.catch(() => {});
      try {
        return await job;
      } finally {
        pending -= 1;
      }
    },
  };
}

export function createChronos3Worker(module, artifact) {
  return buildRuntime({module, artifact, role: 'mini'});
}

export function createChronos3FrontWorker(module, artifact) {
  return buildRuntime({module, artifact, role: 'small-front'});
}

export function createChronos3BackWorker(module, artifact) {
  return buildRuntime({module, artifact, role: 'small-back'});
}

export function createChronos3AggWorker(module, artifact) {
  const slice = {
    ...artifact,
    variant: 'small-agg',
    variantId: artifact.aggVariantId ?? 5,
    size: artifact.aggSize,
    sha256: artifact.aggSha256,
    rangeOffset: artifact.aggOffset,
  };
  return buildRuntime({module, artifact: slice, role: 'small-agg'});
}
