import engine from './generated/engine-c3-small-agg.wasm';
import artifact from './generated/artifact-c3-small-1w.json';
import {createChronos3AggWorker} from './chronos3-handler.mjs';

export default createChronos3AggWorker(engine, artifact);
