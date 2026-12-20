import engine from './generated/engine-c3-small-1w.wasm';
import artifact from './generated/artifact-c3-small-1w.json';
import {createChronos3Worker} from './chronos3-handler.mjs';

export default createChronos3Worker(engine, artifact);
