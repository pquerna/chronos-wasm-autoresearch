import engine from './generated/engine-c3-small-back.wasm';
import artifact from './generated/artifact-c3-small-back.json';
import {createChronos3BackWorker} from './chronos3-handler.mjs';

export default createChronos3BackWorker(engine, artifact);
