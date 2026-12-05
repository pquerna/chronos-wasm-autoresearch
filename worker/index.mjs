import engine from './generated/engine-c3-mini.wasm';
import artifact from './generated/artifact-c3-mini.json';
import {createChronos3Worker} from './chronos3-handler.mjs';

export default createChronos3Worker(engine, artifact);
