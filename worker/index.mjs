import engine from './generated/engine.wasm';
import artifact from './generated/artifact.json';
import {createWorker} from './handler.mjs';

export default createWorker(engine, artifact);
