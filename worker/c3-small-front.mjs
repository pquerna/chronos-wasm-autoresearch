import engine from './generated/engine-c3-small-front.wasm';
import artifact from './generated/artifact-c3-small-front.json';
import {createChronos3FrontWorker} from './chronos3-handler.mjs';

export default createChronos3FrontWorker(engine, artifact);
