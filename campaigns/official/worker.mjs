import engine from './engine.wasm';
import artifact from './artifact.json';
import {createWorker} from './handler.mjs';
export default createWorker(engine, artifact, {
  supportMissing: true, minContext: 1, maxContext: 8192, maxHorizon: 1024, maxBody: 512 * 1024,
  quantiles: [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9],
});
