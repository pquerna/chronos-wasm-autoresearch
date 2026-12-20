using Workerd = import "/workerd/workerd.capnp";

const config :Workerd.Config = (
  services = [
    (name = "chronos-3-small-1w", worker = (
      compatibilityDate = "2026-12-01",
      modules = [
        (name = "index.mjs", esModule = embed "worker/c3-small-1w.mjs"),
        (name = "chronos3-handler.mjs", esModule = embed "worker/chronos3-handler.mjs"),
        (name = "generated/engine-c3-small-1w.wasm", wasm = embed "worker/generated/engine-c3-small-1w.wasm"),
        (name = "generated/artifact-c3-small-1w.json", json = embed "worker/generated/artifact-c3-small-1w.json"),
      ],
      bindings = [
        (name = "ARTIFACT_DISK", service = "artifact"),
        (name = "CHRONOS_AGG", service = "chronos-3-small-agg"),
        (name = "LOCAL_DIAGNOSTICS", text = "1"),
      ],
    )),
    (name = "chronos-3-small-agg", worker = (
      compatibilityDate = "2026-12-01",
      modules = [
        (name = "c3-small-agg.mjs", esModule = embed "worker/c3-small-agg.mjs"),
        (name = "chronos3-handler.mjs", esModule = embed "worker/chronos3-handler.mjs"),
        (name = "generated/engine-c3-small-agg.wasm", wasm = embed "worker/generated/engine-c3-small-agg.wasm"),
        (name = "generated/artifact-c3-small-1w.json", json = embed "worker/generated/artifact-c3-small-1w.json"),
      ],
      bindings = [
        (name = "ARTIFACT_DISK", service = "artifact"),
        (name = "LOCAL_DIAGNOSTICS", text = "1"),
      ],
    )),
    (name = "artifact", disk = (path = ".cache/artifacts", writable = false)),
  ],
  sockets = [(name = "http", address = "127.0.0.1:8789", http = (), service = "chronos-3-small-1w")],
);
