using Workerd = import "/workerd/workerd.capnp";

const config :Workerd.Config = (
  services = [
    (name = "chronos-3-small-front", worker = (
      compatibilityDate = "2026-12-01",
      modules = [
        (name = "c3-small-front.mjs", esModule = embed "worker/c3-small-front.mjs"),
        (name = "chronos3-handler.mjs", esModule = embed "worker/chronos3-handler.mjs"),
        (name = "generated/engine-c3-small-front.wasm", wasm = embed "worker/generated/engine-c3-small-front.wasm"),
        (name = "generated/artifact-c3-small-front.json", json = embed "worker/generated/artifact-c3-small-front.json"),
      ],
      bindings = [
        (name = "ARTIFACT_DISK", service = "artifact"),
        (name = "CHRONOS_BACK", service = "chronos-3-small-back"),
        (name = "LOCAL_DIAGNOSTICS", text = "1"),
      ],
    )),
    (name = "chronos-3-small-back", worker = (
      compatibilityDate = "2026-12-01",
      modules = [
        (name = "c3-small-back.mjs", esModule = embed "worker/c3-small-back.mjs"),
        (name = "chronos3-handler.mjs", esModule = embed "worker/chronos3-handler.mjs"),
        (name = "generated/engine-c3-small-back.wasm", wasm = embed "worker/generated/engine-c3-small-back.wasm"),
        (name = "generated/artifact-c3-small-back.json", json = embed "worker/generated/artifact-c3-small-back.json"),
      ],
      bindings = [
        (name = "ARTIFACT_DISK", service = "artifact"),
        (name = "LOCAL_DIAGNOSTICS", text = "1"),
      ],
    )),
    (name = "artifact", disk = (path = ".cache/artifacts", writable = false)),
  ],
  sockets = [(name = "http", address = "127.0.0.1:8791", http = (), service = "chronos-3-small-front")],
);
