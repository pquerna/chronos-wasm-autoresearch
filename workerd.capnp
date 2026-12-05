using Workerd = import "/workerd/workerd.capnp";

const config :Workerd.Config = (
  services = [
    (name = "chronos-3-mini", worker = (
      compatibilityDate = "2026-12-01",
      modules = [
        (name = "index.mjs", esModule = embed "worker/index.mjs"),
        (name = "chronos3-handler.mjs", esModule = embed "worker/chronos3-handler.mjs"),
        (name = "generated/engine-c3-mini.wasm", wasm = embed "worker/generated/engine-c3-mini.wasm"),
        (name = "generated/artifact-c3-mini.json", json = embed "worker/generated/artifact-c3-mini.json"),
      ],
      bindings = [
        (name = "ARTIFACT_DISK", service = "artifact"),
        (name = "LOCAL_DIAGNOSTICS", text = "1"),
      ],
    )),
    (name = "artifact", disk = (path = ".cache/artifacts", writable = false)),
  ],
  sockets = [(name = "http", address = "127.0.0.1:8787", http = (), service = "chronos-3-mini")],
);
