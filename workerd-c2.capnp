using Workerd = import "/workerd/workerd.capnp";

const config :Workerd.Config = (
  services = [
    (name = "chronos-2-edge", worker = (
      compatibilityDate = "2026-12-01",
      modules = [
        (name = "c2-index.mjs", esModule = embed "worker/c2-index.mjs"),
        (name = "handler.mjs", esModule = embed "worker/handler.mjs"),
        (name = "generated/engine.wasm", wasm = embed "worker/generated/engine.wasm"),
        (name = "generated/artifact.json", json = embed "worker/generated/artifact.json"),
      ],
      bindings = [
        (name = "ARTIFACT_DISK", service = "artifact"),
        (name = "LOCAL_DIAGNOSTICS", text = "1"),
      ],
    )),
    (name = "artifact", disk = (path = ".cache/artifacts", writable = false)),
  ],
  sockets = [(name = "http", address = "127.0.0.1:8792", http = (), service = "chronos-2-edge")],
);
