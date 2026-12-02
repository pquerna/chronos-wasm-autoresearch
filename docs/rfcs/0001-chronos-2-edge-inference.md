# RFC: Chronos-2 Edge Inference — Autonomous Research for Specialized WebAssembly Inference

**Status:** Proposed  
**Date:** December 2, 2026  
**Primary target:** Cloudflare Workers  
**Secondary target:** Modern web browsers  
**Model:** Amazon Chronos-2  
**Research methodology:** Autonomous, empirical systems optimization

## 1. Abstract

Build an extremely specialized, CPU-native implementation of Amazon's Chronos-2 time-series foundation model, capable of executing entirely within a single Cloudflare Worker.

The project will explore the limits of model-specific inference optimization within the constrained WebAssembly execution environment. Rather than adapting a general-purpose machine learning runtime, we will develop an inference implementation whose design can exploit every known property of the model, forecasting domain, input contract, and target execution environment.

The implementation will be developed through an autonomous research process, in which coding agents continuously propose, implement, measure, validate, and retain improvements.

The project is intentionally prescriptive about its objectives, constraints, and evaluation criteria, but intentionally unprescriptive about implementation techniques.

The resulting system should make high-quality, probabilistic time-series forecasting available as an inexpensive, ubiquitous, serverless computing primitive.

## 2. Thesis

Modern machine learning inference infrastructure is predominantly designed around generality:

- Multiple model architectures.
- Arbitrary computation graphs.
- Multiple hardware accelerators.
- Configurable execution environments.
- Dynamic tensor shapes.
- Large batches and heterogeneous workloads.
- Broad operator and numerical format compatibility.

This generality introduces costs that are unnecessary for a known model executing a well-defined workload.

Chronos-2 presents a particularly compelling opportunity to explore the opposite approach.

We know the model. We know the weights. We know the application domain. We can constrain input shapes and prediction lengths. We know the execution environment and its resource limits.

We should treat these constraints as opportunities rather than limitations.

**The fundamental research question is: How efficient can foundation-model inference become when we eliminate almost every requirement for generality?**

Recent advances in autonomous software engineering make this question worth revisiting. Optimizations that previously required extensive human experimentation can increasingly be explored through continuous, automated empirical research.

The objective is not merely to port Chronos-2 to WebAssembly. It is to discover an implementation that would be unlikely to emerge from conventional inference-runtime engineering.

## 3. Motivation

Time-series forecasting is broadly useful across software products, infrastructure, operational systems, and analytical applications.

Potential applications include:

- Infrastructure capacity forecasting.
- Usage and consumption projections.
- Billing and expenditure forecasting.
- Queue depth and workload prediction.
- Business metric forecasting.
- Demand forecasting.
- Operational anomaly detection.
- Inventory planning.
- Resource allocation.
- Interactive analytical applications.

Many of these applications require forecasting relatively short individual time series, rather than processing large analytical datasets.

The conventional deployment model introduces disproportionate complexity: Python services, dedicated inference endpoints, containers, GPU infrastructure, external model APIs, and operational dependencies.

We envision forecasting becoming comparable to hashing, compression, or other computational primitives: a capability that applications can invoke directly, cheaply, and without managing dedicated infrastructure.

Cloudflare Workers provides an attractive environment for realizing this vision.

## 4. Target model

The project exclusively targets Amazon Chronos-2.

Chronos-2 is an Apache 2.0-licensed, approximately 120-million-parameter foundation model for zero-shot probabilistic time-series forecasting.

Its native capabilities include:

- Univariate forecasting.
- Multivariate forecasting.
- Cross-series learning.
- Historical and future covariates.
- Quantile forecasts.
- Context lengths up to 8,192 observations.
- Prediction lengths up to 1,024 observations.

Not all native model capabilities are required in the initial implementation.

The project deliberately selects Chronos-2 rather than a smaller predecessor because the research objective is to make a genuinely capable modern foundation model viable within a highly constrained environment.

Running a smaller model is not considered an equivalent solution.

Chronos-2 is the fixed research subject, not the first entry in a future model zoo.

## 5. Project goals

### 5.1 Primary goals

1. Execute Chronos-2 entirely within a single ordinary Cloudflare Worker.
2. Preserve the useful forecasting quality of the original model.
3. Minimize CPU consumption per forecast.
4. Minimize peak and steady-state memory consumption.
5. Minimize cold-start and initialization overhead.
6. Provide predictable performance across realistic forecasting workloads.
7. Eliminate dependence on external inference infrastructure.
8. Establish a sustainable autonomous research process capable of discovering continued improvements.
9. Produce reproducible evidence for all performance and quality claims.

### 5.2 Secondary goals

After the primary target reaches a demonstrated optimization plateau:

- Enable equivalent inference within modern web browsers.
- Reuse the primary inference implementation and model artifacts.
- Enable entirely client-side forecasting.
- Preserve the same numerical quality guarantees.
- Investigate browser-specific performance only after primary-target optimization has matured.

### 5.3 Non-goals

The project will not attempt to build:

- A general-purpose machine learning framework.
- An ONNX execution engine.
- A general transformer inference runtime.
- A portable CPU inference abstraction.
- A model-serving platform.
- A model registry.
- A training framework.
- A GPU inference backend.
- A compatibility layer for legacy browsers.
- A general-purpose hardware detection or tuning system.

Supporting TimesFM, Chronos-Bolt, or other forecasting models is outside the scope of this RFC.

Generality must be earned by demonstrated value, not introduced speculatively.

## 6. Target environments

### 6.1 P0: Cloudflare Workers

Cloudflare Workers is the authoritative execution environment.

The implementation must execute on the ordinary Workers runtime without special infrastructure arrangements, increased account-specific resource limits, or privileged execution capabilities.

The supported environment consists of:

- CPU execution.
- WebAssembly.
- Standard WebAssembly SIMD.
- Single-threaded computation.
- JavaScript integration where beneficial.
- Standard publicly available Workers capabilities.

The relevant published platform constraints as of December 2, 2026 are:

| Constraint | Platform limit |
|---|---:|
| Isolate memory | 128 MB |
| Worker deployment size | 64 MiB |
| Worker startup CPU time | 1 second |
| Paid invocation CPU time | Up to 300 seconds |
| WebAssembly SIMD | Supported |
| WebAssembly multithreading | Unsupported |

The platform limits must be revalidated before release.

The 128 MB memory constraint applies to the isolate, not simply to model weights or WebAssembly linear memory.

The implementation must accommodate all relevant memory overhead, including initialization, JavaScript integration, request processing, and temporary allocations.

The system must not rely on:

- Cloudflare Containers.
- Workers AI.
- External model inference APIs.
- Native operating system extensions.
- GPU acceleration.
- WASM threading.
- Multiple Workers cooperating to execute one forecast.
- Custom Cloudflare infrastructure agreements.

Model artifact storage and distribution through standard Cloudflare services are permitted, but all inference computation must occur inside the dedicated Worker.

### 6.2 P1: Modern browsers

Modern web browsers are a secondary deployment target.

Browser support should exploit the shared WebAssembly execution capabilities of Workers and modern browsers.

The project will require standard WebAssembly SIMD support. Browsers without the required capabilities are unsupported.

There will be:

- No scalar compatibility backend.
- No legacy JavaScript inference fallback.
- No WebGL fallback.
- No requirement for WebGPU.
- No separate browser-specific model.
- No browser-driven architectural compromises during P0 research.

Browser-specific threading and acceleration are outside the initial browser support contract.

Browser validation begins only after the primary Workers implementation reaches a documented optimization plateau.

Until that point, browser compatibility is an architectural consideration, not an active optimization objective.

## 7. Initial forecasting contract

The initial research workload should reflect practical embedded forecasting applications.

The proposed P0 contract is:

| Capability | Initial requirement |
|---|---|
| Model | Amazon Chronos-2 |
| Forecasting mode | Univariate |
| Batch size | One time series |
| Historical context | 16–512 observations |
| Prediction horizon | 1–64 observations |
| Observation spacing | Regular intervals |
| Output | Probabilistic quantile forecasts |
| Execution | Synchronous inference within one invocation |
| Model training | None at request time |
| External inference dependencies | None |

The implementation should support at least the 10th, 50th, and 90th percentile forecasts.

Additional quantiles, longer historical contexts, missing observations, covariates, and multivariate forecasts may be introduced when their incremental cost is understood.

The contract should remain deliberately narrow during the initial research process.

It is better to produce exceptional inference performance for a clearly defined workload than mediocre performance across every feature supported by the upstream model.

However, the implementation must not silently truncate valid inputs, substitute simpler forecasting algorithms, or otherwise weaken the declared contract to improve benchmarks.

Changes to the forecasting contract require explicit review.

## 8. Research philosophy

### 8.1 Specialization over abstraction

Every known property of Chronos-2 is available for exploitation.

The implementation may be specialized to:

- The exact model architecture.
- A pinned checkpoint.
- Known weight distributions.
- Known computation patterns.
- Supported input lengths.
- Supported prediction horizons.
- The semantics of forecasting.
- The constraints of WebAssembly.
- The execution behavior of V8 and workerd.

The project should not assume that the original model implementation, existing tensor abstractions, or conventional transformer execution techniques represent the optimal decomposition of the problem.

The implementation may reorganize the problem entirely, provided that the forecasting contract and quality requirements remain satisfied.

### 8.2 Evidence over convention

No technique should be selected solely because it is established practice in machine learning inference.

A theoretically faster operation may perform worse under WebAssembly. A smaller numerical representation may require expensive decoding. A conventional optimization may be counterproductive under the target engine's compilation behavior.

The project should prefer measured outcomes over architectural fashion.

### 8.3 Optimization freedom

The research agent should have broad freedom to modify:

- Numerical representations.
- Model artifact formats.
- Kernel implementations.
- Computation organization.
- Memory organization.
- Operator boundaries.
- Code generation.
- Compilation strategies.
- Initialization behavior.
- Execution scheduling.

Rust, generated Rust, generated WebAssembly, C, generated JavaScript, and combinations of these techniques are legitimate research candidates.

No particular language, compiler, quantization format, or kernel strategy is mandated by this RFC.

The winning implementation is the one that produces the best validated results within the fixed deployment contract.

### 8.4 Research code and production code have different requirements

The offline research environment may employ arbitrary tools and dependencies where useful.

Python, PyTorch, ONNX, native numerical libraries, GPUs, specialized compilers, and experimental frameworks are acceptable within the research environment.

These dependencies need not exist in the production inference implementation.

The production artifact should contain only what is necessary to execute the selected model efficiently.

## 9. Research opportunity space

The following areas represent promising research directions. They are intentionally framed as questions and hypotheses, not implementation instructions.

### 9.1 Model-specific numerical representations

Is conventional INT8 or INT4 quantization actually optimal for Chronos-2?

At approximately 120 million parameters, theoretical weight storage is:

| Precision | Raw weight storage |
|---|---:|
| FP32 | 480 MB |
| FP16 | 240 MB |
| INT8 | 120 MB |
| INT6 | 90 MB |
| INT5 | 75 MB |
| INT4 | 60 MB |
| INT3 | 45 MB |
| INT2 | 30 MB |

These values exclude scale factors, metadata, padding, runtime memory, and temporary buffers.

The Worker memory budget strongly motivates research into representations below eight bits per parameter.

However, there is no requirement to use uniform precision.

Potential questions include:

- Which parts of the model are most sensitive to numerical approximation?
- Which parts tolerate substantially lower precision?
- Can precision differ across layers, channels, or groups of parameters?
- Are conventional LLM quantization strategies appropriate for numerical regression?
- Can weight representations be optimized jointly for storage and SIMD execution?
- Can forecasting accuracy be preserved with unconventional numerical formats?
- Can quantization calibration exploit properties unique to time-series inputs?

The desired outcome is not the lowest possible bit count. It is the most efficient representation that preserves useful forecasting quality.

### 9.2 Domain-specific simplification

Chronos-2 supports a broader range of tasks than the initial forecasting contract requires.

Research should determine which computations are necessary for short, independent, univariate forecasts and which exist primarily to support more complex tasks.

Questions include:

- Can specialized execution eliminate computations that have no effect under the P0 contract?
- Can group-based operations become simpler for independent series?
- Can known input or output shapes remove otherwise dynamic processing?
- Can properties of normalized time-series data reduce computational requirements?
- Are there model operations whose mathematical complexity exceeds their practical contribution to short-context forecasting?

Exact, semantics-preserving simplifications should be distinguished from approximations.

Both are valuable, but approximations must pass the relevant quality gates.

### 9.3 WebAssembly-native computation

Most published inference kernels target native CPUs or GPU execution environments.

WebAssembly SIMD represents a different optimization surface.

Research should investigate:

- Numerical formats that align naturally with WASM vector operations.
- Kernel shapes appropriate for short patched time-series contexts.
- The behavior of V8's WebAssembly compiler.
- The cost of different instruction sequences.
- The balance between arithmetic, memory access, and representation decoding.
- The relative performance of generated JavaScript and WebAssembly.
- The cost of boundaries between JavaScript and WASM.
- The relationship between code size and execution performance.

The project must optimize for actual execution behavior, not theoretical instruction throughput alone.

### 9.4 Whole-model specialization

Conventional inference runtimes generally optimize individual operators and their composition.

A fixed model creates opportunities to consider the complete inference computation as a single optimization problem.

Research questions include:

- Can the model be compiled into a highly specialized executable rather than interpreted?
- Can entire groups of computations be reorganized together?
- Can intermediate representations be eliminated?
- Can computation be scheduled around the known lifetime of every value?
- Can expensive abstractions disappear entirely from the runtime artifact?
- Can offline computation replace work otherwise repeated during inference?

The project should be willing to explore whole-model transformations that would be impractical within a general-purpose runtime.

### 9.5 Memory as a first-class optimization objective

The Worker memory limit is fundamental to the research problem.

Memory consumption must be considered alongside CPU performance and numerical quality.

Research should explore:

- Compact model representations.
- Temporary memory reduction.
- Reuse of intermediate storage.
- Avoidance of duplicate model representations.
- Initialization peak memory.
- Relationships between code size and memory consumption.
- The trade-off between resident model data and streamed model data.
- The possibility of trading additional computation for reduced memory.
- The behavior of the complete isolate rather than just the numerical kernel.

A solution that fits only under idealized memory accounting is not considered viable.

### 9.6 Forecasting-specific approximation

Time-series forecasting is not language generation.

The appropriate approximation error model may be fundamentally different.

Research should investigate whether approximation techniques can exploit:

- Normalized numerical inputs.
- Correlations between neighboring forecast steps.
- Correlations between quantile outputs.
- The difference between predictive accuracy and numerical equivalence.
- Sensitivity to trends, seasonality, outliers, and structural changes.
- The uncertainty already present in probabilistic forecasts.

An approximation that appears numerically substantial may have negligible impact on forecasting quality. Conversely, a small numerical error may distort forecast calibration.

The evaluation methodology must distinguish these outcomes.

### 9.7 Conditional computation

Not every forecasting request necessarily requires identical computational effort.

Potential research questions include:

- Can the required work depend on context length or prediction horizon?
- Can model computation be specialized for different input shapes?
- Can portions of the computation be safely omitted for particular input characteristics?
- Can the numerical effort adapt to the observed stability of a forecast?
- Are there meaningful fast paths that retain Chronos-2 semantics?

Conditional execution must remain predictable, measurable, and correct.

The project must not introduce silent substitution of unrelated statistical forecasting algorithms.

### 9.8 Initialization and distribution

Cold execution is an important property of serverless environments.

The project should investigate the entire lifecycle of model availability:

- Artifact size.
- Artifact transfer.
- Initialization cost.
- Memory residency.
- Repeated initialization.
- Isolate reuse.
- Independent isolate creation.
- Model version distribution.

A fast warm kernel does not necessarily produce a good serverless inference system.

Initialization and distribution should be treated as independent research objectives rather than hidden outside performance measurements.

## 10. Autonomous research methodology

The project adopts the central principles demonstrated by `tobi/dgx-station-autoresearch`.

That project achieves specialization by restricting its hardware scope, defining real workloads, running bounded experiments, protecting correctness, and retaining measurable improvements.

The relevant transferable principle is:

**Give autonomous researchers a narrow target, a reliable measurement environment, and freedom to discover unconventional solutions.**

The project should develop an experimental system that can operate for hundreds or thousands of iterations without requiring continual human architectural decisions.

### 10.1 Research loop

Every experiment follows the same conceptual process:

1. Inspect the current implementation and accumulated research knowledge.
2. Identify a measurable bottleneck or opportunity.
3. State a falsifiable hypothesis.
4. Select an appropriate baseline.
5. Produce an experimental candidate.
6. Compile and execute the candidate locally.
7. Validate correctness and forecasting quality.
8. Measure performance and resource consumption.
9. Compare results against the incumbent.
10. Retain the improvement or reject the candidate.
11. Record the evidence and lessons learned.
12. Continue to the next hypothesis.

The process should favor small, attributable experiments, while still allowing occasional larger architectural explorations.

### 10.2 Bounded experiments

Routine research cycles should have a maximum wall-clock duration of approximately five minutes.

Faster experiments are preferable where measurement reliability permits.

Longer calibration, comprehensive accuracy evaluations, and architectural investigations may be conducted as explicitly identified research campaigns.

A routine experiment must not unexpectedly consume hours of computation.

The research environment should optimize for learning velocity: the amount of reliable knowledge acquired per unit of research time.

### 10.3 Freedom to explore

The research agent should not be constrained to modifying a single kernel file or tuning a predefined set of parameters.

It may discover that:

- An existing abstraction should be removed.
- A numerical representation should be replaced.
- An entire implementation strategy is counterproductive.
- An earlier rejected idea becomes valuable after another optimization.
- Several interacting optimizations produce benefits that isolated experiments miss.

The project should support both incremental optimization and fundamentally different experimental implementations.

Large architectural alternatives should remain isolated from the validated incumbent until their benefits are demonstrated.

### 10.4 Research integrity

The research agent must not improve results by modifying the definition of success.

Protected evaluation assets include:

- Reference model outputs.
- Benchmark workloads.
- Dataset splits.
- Accuracy thresholds.
- Resource limits.
- Performance measurement methodology.
- Required output semantics.
- Deployment compatibility requirements.

Changes to these assets require explicit approval and must invalidate or appropriately version previous comparisons.

The research agent may propose changes to the evaluation methodology, but must not unilaterally adopt changes that make its own candidate appear better.

### 10.5 Structured experiment receipts

Every experiment must produce a durable record containing:

- Experiment identifier.
- Parent implementation revision.
- Hypothesis.
- Description of the modification.
- Model checkpoint and artifact identity.
- Build environment.
- Runtime version.
- Benchmark environment.
- Correctness results.
- Forecast accuracy results.
- Performance results.
- Memory results.
- Artifact size.
- Acceptance or rejection decision.
- Lessons learned.

Missing measurements must remain explicitly missing.

A failed test is not a zero-valued performance measurement.

Results from microbenchmarks must not be presented as full-model inference performance.

### 10.6 Negative results

Rejected experiments are valuable research outputs.

The project should maintain a searchable record of:

- Techniques that were slower than expected.
- Numerical representations that degraded forecast quality.
- Optimization interactions that produced regressions.
- Runtime behaviors that invalidated assumptions.
- Memory-accounting errors.
- Compiler-specific surprises.
- Benchmarking artifacts.
- Promising ideas that require different preconditions.

Autonomous researchers should consult this knowledge before repeating previous work.

The accumulated knowledge base should become increasingly valuable as the project progresses.

### 10.7 Multiple research frontiers

A single greedy optimization sequence risks converging prematurely.

The research process should retain multiple viable implementations or configurations when they offer different advantages.

Examples include:

- Lowest CPU consumption.
- Lowest memory footprint.
- Highest forecasting fidelity.
- Smallest distribution artifact.
- Fastest cold initialization.

These alternatives form a Pareto frontier.

Research may periodically branch from an earlier candidate when it provides a better foundation for a different optimization direction.

The production configuration is selected from this frontier; it is not necessarily the most recently modified implementation.

## 11. Local-first research environment

### 11.1 Principle

The autonomous research loop must execute locally.

Cloudflare's production network must not be used as an inner-loop benchmarking service.

The project should be capable of conducting extensive autonomous optimization without:

- Cloudflare credentials.
- Remote deployments.
- Paid inference requests.
- Network variability.
- Production infrastructure access.
- Cloudflare deployment latency.

All routine compilation, correctness validation, performance benchmarking, and candidate selection occur locally.

### 11.2 Authoritative local runtime

The primary local execution environment is Cloudflare's open-source `workerd` runtime.

The local environment should approximate production Workers behavior as closely as practical.

Runtime versions, compatibility dates, WebAssembly features, and build configuration must be pinned and recorded.

The project may use faster supplementary environments for individual experiments, but improvements must ultimately be validated against the actual local Workers execution environment.

Native Rust performance is not a substitute for WASM performance.

Standalone JavaScript-engine performance is not a substitute for complete Worker performance.

### 11.3 Benchmarking environment

The project should establish one canonical local benchmark machine.

This is necessary to make comparisons between research iterations meaningful.

The environment should account for:

- CPU architecture.
- CPU frequency variability.
- Available memory.
- Host contention.
- Thermal conditions.
- Runtime version.
- Compilation behavior.
- Warmup effects.
- Measurement repeatability.

Research agents may execute experiments on additional machines, but measurements from different environments must not be combined into an undifferentiated leaderboard.

Performance comparisons must be attributable to implementation changes rather than differences in hardware or system state.

### 11.4 Limits of local simulation

Local `workerd` provides the correct execution model, but does not guarantee identical production behavior.

Potential differences include:

- Underlying CPU microarchitecture.
- V8 builds and optimization settings.
- CPU accounting.
- Memory accounting.
- Isolate lifecycle.
- Runtime contention.
- Artifact loading.
- Cold-start behavior.

The local benchmark environment is a research proxy, not proof of deployment viability.

Final Cloudflare validation remains mandatory.

### 11.5 Research environment security

Autonomous coding agents may generate and execute arbitrary experimental code.

The research environment should therefore be isolated from unrelated systems, production credentials, and sensitive data.

Local `workerd` execution alone is not considered a sufficient security boundary for untrusted experimental code.

The research process should have access to the resources necessary for its experiments, but not unrelated operational infrastructure.

## 12. Evaluation framework

The evaluation framework is the most important permanent component of the project.

Implementations are expected to change substantially. The evaluation contract must remain trustworthy throughout those changes.

### 12.1 Reference model

The canonical reference is the official Amazon Chronos-2 implementation using a pinned upstream checkpoint and a documented full-precision numerical configuration.

Reference forecasts must be generated reproducibly.

The reference environment must record:

- Model revision.
- Model weight hashes.
- Upstream implementation revision.
- Numerical precision.
- Forecast settings.
- Input normalization semantics.
- Quantile definitions.
- Missing-data semantics where applicable.

The reference model defines what the implementation is attempting to preserve.

### 12.2 Two independent quality objectives

The project must measure both numerical fidelity and forecasting effectiveness.

**Numerical fidelity** measures agreement with the original Chronos-2 model on identical inputs.

**Forecasting effectiveness** measures the quality of predictions against real future observations.

Neither metric alone is sufficient.

An approximation may produce forecasts slightly different from the reference while preserving predictive effectiveness.

Conversely, an implementation may achieve acceptable aggregate forecast accuracy while containing significant numerical errors on individual inputs.

Both must be evaluated.

### 12.3 Benchmark corpus

The evaluation corpus should incorporate established public forecasting benchmarks, including:

- GIFT-Eval.
- fev-bench.
- Chronos Benchmark II.

Only tasks compatible with the declared P0 forecasting contract should participate in P0 comparisons.

Results on a restricted subset must not be described as results on the complete upstream benchmark.

The corpus should also include representative application workloads:

- Infrastructure consumption.
- SaaS usage metrics.
- Request rates.
- Operational counters.
- Revenue and billing series.
- Storage growth.
- Queue depths.
- Intermittent demand.
- Resource utilization.

A separate synthetic corpus should stress numerical and statistical behavior.

### 12.4 Pathological inputs

The implementation must be evaluated against difficult but valid time-series inputs, including:

- Constant values.
- All-zero series.
- Very small magnitudes.
- Very large magnitudes.
- Negative observations.
- Sudden structural changes.
- Strong trends.
- Multiple seasonal patterns.
- Isolated extreme outliers.
- Highly intermittent activity.
- Short histories.
- Noisy observations.
- Near-zero variance.
- Rapid changes in scale.

These cases are important because a compact approximation may behave acceptably on average while failing severely on particular input distributions.

### 12.5 Forecast quality metrics

Quality evaluation should include:

- Weighted quantile loss.
- Mean absolute scaled error.
- Scale-normalized deviation from reference predictions.
- Prediction interval coverage.
- Quantile calibration.
- Quantile crossing frequency.
- Performance across individual forecast horizons.
- Performance across different series categories.
- Worst-case and tail-case errors.
- Nonfinite output and numerical failure rates.

The project must specify how degenerate series and zero-denominator metrics are handled.

Aggregate averages must not hide severe regressions in particular workload categories.

### 12.6 Dataset separation

Research data should be divided into three categories:

| Dataset | Purpose |
|---|---|
| Development corpus | Fast routine experiments |
| Validation corpus | Candidate promotion and periodic evaluation |
| Held-out corpus | Independent final quality validation |

The held-out corpus must not be available for direct optimization by the research agent.

The project should also periodically evaluate whether repeated experimentation is overfitting the development corpus.

## 13. Performance measurement

### 13.1 Primary optimization metric

The primary performance objective is:

**Minimize CPU time required to produce a valid forecast under the P0 workload distribution.**

CPU time is particularly important because it directly affects the marginal operating cost of Cloudflare Workers.

Latency, memory consumption, and artifact size remain separate measured objectives and constraints.

### 13.2 Required measurements

The project must distinguish:

| Metric | Purpose |
|---|---|
| Kernel execution time | Diagnose numerical computation |
| Full inference CPU time | Measure production computation cost |
| End-to-end request latency | Measure application experience |
| Initialization CPU time | Measure cold computation overhead |
| Cold-request latency | Measure first-use experience |
| Peak memory | Validate deployment feasibility |
| Steady-state memory | Understand resident resource cost |
| Artifact size | Measure distribution cost |
| Repeated-request stability | Detect leaks and degradation |
| Forecast quality | Protect model usefulness |

Measurements must clearly state whether they represent local or deployed execution.

### 13.3 Canonical workload matrix

The benchmark should cover representative combinations of:

| Dimension | Values |
|---|---|
| Historical observations | 16, 32, 64, 128, 256, 512 |
| Forecast horizons | 1, 7, 14, 30, 64 |
| Lifecycle | Cold, initialized, repeated requests |
| Input distributions | Normal, pathological, realistic |
| Request pattern | Isolated, sequential, concurrent arrivals |

All valid combinations must remain supported regardless of their weight in the canonical performance score.

The workload weighting should be determined before optimization begins.

The benchmark must not reward implementations for optimizing only a single convenient input shape.

### 13.4 Measurement reliability

Small apparent improvements must be treated cautiously.

The evaluation framework should account for:

- Warmup.
- Runtime compilation.
- Timing variance.
- Host scheduling.
- Cache effects.
- Thermal throttling.
- Background activity.
- Measurement overhead.

Candidate and incumbent measurements should be performed under comparable conditions.

Performance improvements smaller than the measurement noise floor should not be accepted as established improvements.

### 13.5 Lower-bound analysis

The research process should develop an understanding of the theoretical and empirical limits of the target environment.

Relevant questions include:

- What is the minimum memory traffic required?
- What is achievable SIMD arithmetic throughput?
- Which computations dominate total execution cost?
- How close is the current implementation to relevant resource ceilings?
- Is the remaining bottleneck arithmetic, memory, initialization, or runtime overhead?

The objective is to understand why optimization progress slows, rather than merely observing that it slows.

## 14. Proposed success criteria

The following are research targets, not claims of achievable or demonstrated performance.

### 14.1 Deployment viability

| Metric | Required | Aspirational |
|---|---:|---:|
| Total isolate memory | Within 128 MB | Below 80 MiB |
| Local engineered memory budget | Below 110 MiB | Below 80 MiB |
| Worker executable deployment size | Within 64 MiB | Below 5 MiB, excluding separately distributed weights |
| Worker startup CPU time | Within 1 second | Below 100 ms |
| External inference calls | Zero | Zero |
| Workers per forecast | One | One |
| Out-of-memory failures on valid requests | Zero observed | Zero observed |

The final memory limit must be validated using real Cloudflare execution.

### 14.2 Warm inference performance

| Historical context | Initial target | Stretch target |
|---|---:|---:|
| 32 observations | 250 ms | 25 ms |
| 128 observations | 500 ms | 50 ms |
| 256 observations | 1,000 ms | 100 ms |
| 512 observations | 2,000 ms | 200 ms |

These targets represent CPU time for a complete forecast with a 64-step horizon.

They are deliberately ambitious and should guide exploration without encouraging invalid benchmarking practices.

The initial baseline may be substantially slower.

### 14.3 Forecast quality

The proposed initial quality gates are:

- No more than 2% relative aggregate degradation in weighted quantile loss against the reference model.
- No more than 2% relative aggregate degradation in MASE against the reference model.
- No more than 5% relative degradation within any sufficiently represented workload category.
- No more than two percentage points of additional prediction interval coverage error.
- No nonfinite predictions for valid benchmark inputs.
- No unapproved changes to quantile semantics.
- No silent unsupported-input handling.

The aspirational objective is less than 0.5% aggregate degradation relative to the original model.

These thresholds must be calibrated against the reference corpus before optimization begins. Changes require review.

### 14.4 Operating economics

Under the published Workers Standard marginal CPU and request pricing, forecast costs are approximately:

| CPU time | Cost per million forecasts |
|---|---:|
| 25 ms | $0.80 |
| 50 ms | $1.30 |
| 100 ms | $2.30 |
| 200 ms | $4.30 |
| 500 ms | $10.30 |
| 1 second | $20.30 |
| 2 seconds | $40.30 |

These figures exclude the base subscription, included usage allowances, model distribution, storage, logging, and ancillary services.

The research should target a world in which foundation-model forecasting is inexpensive enough to become a default application capability.

## 15. Candidate selection

The project should use constrained optimization rather than an unrestricted composite score.

A candidate is eligible for promotion only if it satisfies all applicable hard constraints:

1. Forecasting contract.
2. Correctness requirements.
3. Forecast quality requirements.
4. Required runtime compatibility.
5. Memory budget.
6. Deployment constraints.

Among eligible candidates, the primary production objective is minimizing weighted full-inference CPU time across the canonical workload.

Secondary considerations include:

- Tail latency.
- Cold initialization.
- Steady-state memory.
- Artifact distribution cost.
- Implementation complexity.
- Reproducibility.
- Operational predictability.

A candidate with lower CPU consumption but materially worse cold behavior or memory consumption may remain on the research frontier without replacing the production incumbent.

The research process should preserve alternatives until their trade-offs are understood.

## 16. Research phases

### Phase A: Establish truth

Develop the reference forecasting corpus, protected evaluation framework, local execution environment, and reproducible baseline.

The primary deliverable is a trustworthy measurement system.

No optimization claim is meaningful before this phase is complete.

### Phase B: Establish feasibility

Produce a specialized Chronos-2 implementation capable of executing the declared workload within the locally modeled Workers constraints.

The initial implementation need not be fast.

The primary deliverable is an end-to-end demonstration that the research problem is viable.

### Phase C: Establish autonomous optimization

Enable continuous bounded experimentation against the validated baseline.

Explore numerical representation, computation organization, memory consumption, code generation, and execution strategies.

Develop the experiment history and knowledge base.

### Phase D: Pursue extreme optimization

Continue autonomous research across multiple candidate frontiers.

Investigate the most significant remaining bottlenecks.

Permit larger architectural alternatives when incremental optimization begins to saturate.

Periodically perform comprehensive validation of leading candidates.

### Phase E: Establish the local optimization plateau

A plateau is reached when meaningful progress has slowed across multiple research directions, rather than merely within one implementation strategy.

A proposed plateau criterion is:

- At least 100 valid experiments since the last major architectural change.
- Less than 2% improvement in the primary performance metric over those experiments.
- Exploration of at least three independent remaining bottleneck hypotheses.
- No unresolved major correctness or memory issues.
- Comprehensive validation of the leading candidates.
- A documented explanation of the dominant remaining costs.

The plateau criteria may be refined before the optimization campaign begins.

### Phase F: Final Cloudflare validation

Deploy the strongest locally validated candidates to ordinary Cloudflare Workers.

Measure:

- Actual billed CPU time.
- Warm request latency.
- Cold request latency.
- Startup behavior.
- Memory-related failures.
- Repeated-request behavior.
- Concurrent request behavior.
- Model initialization.
- Model distribution overhead.
- Geographic and infrastructure variability.
- Agreement with local reference results.

Remote testing is a final validation process, not an experimental optimization loop.

If production behavior contradicts local findings, update the understanding of the local research environment and return to local experimentation.

### Phase G: Browser validation

After Workers optimization has plateaued and the production deployment has been validated, evaluate modern browser execution.

Test representative current Chromium, Firefox, and Safari environments with the required SIMD capabilities.

The browser effort should initially focus on:

- Compatibility.
- Numerical agreement.
- Initialization.
- Memory consumption.
- Model artifact loading.
- Desktop and mobile responsiveness.

The primary inference implementation should be reused.

Browser-specific optimization must not regress the validated Workers target.

## 17. Research deliverables

The project should produce more than a fast inference implementation.

Its permanent deliverables are:

### 17.1 Specialized inference artifact

A compact Chronos-2 inference implementation targeting the Workers WebAssembly environment.

### 17.2 Reproducible model artifacts

Versioned model representations derived from a pinned upstream checkpoint, with documented provenance, license attribution, and reproducible generation.

### 17.3 Dedicated Worker

A minimal serverless forecasting service accepting a bounded numerical time series and returning probabilistic predictions.

### 17.4 Reference evaluation environment

A reproducible system for comparing candidate implementations against upstream Chronos-2 and independent forecasting outcomes.

### 17.5 Autonomous research harness

A local-first environment supporting bounded experimental cycles, correctness checks, candidate comparisons, and durable experiment receipts.

### 17.6 Research knowledge base

A continuously maintained collection of validated findings, rejected hypotheses, runtime observations, numerical insights, and optimization trade-offs.

### 17.7 Public benchmark report

A reproducible report documenting:

- Reference implementation.
- Final model representation.
- Supported forecasting contract.
- Forecast accuracy.
- Local performance.
- Actual deployed performance.
- Peak memory observations.
- Cold-start behavior.
- Operating economics.
- Known limitations.
- Remaining research opportunities.

### 17.8 Browser distribution

A subsequent distribution of the validated inference implementation for modern browser environments.

## 18. Research repository principles

The repository should remain understandable to both humans and autonomous coding agents.

It should clearly separate:

- Research charter.
- Immutable evaluation contracts.
- Reference implementation.
- Production inference implementation.
- Experimental implementations.
- Model artifact generation.
- Local runtime integration.
- Benchmark workloads.
- Experiment receipts.
- Accumulated research knowledge.
- Final deployment validation.

These are conceptual boundaries, not a prescribed directory structure or software architecture.

The project should avoid introducing infrastructure that does not directly support its research objectives.

A small, understandable experimental system with trustworthy measurements is preferable to a sophisticated research platform whose own complexity becomes a distraction.

## 19. Risks and open questions

| Risk | Research response |
|---|---|
| Aggressive quantization damages forecasting quality | Explore model-specific numerical representations and enforce independent quality gates. |
| The model cannot fit within isolate memory | Investigate alternative representations, computation organization, and artifact residency strategies. |
| Local performance does not predict Cloudflare performance | Pin the local environment, document proxy limitations, and perform mandatory final deployment validation. |
| WASM SIMD lacks efficient instructions for certain numerical formats | Explore competing numerical formats and execution strategies. |
| Cold initialization dominates inference latency | Treat initialization as an independent optimization objective. |
| Weight distribution undermines operating economics | Include artifact transfer and initialization behavior in lifecycle measurements. |
| Research converges on an inferior local optimum | Maintain multiple candidate frontiers and periodically explore architectural alternatives. |
| Research agents overfit benchmarks | Protect evaluation contracts and maintain independent held-out datasets. |
| Small average errors hide severe tail regressions | Enforce category-specific and pathological-input evaluations. |
| Browser compatibility creates premature generalization | Defer browser validation until the Workers optimization plateau. |
| Implementation becomes difficult to maintain | Retain research provenance, reproducible artifact generation, and protected correctness tests. |

The fundamental unresolved question is whether sufficient forecasting fidelity can be maintained while reducing model storage and execution overhead enough to produce an economically useful Worker.

The project exists to answer this question empirically.

## 20. Guiding principles for autonomous researchers

1. There is exactly one model.
2. There is exactly one primary deployment environment.
3. The forecasting contract is fixed unless explicitly revised.
4. Optimize the actual deployment workload, not a convenient proxy.
5. Generality is not inherently valuable.
6. Numerical precision is a research variable, not a predetermined solution.
7. Model quality is a protected requirement.
8. Memory is a fundamental constraint.
9. Every optimization claim requires evidence.
10. Every experiment must produce knowledge.
11. Negative results must be retained.
12. Local experimentation is the default.
13. Real Cloudflare execution is reserved for final validation.
14. Browser compatibility is secondary and must not dilute the primary research objective.
15. The best implementation is discovered through research, not prescribed by this document.

## 21. References

### Model and forecasting

- [Amazon Chronos-2 model card](https://huggingface.co/amazon/chronos-2)
- [Chronos-2 technical report](https://arxiv.org/abs/2510.15821)
- [Amazon Science: Introducing Chronos-2](https://www.amazon.science/blog/introducing-chronos-2-from-univariate-to-universal-forecasting)
- [Chronos forecasting repository](https://github.com/amazon-science/chronos-forecasting)
- [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval)
- [FEV forecasting evaluation](https://github.com/autogluon/fev)

### Target environment

- [Cloudflare Workers platform limits](https://developers.cloudflare.com/workers/platform/limits/)
- [Cloudflare Workers WebAssembly support](https://developers.cloudflare.com/workers/runtime-apis/webassembly/)
- [Cloudflare Workers pricing](https://developers.cloudflare.com/workers/platform/pricing/)
- [Cloudflare local development](https://developers.cloudflare.com/workers/local-development/)
- [workerd runtime](https://github.com/cloudflare/workerd)

### Autonomous research

- [Tobi Lütke — DGX Station Autoresearch](https://github.com/tobi/dgx-station-autoresearch)
- [DGX Station Autoresearch agent instructions](https://github.com/tobi/dgx-station-autoresearch/blob/main/AGENTS.md)
- [Andrej Karpathy — Autoresearch](https://github.com/karpathy/autoresearch)

## 22. Conclusion

This project is an experiment in deliberately constrained software engineering.

By fixing the model, the application domain, and the execution environment, we create an optimization problem that is unusually amenable to autonomous research.

The desired result is not a smaller general-purpose inference framework. It is a new category of specialized inference artifact: a foundation model transformed into an efficient, inexpensive computational primitive.

Chronos-2 on Cloudflare Workers is the immediate objective.

The broader significance is demonstrating how far autonomous engineering can push model-specific computation when freed from conventional requirements for portability, generality, and predefined implementation techniques.

**We define what success means. The research process discovers how to achieve it.**