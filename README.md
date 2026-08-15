# Multi-LoRA serving: a measured comparison

Serving many LoRA adapters against one base model is a checkbox feature in
every major inference engine and an optimisation target in almost none of
them. This is what happens when you measure it carefully.

Every number here comes from paired runs inside a single container on one
H100, with controls, and every claim that failed a control was thrown out.
Raw output is in [`results/`](results/).

## What the engines actually do

Llama-3.2-3B, rank-16 adapters, identical fixed workload (240 requests, 32
concurrent, 64 output tokens), round-robin across adapters so every
configuration sees the same request-to-adapter mapping.

| stack | base | 8 adapters | 32 adapters | base → 32 |
|---|---|---|---|---|
| SGLang (`triton` backend) | 99.47 | 84.18 | 76.18 | −23.4% |
| SGLang (`csgmv`, their default) | 99.47 | 73.94 | 70.23 | −29.4% |
| vLLM (best configuration) | 98.61 | 61.29 | 37.30 | −62.2% |
| LoRAX | 44.80 | 34.66 | 30.41 | −32.1% |

The vLLM row uses its best configuration, including `specialize_active_lora`,
its own mitigation for this problem — which is worth 0.3% (37.18 → 37.30).

Three things worth noticing:

**vLLM loses 62% of its throughput at 32 adapters.** The arithmetic that the
adapters add is **1.30%** of the base attention projections at rank 16. Nearly
all of that 62% is implementation, not maths.

**SGLang's newer chunked-SGMV backend is slower than its own older Triton
one**, at both pool sizes. `csgmv` is the default.

**LoRAX is last.** It is the system built specifically for this problem, and
it is the slowest thing measured. Its base engine is also slower, so this is a
platform-to-platform comparison rather than a clean kernel one — but it is the
comparison a buyer actually faces.

## The cost is not arithmetic

The ceiling measurement removes the LoRA maths entirely while leaving the
engine's LoRA machinery running, so the gap between the two arms is what the
kernels cost and nothing else. At 32 adapters:

| | rank 16 | rank 64 |
|---|---|---|
| base | 94.92 | 103.69 |
| LoRA machinery live, maths removed | 92.60 | 97.14 |
| adapter arithmetic as % of base projections | 1.30% | 5.21% |
| engine-intrinsic LoRA cost | 2.4% | 6.3% |

The engine's own bookkeeping — not the maths, not the kernels — costs 2.4% at
rank 16 and 6.3% at rank 64. Everything above that in the tables further up is
recoverable in principle.

## How much of it is recoverable

Some of it, at least. The result files here also contain arms from a
replacement backend I wrote to find out — a per-token adapter gather whose
grid does not scale with the number of active adapters. Against the fastest
stock configuration, in the same containers as the tables above:

| | 8 adapters | 32 adapters |
|---|---|---|
| rank 16 | +5.0% | +10.9% |
| rank 64 | +8.5% | **+18.5%** |

**That backend is not in this repository**, so treat those two rows as
unverified by you — they are here because the raw files include them and
removing them would misrepresent the data. Everything else on this page is
reproducible from stock releases.

The reason the margin widens with rank is the same reason vLLM collapses at
32 adapters: designs whose work scales with adapter count pay more as each
adapter gets more expensive.

## Rank changes the picture

Almost every published multi-LoRA benchmark uses rank 8 or 16, where adapter
arithmetic is around 1% of the step. At rank 64 it is 5.21%, and the ranking
does not simply scale — the gaps widen, because higher rank makes each adapter
switch more expensive and punishes designs that scale with adapter count.

If you are choosing a serving stack, **benchmark it at the rank you actually
deploy**. Results at rank 16 do not transfer.

## Method, and what would invalidate it

- **Paired runs only.** Container-to-container throughput on the same GPU
  class varied 82–95 req/s across runs. Only comparisons *within* one
  container are meaningful, so every table above is one container.
- **Adapters are numerical no-ops.** LoRA B is zero-initialised, so every
  configuration computes identical output and any difference is serving
  overhead. This isolates the cost being measured; it does not test adapter
  quality.
- **Controls carried throughout.** A single-adapter arm and a base arm run in
  every screen. Where a control moved when it should not have, the run was
  discarded.
- **Kernel timing under CUDA-graph replay**, not eager — eager launch overhead
  is roughly 65 µs and swamps the kernels being compared.
- **Synthetic fixtures**: one model, one GPU, uniform ranks, no tensor
  parallelism, no adapter cold-start or eviction. Real deployments have all of
  these and they are not measured here.

## Reproducing

`results/` holds the raw JSON for every table above, including per-request
latency percentiles, error counts, and the server configuration for each arm.
The engines are stock releases (vLLM 0.27.1, SGLang 0.5.17) driven through
their OpenAI-compatible endpoints.

## What this repository is not

It contains measurements, not implementations. The kernels behind the
"recoverable" section are not published here, and the tables that depend on
them are marked as such.

---

Measured by **BAL Analytics**. If you serve fine-tuned models in production
and any of this contradicts what you see, I would genuinely like to know —
open an issue.
