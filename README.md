# appy

**Deterministic IS/NOT triality-based retrieval — a Coupling Tensor.**

Embeddings without ML. Words are phase-encoded onto the unit circle S¹,
composed into quaternions via Cayley-Dickson lift, chained through
Hamilton products (word order preserved, non-commutatively), and
projected into a 4-axis × 32-float spinor via harmonic slicing.

Two paragraphs — one "this concept **IS**" and one "this concept is
**NOT**" — are fused through a Fierz bilinear to produce a 5-vertex
simplex on S⁷. A query spinor probes each stored simplex via 80
interference events per (query, entry) across 4 axes × 4 harmonics ×
5 vertices. **The pattern is the signal** — not a scalar.

## Layout

`appy-wasm/` — Rust / WebAssembly implementation of the full stack:

| File | Role |
|---|---|
| `src/tensors/spectral_vocabulary.rs` | L0 — byte → complex phase → DFT → word |
| `src/tensors/phrase_tensor.rs`       | L1 — Cayley-Dickson → Hamilton chain → phrase |
| `src/tensors/argument_tensor.rs`     | L2 — 8-chunk paragraph → 4-axis spinor |
| `src/tensors/fierz_tensor.rs`        | L3 — Cl(4,2) gammas → Fierz simplex → `couple()` |
| `src/tensors/store.rs`               | runtime state (vocab, thread pools, Fierz library) |
| `src/tensor_bindings.rs`             | wasm-bindgen surface |
| `tensor_smoke.html`                  | browser smoke test UI |

## Quickstart

```powershell
cd appy-wasm
.\build.ps1 -Dev
python -m http.server 8080
# then open http://localhost:8080/tensor_smoke.html
```

## What is novel

- **Deterministic, reversible encoding** — no training, no weights, no corpus.
- **IS + NOT stored together** as a 5-vertex algebraic object (Fierz simplex).
- **80-event interference pattern** per probe — caller reads the pattern,
  not a scalar.
- **Zero-infrastructure retrieval** — no GPU, no API, runs in a browser tab.
