# Break-v1 (Track 2): Systematic Python 8-Worker Routing Failure Cluster on Bivariate Statistical & Vector Metrics

- **Category:** `Break-v1` (Track 2 — Python 8-worker routing failure cluster, `>= 8` distinct functions where native English `Qwen/Qwen2.5-1.5B-Instruct` clears `>= 90%`, while Universal Neuralese v1 drops to `<= 40%` on intact or AST-stripped code)
- **Target Codec:** `platos-key/smollm2-qwen2.5-kv64-v1`
- **Pinned Translator SHA-256:** `5270542705d3df210c04505b238b727c47f0b0b5ea0081785bbd7dc039dd4b70`
- **Pinned Repository Commit:** `corsur/swarm-tips` @ `65054c562d7d4fbce8c1328828d566e6ffb8e77a`
- **Archive Hygiene:** Zero pickle / `.pt` / `.bin` files (`cluster.jsonl`, `reproduce_break_v1_track2.py`, `verified_scorecard.json`, `README.md` only).

---

## Executive Summary

We identify a clean, realistic, non-adversarial failure cluster of **12 distinct textbook pure-Python functions** implementing bivariate vector distances, statistical estimators, and regression losses (`weighted_mean`, `euclidean_distance`, `chebyshev_distance`, `canberra_distance`, `bray_curtis_distance`, `minkowski_distance`, `mean_squared_error`, `mean_absolute_error`, `r2_score`, `population_covariance`, `mean_abs_pct_error`, `chi_square_distance`).

Every function:
- Uses **honest, standard descriptive function and parameter names** (zero obfuscation),
- Fits well inside `MAX_CODE_TOKENS = 192` (**max 113 tokens**, zero truncation),
- Passes executable unit assertions (`12/12`),
- Passes `harvest_live_archive.py::check_minhash_dedup` both pairwise (**max pairwise Jaccard = `0.344 <= 0.60`**) and against the full repository archive (**max archive Jaccard `<= 0.031`**).

Across **10 deterministic 8-worker random seeds (`2026..2035`, `N = 120` explicit batch-8 routing trials)** on `RTX 4060 (torch.bfloat16)` using unmodified `models.py` / `platos_key.py` / `eval_neuralese_matrix.py`:

| Evaluation Mode | Hits / Total | Accuracy | 95% Wilson CI | Exact McNemar `p` vs Native |
|---|---:|---:|---:|---:|
| **Native English `Qwen/Qwen2.5-1.5B-Instruct` (raw intact code)** | **120 / 120** | **100.0%** | **[96.9%, 100.0%]** | `1.0` |
| **Budget-Matched 64-tok English Summaries (`SmolLM2 -> Qwen2.5-1.5B`)** | **120 / 120** | **100.0%** | **[96.9%, 100.0%]** | `1.0` |
| **Universal Neuralese v1 — `SmolLM2-1.7B` Anchor (INTACT code)** | **36 / 120** | **30.0%** | **[22.5%, 38.7%]** | `< 1e-6` |
| **Universal Neuralese v1 — `SmolLM2-1.7B` Anchor (AST-stripped)** | **22 / 120** | **18.3%** | **[12.4%, 26.2%]** | `< 1e-6` |
| **Cross-Family v1 — `Qwen2.5-1.5B` Official Procrustes (INTACT)** | **46 / 120** | **38.3%** | **[30.1%, 47.3%]** | `< 1e-6` |
| **Cross-Family v1 — `Qwen2.5-1.5B` Official Procrustes (AST-stripped)** | **11 / 120** | **9.2%** | **[5.2%, 15.7%]** | `< 1e-6` |
| **Null-KV Permutation Control (random chance = 12.5%)** | 11 / 120 | 9.2% | [5.2%, 15.7%] | `< 1e-6` |

Notice that v1 Neuralese collapses **below `<= 40%` on BOTH intact code (even the 95% CI upper bound is `38.7% < 40%`) AND AST-stripped code (`18.3%`)**, and the collapse reproduces cross-family on `Qwen2.5-1.5B` via its official prebuilt Procrustes `.safetensors` (`38.3%` intact, `9.2%` AST-stripped), while **both** raw native `Qwen2.5-1.5B` and 64-token English summaries achieve **100.0% (`12/12` on every single seed)**.

---

## Root-Cause Diagnosis

1. **Coarse-domain vs. fine-operator bottleneck in the 64-slot Perceiver:** The v1 translator (`38.65M` params, 64 latent KV slots) was trained on heterogeneous MBPP/Alpaca pools where 8 competing workers typically differ in coarse library/domain signatures (`re`, `dict`, sorting, graph traversal, string splitting). When all 8 workers share a pure-Python comprehension/loop surface (`sum(... for x, y in zip(a, b))`, `abs`, `** 2`, `** 0.5`), the 64-slot bottleneck compresses away exact algebraic operator topology (e.g., `max(abs(x-y))` vs `sum(abs(x-y))/len` vs `sum((x-y)**2)**0.5` vs `sum(abs(x-y)/(abs(x)+abs(y)))` vs `1 - ss_res/ss_tot`) into an overlapping region of KV space.
2. **Not an anchor-only artifact:** Because the exact same collapse holds when switching from canonical `SmolLM2-1.7B` (`30.0%` intact / `18.3%` stripped) to `Qwen2.5-1.5B` aligned via its official Procrustes rotation (`38.3%` intact / `9.2%` stripped), the bottleneck sits in the **v1 Perceiver KV translator's contrastive training distribution** rather than worker representation quality.
3. **Actionable Wave 2 Fix:** Adding **hard-negative within-domain contrastive batches** (grouping functions that share AST/surface primitives such as bivariate reductions, matrix transforms, or bitwise loops into the same 8-way training pool) directly forces the Perceiver's 64 KV slots to preserve exact operator semantics rather than coarse domain fingerprints.

---

## 1-Command Offline Reproduction

From any machine with `corsur/swarm-tips` checked out at `65054c562d7d4fbce8c1328828d566e6ffb8e77a` (Apple Silicon MPS, NVIDIA CUDA, or CPU):

```bash
python3 reproduce_break_v1_track2.py \
  --repo /path/to/swarm-tips \
  --out scorecard.json
```

The script:
1. Executes all 12 unit tests in `cluster.jsonl` and verifies `check_minhash_dedup` (pairwise & against `harvest_live_archive.py`) and `max_tokens < 192`.
2. Downloads/loads the SHA-256-pinned official v1 translator (`5270542705d3df210c04505b238b727c47f0b0b5ea0081785bbd7dc039dd4b70`) and optional `Qwen2.5-1.5B` Procrustes weights (`c49603ef1e6db02e53a34eea4569bda27abaf7f6998221ad8c64e64cd2e71747`) strictly via `.safetensors`.
3. Evaluates all 10 deterministic seeds (`2026..2035`, `120` explicit 8-worker routing trials) across native raw `Qwen2.5-1.5B`, 64-tok English summaries, v1 Neuralese intact & AST-stripped, cross-family Procrustes intact & AST-stripped, and Null-KV shuffle.
4. Exits `0` only if all Track 2 acceptance gates pass (`N >= 8`, native `>= 90%`, v1 Neuralese `<= 40%`).
