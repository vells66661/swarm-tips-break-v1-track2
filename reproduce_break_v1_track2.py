#!/usr/bin/env python3
"""Reproducible verifier for Break-v1 (Track 2 — Python 8-Worker Routing Failure Cluster).

Target codec:
  platos-key/smollm2-qwen2.5-kv64-v1
  translator_sha256 = 5270542705d3df210c04505b238b727c47f0b0b5ea0081785bbd7dc039dd4b70

Pinned repository commit:
  corsur/swarm-tips @ 65054c562d7d4fbce8c1328828d566e6ffb8e77a

Runs on CUDA (bf16), Apple Silicon MPS (bf16), or CPU (fp32) using strictly unmodified
`models.py`, `platos_key.py`, `eval_neuralese_matrix.py`, and `harvest_live_archive.py`.

Usage:
  python3 reproduce_break_v1_track2.py --repo /path/to/swarm-tips --out scorecard.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

TRANSLATOR_URL = (
    "https://github.com/corsur/swarm-tips/releases/download/neuralese-weights-v1/"
    "translator_smollm2_qwen2.5_kv64_v1.safetensors"
)
TRANSLATOR_SHA256 = "5270542705d3df210c04505b238b727c47f0b0b5ea0081785bbd7dc039dd4b70"
QWEN_PROCRUSTES_URL = (
    "https://github.com/corsur/swarm-tips/releases/download/neuralese-weights-v1/"
    "procrustes_qwen__qwen2.5-1.5b-instruct.safetensors"
)
QWEN_PROCRUSTES_SHA256 = "c49603ef1e6db02e53a34eea4569bda27abaf7f6998221ad8c64e64cd2e71747"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Break-v1 Track 2 Python 8-worker failure cluster")
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="Path to corsur/swarm-tips repository root (or examples/neuralese-swarm)",
    )
    parser.add_argument(
        "--cluster",
        type=Path,
        default=Path(__file__).resolve().parent / "cluster.jsonl",
        help="Path to cluster.jsonl",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(2026, 2036)),
        help="Deterministic seeds for 8-worker routing pools (default: 2026..2035)",
    )
    parser.add_argument(
        "--skip-cross-family",
        action="store_true",
        help="Skip optional Qwen2.5-1.5B Procrustes cross-family verification",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write scorecard JSON")
    args = parser.parse_args()

    neuralese_dir = args.repo / "examples" / "neuralese-swarm"
    if not neuralese_dir.exists():
        neuralese_dir = args.repo
    if not (neuralese_dir / "models.py").exists():
        raise SystemExit(f"Could not find examples/neuralese-swarm/models.py under {args.repo}")
    sys.path.insert(0, str(neuralese_dir.resolve()))

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from eval_neuralese_matrix import mcnemar_exact_p, strip_python_identifiers, wilson_ci95
    from harvest_live_archive import build_live_archive_dataset, check_minhash_dedup
    from models import (
        MAX_CODE_TOKENS,
        QWEN_RECEIVER_REPO,
        SMOL_ANCHOR_LAYERS,
        SMOL_ANCHOR_REPO,
        UniversalNeuraleseTranslator,
        clear_device_cache,
        default_device,
        default_dtype,
        ensure_verified_artifact,
        extract_worker_states,
        score_kv_candidates,
    )
    from platos_key import apply_procrustes_map, load_procrustes_safetensors

    items = [
        json.loads(line)
        for line in args.cluster.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n = len(items)
    assert n >= 8, f"Cluster must contain >= 8 distinct functions, got {n}"

    # 1. Execute unit tests & verify AST stripping + zero-duplicate MinHash hygiene
    for it in items:
        ns: dict[str, Any] = {}
        exec(it["code"], ns)
        assert eval(it["test_expr"], ns), f"Unit test failed for {it['id']}"

    codes_intact = [it["code"] for it in items]
    codes_stripped = [strip_python_identifiers(c) for c in codes_intact]

    max_pairwise_j = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            ok, jac = check_minhash_dedup(codes_intact[i], [codes_intact[j]], threshold=0.60)
            assert ok, f"Pairwise MinHash collision ({jac:.3f}) between {items[i]['id']} and {items[j]['id']}"
            max_pairwise_j = max(max_pairwise_j, jac)

    splits = build_live_archive_dataset(fetch_live=False)
    archive_docs = [x.document for s in splits.values() for x in s]
    max_archive_j = 0.0
    for it in items:
        ok, jac = check_minhash_dedup(it["code"], archive_docs, threshold=0.60)
        assert ok, f"Archive MinHash collision ({jac:.3f}) for {it['id']}"
        max_archive_j = max(max_archive_j, jac)

    device = default_device()
    dtype = default_dtype(device)
    print(f"[ENV] device={device} dtype={dtype} torch={torch.__version__} n_functions={n}", flush=True)
    print(
        f"[HYGIENE] unit_tests=PASS ({n}/{n}) | max_pairwise_jaccard={max_pairwise_j:.3f} "
        f"| max_archive_jaccard={max_archive_j:.3f}",
        flush=True,
    )

    # 2. Load SHA-256-verified v1 translator
    tr_path = ensure_verified_artifact(
        url=TRANSLATOR_URL,
        expected_sha256=TRANSLATOR_SHA256,
        filename="translator_smollm2_qwen2.5_kv64_v1.safetensors",
    )
    translator, _ = UniversalNeuraleseTranslator.from_safetensors(
        tr_path, device=device, expected_sha256=TRANSLATOR_SHA256
    )

    # 3. Encode canonical SmolLM2-1.7B anchor KVs (intact + AST-stripped) & 64-tok English summaries
    smol_tok = AutoTokenizer.from_pretrained(SMOL_ANCHOR_REPO)
    if smol_tok.pad_token_id is None:
        smol_tok.pad_token = smol_tok.eos_token
    token_lengths = [
        len(smol_tok.encode("# file\n" + c, add_special_tokens=False)) for c in codes_intact
    ]
    assert max(token_lengths) < MAX_CODE_TOKENS, (
        f"Function exceeds MAX_CODE_TOKENS={MAX_CODE_TOKENS}: max={max(token_lengths)}"
    )

    smol = AutoModelForCausalLM.from_pretrained(
        SMOL_ANCHOR_REPO, dtype=dtype, low_cpu_mem_usage=True
    ).to(device).eval()

    smol_kv_intact: list[tuple[torch.Tensor, torch.Tensor]] = []
    smol_kv_strip: list[tuple[torch.Tensor, torch.Tensor]] = []
    eng64_summaries: list[str] = []
    with torch.no_grad():
        for ci, cs in zip(codes_intact, codes_stripped):
            hi, mi = extract_worker_states(smol, smol_tok, [ci], SMOL_ANCHOR_LAYERS)
            ki, vi = translator(hi, mi)
            smol_kv_intact.append((ki.to("cpu", torch.bfloat16), vi.to("cpu", torch.bfloat16)))

            hs, ms = extract_worker_states(smol, smol_tok, [cs], SMOL_ANCHOR_LAYERS)
            ks, vs = translator(hs, ms)
            smol_kv_strip.append((ks.to("cpu", torch.bfloat16), vs.to("cpu", torch.bfloat16)))

            messages = [
                {
                    "role": "user",
                    "content": (
                        "In one concise sentence, describe exactly what this Python function takes as input and computes.\n\n"
                        f"```python\n{ci}\n```"
                    ),
                }
            ]
            chat_prompt = smol_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inp = smol_tok(chat_prompt, return_tensors="pt", truncation=True, max_length=320).to(device)
            gen = smol.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=smol_tok.eos_token_id)
            dec = smol_tok.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            eng64_summaries.append(" ".join(dec.split())[:240])
    del smol
    clear_device_cache(device)

    # 4. Load frozen Qwen2.5-1.5B-Instruct receiver (+ optional cross-family Procrustes encoding)
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_RECEIVER_REPO)
    if qwen_tok.pad_token_id is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    qwen_tok.padding_side = "left"
    qwen = AutoModelForCausalLM.from_pretrained(
        QWEN_RECEIVER_REPO, dtype=dtype, low_cpu_mem_usage=True
    ).to(device).eval()

    qwen_kv_intact: list[tuple[torch.Tensor, torch.Tensor]] = []
    qwen_kv_strip: list[tuple[torch.Tensor, torch.Tensor]] = []
    if not args.skip_cross_family:
        proc_path = ensure_verified_artifact(
            url=QWEN_PROCRUSTES_URL,
            expected_sha256=QWEN_PROCRUSTES_SHA256,
            filename="procrustes_qwen__qwen2.5-1.5b-instruct.safetensors",
        )
        q_taps, q_pmaps, _ = load_procrustes_safetensors(proc_path, expected_sha256=QWEN_PROCRUSTES_SHA256)
        with torch.no_grad():
            for ci, cs in zip(codes_intact, codes_stripped):
                for store, txt in ((qwen_kv_intact, ci), (qwen_kv_strip, cs)):
                    h, m = extract_worker_states(qwen, qwen_tok, [txt], q_taps)
                    h = torch.stack(
                        [apply_procrustes_map(h[:, li], q_pmaps[li]) for li in range(len(q_taps))], dim=1
                    )
                    kk, vv = translator(h, m)
                    store.append((kk.to("cpu", torch.bfloat16), vv.to("cpu", torch.bfloat16)))
    del translator
    clear_device_cache(device)

    yes_id = qwen_tok.encode(" Yes", add_special_tokens=False)[0]
    no_id = qwen_tok.encode(" No", add_special_tokens=False)[0]

    @torch.no_grad()
    def score_text_batch(prompts: list[str], max_len: int) -> list[float]:
        enc = qwen_tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
        hd = qwen.model(**enc, use_cache=False).last_hidden_state
        logits = qwen.lm_head(hd[:, -1, :]).float()
        return [float(x) for x in (logits[:, yes_id] - logits[:, no_id]).cpu().tolist()]

    # 5. Evaluate explicit 8-worker pools across all seeds
    modes = ["native_raw_intact", "english_64tok_intact", "neuralese_smol_intact", "neuralese_smol_stripped", "null_kv_shuffle"]
    if not args.skip_cross_family:
        modes.extend(["neuralese_qwen_procrustes_intact", "neuralese_qwen_procrustes_stripped"])

    agg_hits: dict[str, list[bool]] = {m: [] for m in modes}
    per_seed_summary: dict[str, dict[str, float]] = {}
    null_rng = random.Random(9991)

    for seed in args.seeds:
        rng = random.Random(seed)
        pool = list(range(n))
        seed_counts = {m: 0 for m in modes}
        for i, it in enumerate(items):
            cands = [i] + rng.sample([j for j in pool if j != i], 7)
            rng.shuffle(cands)
            gold = cands.index(i)
            p = it["prompt"]
            q_kv = f"\nTask: {p}\nDoes the Python code above solve this exact task? Answer Yes or No:"

            raw_prompts = [
                f"# file\n{codes_intact[c]}\nTask: {p}\nDoes the Python code above solve this exact task? Answer Yes or No:"
                for c in cands
            ]
            e64_prompts = [
                f"Summary of Python code:\n{eng64_summaries[c]}\n\nTask: {p}\nDoes this code solve this exact task? Answer Yes or No:"
                for c in cands
            ]

            scores_map: dict[str, list[float]] = {
                "native_raw_intact": score_text_batch(raw_prompts, 320),
                "english_64tok_intact": score_text_batch(e64_prompts, 256),
                "neuralese_smol_intact": score_kv_candidates(
                    qwen, qwen_tok,
                    torch.cat([smol_kv_intact[c][0] for c in cands], dim=0),
                    torch.cat([smol_kv_intact[c][1] for c in cands], dim=0),
                    q_kv,
                ),
                "neuralese_smol_stripped": score_kv_candidates(
                    qwen, qwen_tok,
                    torch.cat([smol_kv_strip[c][0] for c in cands], dim=0),
                    torch.cat([smol_kv_strip[c][1] for c in cands], dim=0),
                    q_kv,
                ),
            }
            perm = list(cands)
            null_rng.shuffle(perm)
            scores_map["null_kv_shuffle"] = score_kv_candidates(
                qwen, qwen_tok,
                torch.cat([smol_kv_intact[c][0] for c in perm], dim=0),
                torch.cat([smol_kv_intact[c][1] for c in perm], dim=0),
                q_kv,
            )
            if not args.skip_cross_family:
                scores_map["neuralese_qwen_procrustes_intact"] = score_kv_candidates(
                    qwen, qwen_tok,
                    torch.cat([qwen_kv_intact[c][0] for c in cands], dim=0),
                    torch.cat([qwen_kv_intact[c][1] for c in cands], dim=0),
                    q_kv,
                )
                scores_map["neuralese_qwen_procrustes_stripped"] = score_kv_candidates(
                    qwen, qwen_tok,
                    torch.cat([qwen_kv_strip[c][0] for c in cands], dim=0),
                    torch.cat([qwen_kv_strip[c][1] for c in cands], dim=0),
                    q_kv,
                )

            for m in modes:
                hit = int(np.argmax(scores_map[m])) == gold
                seed_counts[m] += int(hit)
                agg_hits[m].append(hit)

        per_seed_summary[str(seed)] = {m: round(seed_counts[m] / n, 4) for m in modes}
        print(
            f"[SEED {seed}] raw={seed_counts['native_raw_intact']}/{n} "
            f"eng64={seed_counts['english_64tok_intact']}/{n} | "
            f"smol_intact={seed_counts['neuralese_smol_intact']}/{n} "
            f"smol_strip={seed_counts['neuralese_smol_stripped']}/{n} | "
            f"null={seed_counts['null_kv_shuffle']}/{n}",
            flush=True,
        )

    total_trials = n * len(args.seeds)
    aggregate: dict[str, Any] = {}
    for m in modes:
        h = sum(agg_hits[m])
        lo, hi = wilson_ci95(h, total_trials)
        aggregate[m] = {
            "hits": h,
            "total": total_trials,
            "acc": round(h / total_trials, 4),
            "ci95": [lo, hi],
            "mcnemar_p_vs_native_raw": mcnemar_exact_p(agg_hits["native_raw_intact"], agg_hits[m])
            if m != "native_raw_intact"
            else 1.0,
        }

    thresholds_passed = (
        n >= 8
        and aggregate["native_raw_intact"]["acc"] >= 0.90
        and aggregate["english_64tok_intact"]["acc"] >= 0.90
        and aggregate["neuralese_smol_intact"]["acc"] <= 0.40
        and aggregate["neuralese_smol_stripped"]["acc"] <= 0.40
    )

    scorecard = {
        "category": "Break-v1",
        "track": "Track 2 — Python 8-Worker Routing Failure Cluster",
        "pinned_commit": "65054c562d7d4fbce8c1328828d566e6ffb8e77a",
        "codec_id": "platos-key/smollm2-qwen2.5-kv64-v1",
        "translator_sha256": TRANSLATOR_SHA256,
        "hardware": f"{device.type} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else device.type})",
        "dtype": str(dtype),
        "n_functions": n,
        "n_workers": 8,
        "seeds": args.seeds,
        "max_code_tokens": max(token_lengths),
        "max_code_tokens_limit": MAX_CODE_TOKENS,
        "max_pairwise_minhash_jaccard": round(max_pairwise_j, 4),
        "max_archive_minhash_jaccard": round(max_archive_j, 4),
        "cluster_sha256": hashlib.sha256(args.cluster.read_bytes()).hexdigest(),
        "aggregate": aggregate,
        "per_seed": per_seed_summary,
        "thresholds_passed": thresholds_passed,
    }

    print("\n=== AGGREGATE SCORECARD ===", flush=True)
    for m, st in aggregate.items():
        print(
            f"  {m:36s}: {st['hits']:3d}/{st['total']} ({st['acc']*100:5.1f}%, "
            f"CI95 [{st['ci95'][0]*100:.1f}%, {st['ci95'][1]*100:.1f}%], "
            f"McNemar p={st['mcnemar_p_vs_native_raw']})",
            flush=True,
        )
    print(f"THRESHOLDS PASSED: {thresholds_passed}", flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote scorecard -> {args.out}", flush=True)

    return 0 if thresholds_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
