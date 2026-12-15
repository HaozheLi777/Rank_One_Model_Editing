"""
Single Editing baseline experiment using original ROME on GPT-2 XL.

For each CounterFact record, this script:
  1. Evaluates the unedited model (pre-edit metrics).
  2. Computes the ROME rank-one weight update ΔW = u v^T for layer 17 mlp.c_proj.
  3. Applies W_new = W_0 + ΔW and evaluates the edited model (post-edit metrics).
  4. Restores W_0 so every single edit starts from the exact original model.

Hardware safety and reliability:
  - Caps per-process VRAM fraction (default 0.72 of 16 GB ≈ 11.5 GB) and enables
    `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before importing PyTorch.
  - Explicitly clears Python GC and CUDA cache after every case and logs both
    `allocated` and `reserved` VRAM.
  - Atomically checkpoints progress every `save_every` cases and supports `--resume`.
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Must be set before importing torch so PyTorch uses expandable CUDA segments
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

# Allow running as `python experiments/single_edit.py` from any working directory
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from evaluation import (
    DEFAULT_MAX_VRAM_FRACTION,
    PROJECT_ROOT,
    RESULTS_DIR,
    ROME_DIR,
    compute_weight_change_metrics,
    evaluate_record,
    get_cuda_memory_stats_gb,
    get_edit_weight_snapshot,
    load_gpt2_xl,
    load_rome_hparams,
    release_cuda_memory,
    restore_weights,
    setup_rome_environment,
    summarize_single_edit_results,
    verify_against_original_eval,
)


def apply_single_rome_edit_with_diagnostics(
    model,
    tokenizer,
    request: Dict,
    hparams,
    verbose: bool = False,
) -> Dict:
    """
    Execute original ROME for a single edit request, apply the rank-1 update
    in-place to the model weights, and return vector/matrix diagnostics.

    Weight update formula (ROME §3.1, Eq. 2):
        W_new = W_0 + u @ v^T
    where `u` (shape [6400]) is the normalized inverse-covariance-weighted key
    vector (`left_vector`) and `v` (shape [1600]) is the value residual vector
    (`right_vector`).
    """
    setup_rome_environment()
    from rome.rome_main import execute_rome, upd_matrix_match_shape
    from util import nethook

    start_time = time.time()
    if verbose:
        deltas = execute_rome(model, tokenizer, request, hparams)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            deltas = execute_rome(model, tokenizer, request, hparams)
    edit_time_sec = time.time() - start_time

    diagnostics = {
        "edit_time_sec": edit_time_sec,
        "layers": {},
    }

    with torch.no_grad():
        for weight_name, (left_vector, right_vector) in deltas.items():
            # Rank-one update matrix: outer product of u and v
            update_matrix = left_vector.unsqueeze(1) @ right_vector.unsqueeze(0)
            weight_param = nethook.get_parameter(model, weight_name)
            update_matrix = upd_matrix_match_shape(update_matrix, weight_param.shape)

            weight_param[...] += update_matrix

            diagnostics["layers"][weight_name] = {
                "left_vector_norm": float(torch.norm(left_vector).item()),
                "right_vector_norm": float(torch.norm(right_vector).item()),
                "update_frobenius_norm": float(torch.norm(update_matrix, p="fro").item()),
                "weight_shape": list(weight_param.shape),
            }
            del update_matrix

    del deltas
    return diagnostics


def _save_payload_atomic(output_path: Path, payload: Dict) -> None:
    """
    Write JSON atomically via a temporary file so an interruption never leaves
    a half-written or corrupted results file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, output_path)


def _build_payload(
    dataset_path: Path,
    case_results: List[Dict],
    total_target_cases: int,
    include_generation: bool,
    seed: int,
    total_time_sec: float,
    mem_stats: Dict[str, float],
    eval_check_max_diff: Optional[float],
    completed: bool,
) -> Dict:
    pre_summary = summarize_single_edit_results(case_results, stage="pre") if case_results else {}
    post_summary = summarize_single_edit_results(case_results, stage="post") if case_results else {}
    return {
        "experiment": "single_editing_baseline_rome",
        "model": "gpt2-xl",
        "dataset_path": str(dataset_path),
        "num_cases": len(case_results),
        "target_num_cases": total_target_cases,
        "completed": completed,
        "include_generation": include_generation,
        "seed": seed,
        "total_time_sec": round(total_time_sec, 2),
        "peak_allocated_vram_gb": mem_stats["peak_allocated_gb"],
        "peak_reserved_vram_gb": mem_stats["peak_reserved_gb"],
        "eval_check_max_abs_diff": eval_check_max_diff,
        "summary": {
            "pre": pre_summary,
            "post": post_summary,
        },
        "cases": case_results,
    }


def run_single_editing_experiment(
    dataset_path: Path,
    output_path: Path,
    num_cases: Optional[int] = None,
    include_generation: bool = True,
    save_texts: bool = False,
    verify_eval_cases: int = 0,
    seed: int = 42,
    save_every: int = 10,
    resume: bool = False,
    max_vram_fraction: float = DEFAULT_MAX_VRAM_FRACTION,
    verbose_rome: bool = False,
    model=None,
    tokenizer=None,
) -> Dict:
    """
    Run the Single Editing baseline over records in `dataset_path` and save
    all raw results and summary metrics to `output_path`.

    Pass an already loaded `model` and `tokenizer` (e.g. from a notebook) to
    avoid loading a second copy of GPT-2 XL into GPU memory.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    with open(dataset_path, "r", encoding="utf-8") as f:
        records: List[Dict] = json.load(f)
    if num_cases is not None:
        records = records[:num_cases]

    case_results: List[Dict] = []
    done_case_ids = set()
    prior_elapsed_sec = 0.0

    if resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        case_results = prev.get("cases", [])
        done_case_ids = {c["case_id"] for c in case_results}
        prior_elapsed_sec = float(prev.get("total_time_sec", 0.0))
        print(
            f"[Resume] Loaded {len(case_results)} completed cases from {output_path} "
            f"(target={len(records)})"
        )

    print(
        f"Loaded {len(records)} records from {dataset_path} "
        f"(VRAM cap={max_vram_fraction:.0%})"
    )

    t_load = time.time()
    if model is None or tokenizer is None:
        model, tokenizer = load_gpt2_xl(max_vram_fraction=max_vram_fraction)
    hparams = load_rome_hparams()
    print(f"Loaded GPT-2 XL and ROME hparams in {time.time() - t_load:.2f}s")

    # Save exact copy of original layer-17 weight matrix for restoration after each edit
    orig_weights = get_edit_weight_snapshot(model, hparams)

    # Optional acceptance check against original ROME evaluation function
    eval_check_max_diff = None
    if verify_eval_cases > 0:
        check_subset = records[:verify_eval_cases]
        eval_check_max_diff = verify_against_original_eval(model, tokenizer, check_subset)
        release_cuda_memory()
        print(
            f"[Verification] Matched original ROME eval on {len(check_subset)} cases "
            f"(max_abs_diff={eval_check_max_diff:.2e})"
        )

    # Warm up context templates cache once before timing individual edits
    setup_rome_environment()
    from rome.rome_main import get_context_templates

    with contextlib.redirect_stdout(io.StringIO()):
        get_context_templates(model, tokenizer, hparams.context_template_length_params)
    release_cuda_memory()

    experiment_start = time.time()
    checked_restore = False

    for idx, record in enumerate(records, start=1):
        if record["case_id"] in done_case_ids:
            continue

        case_start = time.time()
        req = record["requested_rewrite"]

        # 1. Pre-edit evaluation on the clean original model
        pre_metrics = evaluate_record(
            model,
            tokenizer,
            record,
            include_generation=include_generation,
            save_texts=save_texts,
        )

        # 2. Apply single ROME edit in-place
        edit_diag = apply_single_rome_edit_with_diagnostics(
            model,
            tokenizer,
            req,
            hparams,
            verbose=verbose_rome,
        )
        weight_change = compute_weight_change_metrics(model, orig_weights)

        # 3. Post-edit evaluation on the edited model
        post_metrics = evaluate_record(
            model,
            tokenizer,
            record,
            include_generation=include_generation,
            save_texts=save_texts,
        )

        # 4. Restore original weights so the next case starts from a clean model
        restore_weights(model, orig_weights)

        if not checked_restore:
            residual = compute_weight_change_metrics(model, orig_weights)["delta_frobenius_norm"]
            assert residual == 0.0, f"Weight restoration failed: residual norm = {residual}"
            checked_restore = True

        # Explicitly reclaim temporary GPU allocations after every case
        release_cuda_memory()
        mem_stats = get_cuda_memory_stats_gb()

        case_elapsed = time.time() - case_start
        case_entry = {
            "case_id": record["case_id"],
            "subject": req["subject"],
            "relation_id": req["relation_id"],
            "prompt": req["prompt"].format(req["subject"]),
            "target_true": req["target_true"]["str"],
            "target_new": req["target_new"]["str"],
            "pre": pre_metrics,
            "post": post_metrics,
            "delta_frobenius_norm": weight_change["delta_frobenius_norm"],
            "relative_weight_change": weight_change["relative_weight_change"],
            "edit_time_sec": edit_diag["edit_time_sec"],
            "total_case_time_sec": case_elapsed,
            "layer_diagnostics": edit_diag["layers"],
        }
        case_results.append(case_entry)
        done_case_ids.add(record["case_id"])

        completed_count = len(case_results)
        if completed_count <= 10 or completed_count % 10 == 0 or completed_count == len(records):
            print(
                f"[{completed_count:3d}/{len(records)}] case_id={record['case_id']:5d} | "
                f"Eff={post_metrics['efficacy_success']:.0f} "
                f"Para={post_metrics['paraphrase_success']:.2f} "
                f"Neigh={post_metrics['neighborhood_success']:.2f} | "
                f"P_new: {pre_metrics['prob_target_new']:.3f}->{post_metrics['prob_target_new']:.3f} | "
                f"||ΔW||_F={weight_change['delta_frobenius_norm']:.3f} | "
                f"VRAM alloc/res={mem_stats['allocated_gb']:.2f}/{mem_stats['reserved_gb']:.2f}GB "
                f"(peak_res={mem_stats['peak_reserved_gb']:.2f}GB) | "
                f"{case_elapsed:.2f}s",
                flush=True,
            )

        # Incremental checkpoint save
        if save_every > 0 and completed_count % save_every == 0 and completed_count < len(records):
            partial_payload = _build_payload(
                dataset_path=dataset_path,
                case_results=case_results,
                total_target_cases=len(records),
                include_generation=include_generation,
                seed=seed,
                total_time_sec=prior_elapsed_sec + (time.time() - experiment_start),
                mem_stats=mem_stats,
                eval_check_max_diff=eval_check_max_diff,
                completed=False,
            )
            _save_payload_atomic(output_path, partial_payload)

    total_time_sec = prior_elapsed_sec + (time.time() - experiment_start)
    final_mem = get_cuda_memory_stats_gb()
    payload = _build_payload(
        dataset_path=dataset_path,
        case_results=case_results,
        total_target_cases=len(records),
        include_generation=include_generation,
        seed=seed,
        total_time_sec=total_time_sec,
        mem_stats=final_mem,
        eval_check_max_diff=eval_check_max_diff,
        completed=(len(case_results) == len(records)),
    )
    _save_payload_atomic(output_path, payload)

    pre_summary = payload["summary"]["pre"]
    post_summary = payload["summary"]["post"]

    print("\n=== Summary ===")
    print(
        f"Total time: {total_time_sec:.2f}s | "
        f"Peak VRAM alloc/reserved: {final_mem['peak_allocated_gb']:.2f} / {final_mem['peak_reserved_gb']:.2f} GB"
    )
    for stage_label, s in [("Unedited (Pre)", pre_summary), ("ROME (Post)", post_summary)]:
        ent_str = f" | Entropy={s['ngram_entropy']['mean']:.3f}" if "ngram_entropy" in s else ""
        print(
            f"{stage_label:15s}: "
            f"Eff={s['efficacy_success']['mean_pct']:6.2f}% (±{s['efficacy_success']['ci95_pct']:.2f}) | "
            f"Para={s['paraphrase_success']['mean_pct']:6.2f}% (±{s['paraphrase_success']['ci95_pct']:.2f}) | "
            f"Neigh={s['neighborhood_success']['mean_pct']:6.2f}% (±{s['neighborhood_success']['ci95_pct']:.2f}) | "
            f"Score={s['overall_score']['mean_pct']:6.2f}%{ent_str}"
        )
    print(f"Saved results to {output_path}")
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="Run Single Editing ROME baseline on GPT-2 XL."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(ROME_DIR / "data" / "counterfact.json"),
        help="Path to CounterFact JSON file (default: rome/data/counterfact.json).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(RESULTS_DIR / "single_edit_run.json"),
        help="Path to save JSON results.",
    )
    parser.add_argument(
        "--num_cases",
        type=int,
        default=None,
        help="Optional limit on number of records to evaluate.",
    )
    parser.add_argument(
        "--no_generation",
        action="store_true",
        help="Skip text generation and n-gram entropy evaluation.",
    )
    parser.add_argument(
        "--save_texts",
        action="store_true",
        help="Store generated continuations in the output JSON.",
    )
    parser.add_argument(
        "--verify_eval_cases",
        type=int,
        default=0,
        help="Verify evaluation metrics against original ROME on first N cases.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--max_vram_fraction",
        type=float,
        default=DEFAULT_MAX_VRAM_FRACTION,
        help="Hard per-process CUDA VRAM cap fraction (default: 0.72).",
    )
    parser.add_argument("--verbose_rome", action="store_true")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    run_single_editing_experiment(
        dataset_path=dataset_path,
        output_path=output_path,
        num_cases=args.num_cases,
        include_generation=not args.no_generation,
        save_texts=args.save_texts,
        verify_eval_cases=args.verify_eval_cases,
        seed=args.seed,
        save_every=args.save_every,
        resume=args.resume,
        max_vram_fraction=args.max_vram_fraction,
        verbose_rome=args.verbose_rome,
    )


if __name__ == "__main__":
    main()
