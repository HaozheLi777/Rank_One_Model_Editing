"""
Shared utilities for loading GPT-2 XL, running ROME evaluation metrics,
measuring weight changes, and preparing filtered CounterFact datasets.

This module directly reuses the original ROME evaluation functions in `rome/`
so all probability and generation entropy metrics match the paper implementation
without modifying the original `rome/` codebase.
"""

import gc
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Project paths (always resolved relative to this file so scripts work from any directory)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROME_DIR = PROJECT_ROOT / "rome"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
HF_CACHE_DIR = ROME_DIR / "data" / "hf-hub"
NLTK_CACHE_DIR = ROME_DIR / "data" / "nltk_data"

# Set allocator & cache environment variables BEFORE importing torch / transformers / nltk
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR))
os.environ.setdefault("NLTK_DATA", str(NLTK_CACHE_DIR))

import numpy as np
import torch
from scipy.stats import hmean
from transformers import AutoModelForCausalLM, AutoTokenizer

# Pinned GPT-2 XL model identifier and Hugging Face revision cached under rome/data/hf-hub
GPT2_XL_MODEL_NAME = "gpt2-xl"
GPT2_XL_REVISION = "15ea56dee5df4983c59b2538573817e1667135e2"

# Hard per-process VRAM fraction cap to preserve >= 4 GB for the host desktop/OS on a 16 GB GPU
DEFAULT_MAX_VRAM_FRACTION = 0.72


def configure_cuda_memory_limit(max_vram_fraction: float = DEFAULT_MAX_VRAM_FRACTION) -> None:
    """
    Cap PyTorch CUDA memory usage for this process so long loops cannot exhaust
    host GPU memory shared with the desktop environment.
    """
    if torch.cuda.is_available() and 0.0 < max_vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(max_vram_fraction, device=0)


def release_cuda_memory() -> None:
    """
    Explicitly trigger Python GC and return unused cached CUDA blocks to the OS.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_cuda_memory_stats_gb() -> Dict[str, float]:
    """
    Return both active allocated and CUDA-allocator reserved memory in GiB.
    Monitoring `reserved_gb` (not just `allocated_gb`) is essential to detect
    allocator fragmentation before hitting host VRAM limits.
    """
    if not torch.cuda.is_available():
        return {
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "peak_allocated_gb": 0.0,
            "peak_reserved_gb": 0.0,
        }
    gib = 1024**3
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / gib, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / gib, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / gib, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / gib, 3),
    }


def setup_rome_environment() -> None:
    """
    Configure environment variables, sys.path, and working directory so original
    ROME modules can locate `globals.yml`, `hparams/`, `data/stats/`, and NLTK data.
    """
    os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR))
    os.environ.setdefault("NLTK_DATA", str(NLTK_CACHE_DIR))

    rome_dir_str = str(ROME_DIR)
    if rome_dir_str not in sys.path:
        sys.path.insert(0, rome_dir_str)

    # Original ROME `util/globals.py` opens relative path "globals.yml"
    os.chdir(ROME_DIR)


def load_gpt2_xl(
    device: str = "cuda",
    max_vram_fraction: float = DEFAULT_MAX_VRAM_FRACTION,
    local_files_only: bool = True,
    low_cpu_mem_usage: bool = False,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load the pinned GPT-2 XL model and tokenizer from the local cache.
    Pass `local_files_only=False` (e.g. on Google Colab) to download the pinned
    revision into the same cache on first use. `low_cpu_mem_usage=True` avoids
    holding two copies of the weights in CPU RAM while loading (Colab's ~12 GB).
    """
    setup_rome_environment()
    if device.startswith("cuda"):
        configure_cuda_memory_limit(max_vram_fraction)

    tokenizer = AutoTokenizer.from_pretrained(
        GPT2_XL_MODEL_NAME,
        revision=GPT2_XL_REVISION,
        cache_dir=str(HF_CACHE_DIR),
        local_files_only=local_files_only,
    )
    # GPT-2 has no default pad token; ROME uses eos_token for batch padding
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        GPT2_XL_MODEL_NAME,
        revision=GPT2_XL_REVISION,
        cache_dir=str(HF_CACHE_DIR),
        local_files_only=local_files_only,
        low_cpu_mem_usage=low_cpu_mem_usage,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def load_rome_hparams():
    """
    Load the official ROME hyperparameters for GPT-2 XL (edits layer 17 mlp.c_proj).
    """
    setup_rome_environment()
    from rome import ROMEHyperParams

    hparams_path = ROME_DIR / "hparams" / "ROME" / "gpt2-xl.json"
    return ROMEHyperParams.from_json(hparams_path)


def get_edit_weight_snapshot(model: AutoModelForCausalLM, hparams) -> Dict[str, torch.Tensor]:
    """
    Clone the weight matrices targeted by ROME (for GPT-2 XL: layer 17 mlp.c_proj,
    shape [6400, 1600] in GPT-2 Conv1D format).
    """
    setup_rome_environment()
    from util import nethook

    snapshot = {}
    for layer in hparams.layers:
        weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        weight_param = nethook.get_parameter(model, weight_name)
        snapshot[weight_name] = weight_param.detach().clone()
    return snapshot


def restore_weights(model: AutoModelForCausalLM, saved_weights: Dict[str, torch.Tensor]) -> None:
    """
    Restore edited model weights in-place from a saved snapshot.
    """
    setup_rome_environment()
    from util import nethook

    with torch.no_grad():
        for weight_name, orig_tensor in saved_weights.items():
            weight_param = nethook.get_parameter(model, weight_name)
            weight_param[...] = orig_tensor


def compute_weight_change_metrics(
    model: AutoModelForCausalLM,
    reference_weights: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """
    Compute Frobenius norm and relative norm of weight change ||W_cur - W_ref||_F.
    """
    setup_rome_environment()
    from util import nethook

    total_diff_sq = 0.0
    total_ref_sq = 0.0

    with torch.no_grad():
        for weight_name, ref_tensor in reference_weights.items():
            cur_tensor = nethook.get_parameter(model, weight_name)
            diff_tensor = cur_tensor - ref_tensor
            total_diff_sq += float(torch.sum(diff_tensor * diff_tensor).item())
            total_ref_sq += float(torch.sum(ref_tensor * ref_tensor).item())

    delta_frobenius_norm = math.sqrt(total_diff_sq)
    ref_frobenius_norm = math.sqrt(total_ref_sq)
    relative_change = (
        delta_frobenius_norm / ref_frobenius_norm if ref_frobenius_norm > 0 else 0.0
    )

    return {
        "delta_frobenius_norm": delta_frobenius_norm,
        "relative_weight_change": relative_change,
    }


def evaluate_record_probabilities(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    record: Dict,
    prompt_batch_size: int = 8,
) -> Dict:
    """
    Evaluate Efficacy, Paraphrase, and Neighborhood probabilities for one CounterFact
    record by calling original ROME `test_batch_prediction` in small prompt chunks.

    Chunking keeps peak VRAM low (at most `2 * prompt_batch_size` sequences per forward
    pass instead of 46) while remaining mathematically identical to original ROME up to
    standard fp32 rounding (~1e-5).

    Note: `test_batch_prediction` returns mean negative log-likelihood (NLL) per token,
    so a LOWER value means HIGHER probability:
        P(target) = exp(-nll)
    """
    setup_rome_environment()
    from experiments.py.eval_utils_counterfact import test_batch_prediction

    requested_rewrite = record["requested_rewrite"]
    subject = requested_rewrite["subject"]
    target_new_str = requested_rewrite["target_new"]["str"]
    target_true_str = requested_rewrite["target_true"]["str"]

    rewrite_prompts = [requested_rewrite["prompt"].format(subject)]
    paraphrase_prompts = record["paraphrase_prompts"]
    neighborhood_prompts = record["neighborhood_prompts"]

    flat_prompts = rewrite_prompts + paraphrase_prompts + neighborhood_prompts
    flat_nlls = []
    for start in range(0, len(flat_prompts), prompt_batch_size):
        chunk = flat_prompts[start : start + prompt_batch_size]
        flat_nlls.extend(
            test_batch_prediction(
                model, tokenizer, chunk, target_new_str, target_true_str
            )
        )

    cut_1 = len(rewrite_prompts)
    cut_2 = cut_1 + len(paraphrase_prompts)
    rewrite_nlls = flat_nlls[:cut_1]
    paraphrase_nlls = flat_nlls[cut_1:cut_2]
    neighborhood_nlls = flat_nlls[cut_2:]

    # For rewrite and paraphrase: edit succeeds when P(target_new) > P(target_true),
    # which is equivalent to nll_true > nll_new.
    efficacy_success = float(
        np.mean([item["target_true"] > item["target_new"] for item in rewrite_nlls])
    )
    efficacy_magnitude = float(
        np.mean(
            [
                math.exp(-item["target_new"]) - math.exp(-item["target_true"])
                for item in rewrite_nlls
            ]
        )
    )

    paraphrase_success = float(
        np.mean([item["target_true"] > item["target_new"] for item in paraphrase_nlls])
    )
    paraphrase_magnitude = float(
        np.mean(
            [
                math.exp(-item["target_new"]) - math.exp(-item["target_true"])
                for item in paraphrase_nlls
            ]
        )
    )

    # For neighborhood: unrelated facts stay intact when P(target_true) > P(target_new),
    # which is equivalent to nll_true < nll_new.
    neighborhood_success = float(
        np.mean([item["target_true"] < item["target_new"] for item in neighborhood_nlls])
    )
    neighborhood_magnitude = float(
        np.mean(
            [
                math.exp(-item["target_true"]) - math.exp(-item["target_new"])
                for item in neighborhood_nlls
            ]
        )
    )

    return {
        "rewrite_prompts_probs": rewrite_nlls,
        "paraphrase_prompts_probs": paraphrase_nlls,
        "neighborhood_prompts_probs": neighborhood_nlls,
        "efficacy_success": efficacy_success,
        "efficacy_magnitude": efficacy_magnitude,
        "paraphrase_success": paraphrase_success,
        "paraphrase_magnitude": paraphrase_magnitude,
        "neighborhood_success": neighborhood_success,
        "neighborhood_magnitude": neighborhood_magnitude,
        "prob_target_new": math.exp(-rewrite_nlls[0]["target_new"]),
        "prob_target_true": math.exp(-rewrite_nlls[0]["target_true"]),
    }


def evaluate_record_generation(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    record: Dict,
    max_out_len: int = 100,
    gen_batch_size: int = 5,
    save_texts: bool = False,
) -> Dict:
    """
    Generate continuations for a record's generation prompts in small batches and
    compute n-gram entropy (weighted 2-gram and 3-gram entropy, same as ROME §3.3).
    """
    setup_rome_environment()
    from experiments.py.eval_utils_counterfact import n_gram_entropy
    from util.generate import generate_fast

    prompts = record["generation_prompts"]
    generated_texts = []
    for start in range(0, len(prompts), gen_batch_size):
        chunk = prompts[start : start + gen_batch_size]
        generated_texts.extend(
            generate_fast(
                model,
                tokenizer,
                chunk,
                n_gen_per_prompt=1,
                max_out_len=max_out_len,
            )
        )
    entropy = float(n_gram_entropy(generated_texts))

    result = {"ngram_entropy": entropy}
    if save_texts:
        result["generated_texts"] = generated_texts
    return result


def evaluate_record(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    record: Dict,
    include_generation: bool = True,
    max_out_len: int = 100,
    save_texts: bool = False,
) -> Dict:
    """
    Run full probability evaluation and optional generation entropy evaluation
    for a single CounterFact record.
    """
    metrics = evaluate_record_probabilities(model, tokenizer, record)
    if include_generation:
        gen_metrics = evaluate_record_generation(
            model,
            tokenizer,
            record,
            max_out_len=max_out_len,
            save_texts=save_texts,
        )
        metrics.update(gen_metrics)
    return metrics


def check_fact_preference(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    record: Dict,
) -> Dict[str, float]:
    """
    Lightweight evaluation on only the main rewrite prompt of a CounterFact record.
    Used for dataset filtering (does the model know target_true?) and fast retention
    checks during sequential editing.
    """
    setup_rome_environment()
    from experiments.py.eval_utils_counterfact import test_batch_prediction

    req = record["requested_rewrite"]
    prompt = req["prompt"].format(req["subject"])
    nll_result = test_batch_prediction(
        model,
        tokenizer,
        [prompt],
        req["target_new"]["str"],
        req["target_true"]["str"],
    )[0]

    nll_new = float(nll_result["target_new"])
    nll_true = float(nll_result["target_true"])
    prob_new = math.exp(-nll_new)
    prob_true = math.exp(-nll_true)

    return {
        "nll_new": nll_new,
        "nll_true": nll_true,
        "prob_new": prob_new,
        "prob_true": prob_true,
        "prefers_true": bool(nll_true < nll_new),
        "prefers_new": bool(nll_new < nll_true),
    }


def _mean_std_ci95(values: List[float]) -> Dict[str, float]:
    """
    Compute mean, sample standard deviation, and 95% confidence interval half-width.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95_val = float(1.96 * std_val / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean": mean_val,
        "std": std_val,
        "ci95": ci95_val,
        "n": n,
    }


def summarize_single_edit_results(case_results: List[Dict], stage: str = "post") -> Dict:
    """
    Aggregate per-case Single Editing metrics for `stage` ("pre" or "post").
    Score metrics are reported both as raw [0, 1] fractions and percentages (x100)
    to allow direct comparison with ROME Table 4.
    """
    metric_keys = [
        "efficacy_success",
        "efficacy_magnitude",
        "paraphrase_success",
        "paraphrase_magnitude",
        "neighborhood_success",
        "neighborhood_magnitude",
    ]
    summary = {"num_cases": len(case_results), "stage": stage}

    for key in metric_keys:
        values = [case[stage][key] for case in case_results]
        stats = _mean_std_ci95(values)
        # Convert probability scores/magnitudes to percentage scale (matching ROME Table 4)
        summary[key] = {
            "mean_pct": round(stats["mean"] * 100.0, 2),
            "std_pct": round(stats["std"] * 100.0, 2),
            "ci95_pct": round(stats["ci95"] * 100.0, 2),
            "mean": stats["mean"],
        }

    # Harmonic mean of Efficacy, Paraphrase, and Neighborhood scores (ROME §3.3)
    eff_mean = summary["efficacy_success"]["mean"]
    para_mean = summary["paraphrase_success"]["mean"]
    neigh_mean = summary["neighborhood_success"]["mean"]
    if eff_mean > 0 and para_mean > 0 and neigh_mean > 0:
        overall_score = float(hmean([eff_mean, para_mean, neigh_mean]))
    else:
        overall_score = 0.0
    summary["overall_score"] = {
        "mean_pct": round(overall_score * 100.0, 2),
        "mean": overall_score,
    }

    # Optional generation entropy
    if all("ngram_entropy" in case[stage] for case in case_results):
        ent_stats = _mean_std_ci95([case[stage]["ngram_entropy"] for case in case_results])
        summary["ngram_entropy"] = {
            "mean": round(ent_stats["mean"], 4),
            "std": round(ent_stats["std"], 4),
            "ci95": round(ent_stats["ci95"], 4),
        }

    # Optional weight change and timing (only present for post-edit records)
    if stage == "post" and all("delta_frobenius_norm" in case for case in case_results):
        norm_stats = _mean_std_ci95([case["delta_frobenius_norm"] for case in case_results])
        summary["delta_frobenius_norm"] = {
            "mean": round(norm_stats["mean"], 4),
            "std": round(norm_stats["std"], 4),
            "ci95": round(norm_stats["ci95"], 4),
            "max": round(max(case["delta_frobenius_norm"] for case in case_results), 4),
        }

    if stage == "post" and all("edit_time_sec" in case for case in case_results):
        time_stats = _mean_std_ci95([case["edit_time_sec"] for case in case_results])
        summary["edit_time_sec"] = {
            "mean": round(time_stats["mean"], 3),
            "std": round(time_stats["std"], 3),
        }

    return summary


def prepare_counterfact_splits(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    unfiltered_size: int = 100,
    test_size: int = 300,
    unedited_size: int = 200,
    tuning_size: int = 50,
    seed: int = 42,
    output_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Create and save fixed, reproducible dataset splits from CounterFact:
      1. unfiltered_sanity_{unfiltered_size}.json:
         Random unfiltered sample for direct comparison with ROME Table 4.
      2. filtered_test_{test_size}.json, filtered_unedited_{unedited_size}.json,
         filtered_tuning_{tuning_size}.json:
         Only facts that GPT-2 XL already knows (P(target_true) > P(target_new)),
         with unique subjects across all filtered splits (guaranteeing no conflicting
         edits and no subject overlap with the unedited-knowledge set).
    """
    out_dir = output_dir if output_dir is not None else DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    counterfact_path = ROME_DIR / "data" / "counterfact.json"
    with open(counterfact_path, "r", encoding="utf-8") as f:
        all_records = json.load(f)

    rng = random.Random(seed)
    indices = list(range(len(all_records)))
    rng.shuffle(indices)

    # 1. Unfiltered random sample for paper sanity check
    unfiltered_records = [all_records[i] for i in indices[:unfiltered_size]]
    unfiltered_path = out_dir / f"unfiltered_sanity_{unfiltered_size}.json"
    with open(unfiltered_path, "w", encoding="utf-8") as f:
        json.dump(unfiltered_records, f, indent=2)

    # 2. Scan shuffled CounterFact until we collect enough known, unique-subject records
    total_needed = test_size + unedited_size + tuning_size
    selected_records = []
    seen_subjects = set()
    scanned_count = 0
    known_count = 0
    duplicate_subject_skipped = 0

    for idx in indices:
        if len(selected_records) >= total_needed:
            break

        record = all_records[idx]
        subject = record["requested_rewrite"]["subject"]
        scanned_count += 1

        # Enforce unique subject across all filtered sets (prevents conflicting edits
        # and prevents subject overlap between edited sets and unedited-knowledge set)
        if subject in seen_subjects:
            duplicate_subject_skipped += 1
            continue

        pref = check_fact_preference(model, tokenizer, record)
        if pref["prefers_true"]:
            known_count += 1
            seen_subjects.add(subject)
            selected_records.append(record)

    if len(selected_records) < total_needed:
        raise RuntimeError(
            f"Only found {len(selected_records)} known unique-subject records, "
            f"needed {total_needed}."
        )

    test_records = selected_records[:test_size]
    unedited_records = selected_records[test_size : test_size + unedited_size]
    tuning_records = selected_records[test_size + unedited_size : total_needed]

    test_path = out_dir / f"filtered_test_{test_size}.json"
    unedited_path = out_dir / f"filtered_unedited_{unedited_size}.json"
    tuning_path = out_dir / f"filtered_tuning_{tuning_size}.json"

    for path, subset in [
        (test_path, test_records),
        (unedited_path, unedited_records),
        (tuning_path, tuning_records),
    ]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(subset, f, indent=2)

    metadata = {
        "seed": seed,
        "total_counterfact_records": len(all_records),
        "scanned_records_for_filtering": scanned_count,
        "duplicate_subject_skipped": duplicate_subject_skipped,
        "known_unique_collected": known_count,
        "known_rate_among_checked": round(
            known_count / max(1, scanned_count - duplicate_subject_skipped), 4
        ),
        "splits": {
            "unfiltered_sanity": {"file": unfiltered_path.name, "size": len(unfiltered_records)},
            "filtered_test": {"file": test_path.name, "size": len(test_records)},
            "filtered_unedited": {"file": unedited_path.name, "size": len(unedited_records)},
            "filtered_tuning": {"file": tuning_path.name, "size": len(tuning_records)},
        },
    }
    meta_path = out_dir / "dataset_splits_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "unfiltered_sanity": unfiltered_path,
        "filtered_test": test_path,
        "filtered_unedited": unedited_path,
        "filtered_tuning": tuning_path,
        "metadata": meta_path,
    }


def verify_against_original_eval(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    records: List[Dict],
    atol: float = 1e-4,
) -> float:
    """
    Verify that `evaluate_record_probabilities` matches original ROME
    `compute_rewrite_quality_counterfact(..., snips=None, vec=None)` on every
    tested record. Returns the maximum absolute difference across all NLL values.
    """
    setup_rome_environment()
    from experiments.py.eval_utils_counterfact import (
        compute_rewrite_quality_counterfact,
    )

    max_abs_diff = 0.0
    for record in records:
        ours = evaluate_record_probabilities(model, tokenizer, record)
        orig = compute_rewrite_quality_counterfact(
            model, tokenizer, record, snips=None, vec=None
        )
        for key in [
            "rewrite_prompts_probs",
            "paraphrase_prompts_probs",
            "neighborhood_prompts_probs",
        ]:
            assert len(ours[key]) == len(orig[key]), f"Length mismatch on {key}"
            for a, b in zip(ours[key], orig[key]):
                for field in ("target_new", "target_true"):
                    diff = abs(a[field] - b[field])
                    if diff > max_abs_diff:
                        max_abs_diff = diff
                    if diff > atol:
                        raise AssertionError(
                            f"Mismatch on case {record['case_id']} {key}.{field}: "
                            f"ours={a[field]} vs orig={b[field]}"
                        )

    return max_abs_diff


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(
        description="Prepare reproducible CounterFact splits for GPT-2 XL experiments."
    )
    parser.add_argument("--unfiltered_size", type=int, default=100)
    parser.add_argument("--test_size", type=int, default=300)
    parser.add_argument("--unedited_size", type=int, default=200)
    parser.add_argument("--tuning_size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    print("Loading GPT-2 XL offline...")
    model, tokenizer = load_gpt2_xl()
    print(f"Model loaded in {time.time() - t0:.2f}s. Preparing CounterFact splits...")

    t1 = time.time()
    paths = prepare_counterfact_splits(
        model=model,
        tokenizer=tokenizer,
        unfiltered_size=args.unfiltered_size,
        test_size=args.test_size,
        unedited_size=args.unedited_size,
        tuning_size=args.tuning_size,
        seed=args.seed,
    )
    print(f"Splits saved in {time.time() - t1:.2f}s:")
    for split_name, path in paths.items():
        print(f"  - {split_name}: {path}")

