"""
Sequential Editing experiment (Experiment B) and the controlled comparison for
improved ROME variants (Experiment C).

One run = one edit method (`EditConfig`) x one edit order (`order_seed`):
  1. Shuffle the edit set with `order_seed` and take the first `num_edits` facts.
  2. Apply the edits one after another without restoring the weights
     (`mode="sequential"`), or restore after every edit (`mode="independent"`,
     i.e. Single Editing with exactly the same edits and evaluation).
  3. Right after each edit: evaluate that edit (efficacy / paraphrase /
     neighborhood), its update norm, and the total distance ||W_t - W_0||_F.
  4. At each evaluation point t: re-evaluate every earlier edit (retention),
     the unedited-knowledge set, the custom questions, and generation entropy
     on a fixed subset of prompts.

Progress, the edited weight matrix and the edit state are checkpointed so a
Colab disconnect only loses the edits since the last checkpoint.
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from editing import ROME_BASELINE, EditConfig, EditState, edit
from evaluation import (
    check_fact_preference,
    compute_weight_change_metrics,
    evaluate_record_generation,
    evaluate_record_probabilities,
    get_cuda_memory_stats_gb,
    get_edit_weight_snapshot,
    release_cuda_memory,
    restore_weights,
)

DEFAULT_EVAL_POINTS = (0, 1, 5, 10, 25, 50, 75, 100)


def edit_order(records: List[Dict], num_edits: int, order_seed: int) -> List[Dict]:
    """Shuffle with a fixed seed and take the first `num_edits` records."""
    rng = np.random.RandomState(order_seed)
    idx = rng.permutation(len(records))[:num_edits]
    return [records[i] for i in idx]


def _short(m: Dict) -> Dict:
    """Keep only the scalar metrics of `evaluate_record_probabilities`."""
    keys = [
        "efficacy_success",
        "paraphrase_success",
        "neighborhood_success",
        "efficacy_magnitude",
        "paraphrase_magnitude",
        "neighborhood_magnitude",
        "prob_target_new",
        "prob_target_true",
    ]
    return {k: m[k] for k in keys}


def _knowledge_accuracy(model, tok, records: List[Dict]) -> Dict:
    """Share of never-edited facts where the model still prefers the true answer."""
    per = []
    for r in records:
        p = check_fact_preference(model, tok, r)
        per.append(
            {
                "case_id": r["case_id"],
                "correct": p["prefers_true"],
                "prob_true": p["prob_true"],
                "prob_new": p["prob_new"],
            }
        )
    acc = float(np.mean([x["correct"] for x in per])) if per else float("nan")
    return {"accuracy": acc, "per_record": per}


def _generation_entropy(model, tok, records: List[Dict], seed: int) -> Dict:
    """Generation entropy on a fixed set of prompts; sampling is seeded for comparability."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    vals = [evaluate_record_generation(model, tok, r)["ngram_entropy"] for r in records]
    return {"mean": float(np.mean(vals)) if vals else float("nan"), "per_record": vals}


def _evaluation_point(
    model,
    tok,
    step: int,
    applied: List[Dict],
    per_edit: List[Dict],
    unedited_records: List[Dict],
    custom_records: List[Dict],
    gen_records: List[Dict],
    gen_seed: int,
    orig_weights: Dict,
) -> Dict:
    t0 = time.time()
    retention = []
    for rec, log in zip(applied, per_edit):
        m = _short(evaluate_record_probabilities(model, tok, rec))
        m["case_id"] = rec["case_id"]
        m["worked_when_made"] = log["immediate"]["efficacy_success"] >= 1.0
        retention.append(m)

    worked = [r for r in retention if r["worked_when_made"]]
    point = {
        "step": step,
        "num_applied": len(applied),
        "retention_rate": float(np.mean([r["efficacy_success"] for r in worked])) if worked else None,
        "retention_paraphrase": float(np.mean([r["paraphrase_success"] for r in worked]))
        if worked
        else None,
        "edited_efficacy": float(np.mean([r["efficacy_success"] for r in retention]))
        if retention
        else None,
        "edited_paraphrase": float(np.mean([r["paraphrase_success"] for r in retention]))
        if retention
        else None,
        "edited_neighborhood": float(np.mean([r["neighborhood_success"] for r in retention]))
        if retention
        else None,
        "num_never_worked": sum(1 for r in retention if not r["worked_when_made"]),
        "num_broken_later": sum(
            1 for r in retention if r["worked_when_made"] and r["efficacy_success"] < 1.0
        ),
        "edits": retention,
        "unedited_knowledge": _knowledge_accuracy(model, tok, unedited_records),
        "custom_questions": _knowledge_accuracy(model, tok, custom_records),
        "generation_entropy": _generation_entropy(model, tok, gen_records, gen_seed),
    }
    point.update(compute_weight_change_metrics(model, orig_weights))
    point["eval_time_sec"] = time.time() - t0
    return point


def _save_json_atomic(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)


def run_sequential_experiment(
    model,
    tok,
    hparams,
    edit_records: List[Dict],
    unedited_records: List[Dict],
    custom_records: List[Dict],
    output_path: Path,
    num_edits: int = 100,
    order_seed: int = 0,
    eval_points: Sequence[int] = DEFAULT_EVAL_POINTS,
    config: EditConfig = ROME_BASELINE,
    mode: str = "sequential",
    gen_subset_size: int = 10,
    gen_seed: int = 1234,
    checkpoint_every: int = 5,
    resume: bool = True,
    verbose: bool = True,
) -> Dict:
    """
    Run one method x one edit order. The model is restored to the original
    weights at the end, so several runs can share one loaded model.
    """
    assert mode in ("sequential", "independent"), mode
    output_path = Path(output_path)
    ckpt_path = output_path.with_suffix(".ckpt.pt")

    order = edit_order(edit_records, num_edits, order_seed)
    eval_points = sorted({p for p in eval_points if p <= num_edits} | {0, num_edits})
    gen_records = unedited_records[:gen_subset_size]

    orig_weights = get_edit_weight_snapshot(model, hparams)
    state = EditState()
    payload = {
        "experiment": f"{mode}_editing",
        "model": "gpt2-xl",
        "method": config.to_dict(),
        "mode": mode,
        "order_seed": order_seed,
        "num_edits": num_edits,
        "eval_points": eval_points,
        "edit_case_ids": [r["case_id"] for r in order],
        "unedited_case_ids": [r["case_id"] for r in unedited_records],
        "gen_case_ids": [r["case_id"] for r in gen_records],
        "per_edit": [],
        "evaluations": [],
        "completed": False,
        "total_time_sec": 0.0,
    }

    # Resume: reload logs, edited weights and edit state from the last checkpoint
    if resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        same_run = (
            prev.get("edit_case_ids") == payload["edit_case_ids"]
            and prev.get("method") == payload["method"]
            and prev.get("mode") == mode
            and prev.get("eval_points") == payload["eval_points"]
            and prev.get("unedited_case_ids") == payload["unedited_case_ids"]
        )
        if not same_run:
            raise ValueError(
                f"{output_path} holds a different run (method/order/mode). "
                "Use another output path or delete the file."
            )
        if prev.get("completed"):
            print(f"[Skip] {output_path.name} is already complete.")
            return prev
        if mode == "independent" or ckpt_path.exists():
            payload = prev
            if mode == "sequential":
                device = "cuda" if torch.cuda.is_available() else "cpu"
                ckpt = torch.load(ckpt_path, map_location=device)
                n = ckpt["num_applied"]
                # The JSON is written before the weights, so it can only be ahead: cut it back
                assert n <= len(payload["per_edit"]), "checkpoint is ahead of the JSON log"
                payload["per_edit"] = payload["per_edit"][:n]
                payload["evaluations"] = [e for e in payload["evaluations"] if e["step"] <= n]
                restore_weights(model, ckpt["weights"])
                state.load_state_dict(ckpt["state"], device=device)
            print(f"[Resume] {output_path.name}: {len(payload['per_edit'])}/{num_edits} edits done")

    done = len(payload["per_edit"])
    applied = order[:done] if mode == "sequential" else []
    t_start = time.time() - payload["total_time_sec"]

    def checkpoint():
        payload["total_time_sec"] = time.time() - t_start
        _save_json_atomic(output_path, payload)
        if mode == "sequential":
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save(
                {
                    "num_applied": len(payload["per_edit"]),
                    "weights": {k: v.detach().cpu() for k, v in get_edit_weight_snapshot(model, hparams).items()},
                    "state": state.state_dict(),
                },
                tmp,
            )
            os.replace(tmp, ckpt_path)

    if done == 0 and 0 in eval_points and mode == "sequential":
        payload["evaluations"].append(
            _evaluation_point(model, tok, 0, [], [], unedited_records, custom_records, gen_records, gen_seed, orig_weights)
        )

    for step in range(done + 1, num_edits + 1):
        rec = order[step - 1]
        req = rec["requested_rewrite"]
        before = get_edit_weight_snapshot(model, hparams) if mode == "sequential" else orig_weights

        diag = edit(model, tok, req, hparams, config, state if mode == "sequential" else None)
        immediate = _short(evaluate_record_probabilities(model, tok, rec))
        dist = compute_weight_change_metrics(model, orig_weights)
        entry = {
            "step": step,
            "case_id": rec["case_id"],
            "subject": req["subject"],
            "relation_id": req["relation_id"],
            "prompt": req["prompt"].format(req["subject"]),
            "target_true": req["target_true"]["str"],
            "target_new": req["target_new"]["str"],
            "immediate": immediate,
            "diagnostics": diag,
            "this_edit_norm": compute_weight_change_metrics(model, before)["delta_frobenius_norm"],
            "total_distance": dist["delta_frobenius_norm"],
            "total_relative_distance": dist["relative_weight_change"],
        }
        del before
        payload["per_edit"].append(entry)

        if mode == "sequential":
            applied.append(rec)
            if step in eval_points:
                point = _evaluation_point(
                    model, tok, step, applied, payload["per_edit"], unedited_records,
                    custom_records, gen_records, gen_seed, orig_weights,
                )
                payload["evaluations"].append(point)
                if verbose:
                    ret = point["retention_rate"]
                    print(
                        f"  [eval t={step:3d}] retention={'n/a' if ret is None else f'{ret:.3f}'} "
                        f"unedited_acc={point['unedited_knowledge']['accuracy']:.3f} "
                        f"custom_acc={point['custom_questions']['accuracy']:.3f} "
                        f"entropy={point['generation_entropy']['mean']:.3f} "
                        f"||W-W0||={point['delta_frobenius_norm']:.1f} "
                        f"({point['eval_time_sec']:.0f}s)",
                        flush=True,
                    )
        else:
            restore_weights(model, orig_weights)

        release_cuda_memory()
        if verbose:
            mem = get_cuda_memory_stats_gb()
            print(
                f"[{config.name} | {mode} | seed {order_seed}] {step:3d}/{num_edits} "
                f"case {rec['case_id']:5d} Eff={immediate['efficacy_success']:.0f} "
                f"Para={immediate['paraphrase_success']:.2f} "
                f"||dW||={entry['this_edit_norm']:.2f} total={entry['total_distance']:.1f} "
                f"denom={diag['denominator']:.3g} {diag['edit_time_sec']:.1f}s "
                f"VRAM={mem['reserved_gb']:.1f}GB",
                flush=True,
            )

        if step % checkpoint_every == 0 or step in eval_points:
            checkpoint()

    payload["completed"] = True
    payload["total_time_sec"] = time.time() - t_start
    _save_json_atomic(output_path, payload)
    if ckpt_path.exists():
        ckpt_path.unlink()
    restore_weights(model, orig_weights)
    release_cuda_memory()
    return payload


def result_path(results_dir, method_name: str, order_seed: int, num_edits: int,
                mode: str = "sequential", tag: str = "") -> Path:
    """
    One file name scheme for every notebook, so a run made in one notebook
    (e.g. the ROME baseline in notebook 2) is found and reused by the others.
    """
    prefix = "sequential" if mode == "sequential" else "independent"
    safe = method_name.replace("+", "_")
    return Path(results_dir) / f"{prefix}{tag}_{safe}_T{num_edits}_order{order_seed}.json"


def load_if_complete(path) -> Optional[Dict]:
    """The run's results if the file exists and the run finished, else None."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        run = json.load(f)
    return run if run.get("completed") else None


def load_runs(paths: Sequence[Path]) -> List[Dict]:
    runs = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs
