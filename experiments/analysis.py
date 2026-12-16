"""
Tables and figures for the report, built only from the JSON files in `results/`
(so they can be redrawn without rerunning any experiment).
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ROME Table 4, GPT-2 XL, 7,500 unfiltered CounterFact records (ROME §3.4).
PAPER_TABLE4 = {
    "ROME (paper, Table 4)": {"Efficacy": 100.0, "Paraphrase": 96.4, "Neighborhood": 75.4, "Score": 89.2, "Entropy": 6.22},
    "GPT-2 XL unedited (paper, Table 4)": {"Neighborhood": 78.1},
}


def load_json(path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- single editing


def single_edit_table(named_payloads: Dict[str, Dict], include_paper: bool = True) -> pd.DataFrame:
    """Summary rows (pre = unedited, post = ROME) for each single-edit results file."""
    rows = {}
    for label, payload in named_payloads.items():
        for stage, stage_label in [("pre", "unedited"), ("post", "ROME")]:
            s = payload["summary"][stage]
            row = {
                "Efficacy": s["efficacy_success"]["mean_pct"],
                "Paraphrase": s["paraphrase_success"]["mean_pct"],
                "Neighborhood": s["neighborhood_success"]["mean_pct"],
                "Score": s["overall_score"]["mean_pct"],
                "Neigh. ±95% CI": s["neighborhood_success"]["ci95_pct"],
                "N": s["num_cases"],
            }
            if "ngram_entropy" in s:
                row["Entropy"] = s["ngram_entropy"]["mean"]
            if stage == "post" and "delta_frobenius_norm" in s:
                row["||ΔW|| mean"] = s["delta_frobenius_norm"]["mean"]
                row["||ΔW|| max"] = s["delta_frobenius_norm"]["max"]
            rows[f"{label} — {stage_label}"] = row
    if include_paper:
        rows.update(PAPER_TABLE4)
    return pd.DataFrame.from_dict(rows, orient="index")


def single_edit_cases(payload: Dict) -> pd.DataFrame:
    """One row per edited fact."""
    rows = []
    for c in payload["cases"]:
        row = {
            "case_id": c["case_id"],
            "subject": c["subject"],
            "relation_id": c["relation_id"],
            "prompt": c["prompt"],
            "target_true": c["target_true"],
            "target_new": c["target_new"],
            "p_new_pre": c["pre"]["prob_target_new"],
            "p_true_pre": c["pre"]["prob_target_true"],
            "p_new_post": c["post"]["prob_target_new"],
            "p_true_post": c["post"]["prob_target_true"],
            "efficacy": c["post"]["efficacy_success"],
            "paraphrase": c["post"]["paraphrase_success"],
            "neighborhood_pre": c["pre"]["neighborhood_success"],
            "neighborhood_post": c["post"]["neighborhood_success"],
            "update_norm": c["delta_frobenius_norm"],
            "subject_num_words": len(c["subject"].split()),
        }
        if "ngram_entropy" in c["post"]:
            row["entropy_pre"] = c["pre"]["ngram_entropy"]
            row["entropy_post"] = c["post"]["ngram_entropy"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df["neighborhood_drop"] = df["neighborhood_pre"] - df["neighborhood_post"]
    return df


def failure_breakdown(cases: pd.DataFrame, by: str = "relation_id", min_count: int = 3) -> pd.DataFrame:
    """Average outcome per group (e.g. relation type), worst paraphrase first."""
    g = cases.groupby(by).agg(
        n=("case_id", "count"),
        efficacy=("efficacy", "mean"),
        paraphrase=("paraphrase", "mean"),
        neighborhood_drop=("neighborhood_drop", "mean"),
        median_update_norm=("update_norm", "median"),
    )
    return g[g["n"] >= min_count].sort_values("paraphrase")


def plot_single_edit_overview(cases: pd.DataFrame, title: str = "", save_path: Optional[Path] = None):
    """(a) update-norm distribution, (b) update norm vs neighborhood drop, (c) paraphrase outcome."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    ax.hist(np.log10(cases["update_norm"]), bins=30, color="#4C72B0")
    ax.set_xlabel("log10 ||ΔW||_F")
    ax.set_ylabel("number of edits")
    ax.set_title("Size of each single edit")

    ax = axes[1]
    ax.scatter(cases["update_norm"], cases["neighborhood_drop"], s=14, alpha=0.7, color="#4C72B0")
    ax.set_xscale("log")
    ax.set_xlabel("||ΔW||_F (log)")
    ax.set_ylabel("neighborhood score drop (pre − post)")
    ax.set_title("Bigger edits vs damage to other facts")
    for _, r in cases.nlargest(3, "update_norm").iterrows():
        ax.annotate(r["subject"], (r["update_norm"], r["neighborhood_drop"]), fontsize=8)

    ax = axes[2]
    counts = cases["paraphrase"].round(2).value_counts().sort_index()
    ax.bar([str(x) for x in counts.index], counts.values, color="#55A868")
    ax.set_xlabel("paraphrase score of the edit")
    ax.set_ylabel("number of edits")
    ax.set_title("Does the edit hold when reworded?")
    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# ------------------------------------------------------------ sequential editing


def run_label(run: Dict) -> str:
    return run["method"]["name"]


def curves(runs: List[Dict]) -> pd.DataFrame:
    """Long table: one row per (method, order seed, evaluation point)."""
    rows = []
    for run in runs:
        for e in run["evaluations"]:
            rows.append(
                {
                    "method": run_label(run),
                    "seed": run["order_seed"],
                    "step": e["step"],
                    "retention_rate": e["retention_rate"],
                    "retention_paraphrase": e["retention_paraphrase"],
                    "edited_efficacy": e["edited_efficacy"],
                    "edited_neighborhood": e["edited_neighborhood"],
                    "unedited_accuracy": e["unedited_knowledge"]["accuracy"],
                    "custom_accuracy": e["custom_questions"]["accuracy"],
                    "generation_entropy": e["generation_entropy"]["mean"],
                    "weight_distance": e["delta_frobenius_norm"],
                    "never_worked": e["num_never_worked"],
                    "broken_later": e["num_broken_later"],
                }
            )
    return pd.DataFrame(rows)


def per_edit(runs: List[Dict]) -> pd.DataFrame:
    """Long table: one row per (method, order seed, edit)."""
    rows = []
    for run in runs:
        for p in run["per_edit"]:
            rows.append(
                {
                    "method": run_label(run),
                    "mode": run["mode"],
                    "seed": run["order_seed"],
                    "step": p["step"],
                    "case_id": p["case_id"],
                    "subject": p["subject"],
                    "relation_id": p["relation_id"],
                    "efficacy": p["immediate"]["efficacy_success"],
                    "paraphrase": p["immediate"]["paraphrase_success"],
                    "neighborhood": p["immediate"]["neighborhood_success"],
                    "this_edit_norm": p["this_edit_norm"],
                    "total_distance": p["total_distance"],
                    "denominator": p["diagnostics"]["denominator"],
                    "key_cosine": p["diagnostics"]["prompt_vs_avg_key_cosine"],
                    "scaled_down": p["diagnostics"]["scaled_down"],
                    "edit_time_sec": p["diagnostics"]["edit_time_sec"],
                }
            )
    return pd.DataFrame(rows)


CURVE_METRICS = [
    ("retention_rate", "Retention of earlier edits"),
    ("unedited_accuracy", "Unedited-knowledge accuracy"),
    ("custom_accuracy", "Custom-question accuracy"),
    ("generation_entropy", "Generation entropy"),
]


def plot_curves(
    df: pd.DataFrame,
    metrics=CURVE_METRICS,
    save_path: Optional[Path] = None,
    title: str = "",
):
    """Mean ± std over edit orders, one line per method."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (col, label) in zip(axes, metrics):
        for method, g in df.groupby("method", sort=False):
            s = g.groupby("step")[col].agg(["mean", "std"]).dropna(subset=["mean"])
            ax.plot(s.index, s["mean"], marker="o", ms=3, label=method)
            ax.fill_between(s.index, s["mean"] - s["std"].fillna(0), s["mean"] + s["std"].fillna(0), alpha=0.2)
        ax.set_xlabel("number of edits")
        ax.set_title(label)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_weight_change(runs: List[Dict], save_path: Optional[Path] = None):
    """(a) size of each edit, (b) total distance from the original weights."""
    df = per_edit(runs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for (method, seed), g in df.groupby(["method", "seed"], sort=False):
        axes[0].plot(g["step"], g["this_edit_norm"], lw=1, alpha=0.8, label=f"{method} / order {seed}")
        axes[1].plot(g["step"], g["total_distance"], lw=1.2, alpha=0.8, label=f"{method} / order {seed}")
    axes[0].set_yscale("log")
    axes[0].set_title("Size of each edit ||ΔW_t||_F")
    axes[1].set_yscale("log")
    axes[1].set_title("Total change ||W_t − W_0||_F")
    for ax in axes:
        ax.set_xlabel("edit number")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def retention_matrix(run: Dict, value: str = "margin") -> pd.DataFrame:
    """
    Rows: edits in the order they were made. Columns: evaluation points.
    value="success": 1/0 whether the new answer still wins on the edited sentence.
    value="margin":  P(new) − P(true) on the edited sentence.
    NaN where the edit had not been made yet.
    """
    steps = [e["step"] for e in run["evaluations"] if e["step"] > 0]
    order = [p["case_id"] for p in run["per_edit"]]
    mat = pd.DataFrame(np.nan, index=order, columns=steps)
    for e in run["evaluations"]:
        for r in e["edits"]:
            v = r["efficacy_success"] if value == "success" else r["prob_target_new"] - r["prob_target_true"]
            mat.loc[r["case_id"], e["step"]] = v
    return mat


def plot_retention_heatmap(run: Dict, save_path: Optional[Path] = None):
    mat = retention_matrix(run, "margin")
    fig, ax = plt.subplots(figsize=(6, 8))
    im = ax.imshow(mat.values, aspect="auto", cmap="RdBu", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns)
    ax.set_xlabel("evaluated after this many edits")
    ax.set_ylabel("edit number (order made)")
    ax.set_title(f"{run_label(run)}, order {run['order_seed']}\nP(new) − P(true) on each edited fact")
    fig.colorbar(im, ax=ax, label="blue: edit holds, red: original answer wins")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def broken_later_examples(run: Dict, k: int = 5) -> pd.DataFrame:
    """Edits that worked right after they were made but fail at the last evaluation point."""
    info = {p["case_id"]: p for p in run["per_edit"]}
    first_fail = {}
    for e in run["evaluations"]:
        for r in e["edits"]:
            if r["worked_when_made"] and r["efficacy_success"] < 1 and r["case_id"] not in first_fail:
                first_fail[r["case_id"]] = e["step"]
    last = {r["case_id"]: r for r in run["evaluations"][-1]["edits"]}
    rows = []
    for cid, step in first_fail.items():
        if last[cid]["efficacy_success"] >= 1:
            continue  # recovered later
        p = info[cid]
        rows.append(
            {
                "made_at_edit": p["step"],
                "first_failed_at": step,
                "prompt": p["prompt"],
                "target_true": p["target_true"],
                "target_new": p["target_new"],
                "p_new_right_after": p["immediate"]["prob_target_new"],
                "p_new_at_end": last[cid]["prob_target_new"],
                "p_true_at_end": last[cid]["prob_target_true"],
            }
        )
    return pd.DataFrame(rows).sort_values("made_at_edit").head(k) if rows else pd.DataFrame()


def independent_vs_sequential(independent: pd.DataFrame, runs: List[Dict]) -> pd.DataFrame:
    """
    Same facts, two modes. `independent` is `single_edit_cases(...)` or `per_edit(...)`
    of an independent-mode run. For sequential runs, 'right after' is the score of an
    edit when it was made, 'at end' is its score after all edits.
    """
    ind = independent.set_index("case_id")
    rows = []
    for run in runs:
        last = {r["case_id"]: r for r in run["evaluations"][-1]["edits"]}
        ids = [p["case_id"] for p in run["per_edit"] if p["case_id"] in ind.index]
        if not ids:
            continue
        seq_now = {p["case_id"]: p["immediate"] for p in run["per_edit"]}
        rows.append(
            {
                "method": run_label(run),
                "seed": run["order_seed"],
                "n_shared": len(ids),
                "eff_independent": ind.loc[ids, "efficacy"].mean(),
                "eff_seq_right_after": np.mean([seq_now[i]["efficacy_success"] for i in ids]),
                "eff_seq_at_end": np.mean([last[i]["efficacy_success"] for i in ids]),
                "para_independent": ind.loc[ids, "paraphrase"].mean(),
                "para_seq_right_after": np.mean([seq_now[i]["paraphrase_success"] for i in ids]),
                "para_seq_at_end": np.mean([last[i]["paraphrase_success"] for i in ids]),
            }
        )
    return pd.DataFrame(rows)


def method_table(runs: List[Dict], step: Optional[int] = None) -> pd.DataFrame:
    """Gain and cost of each method at one evaluation point (default: the last), mean ± std over orders."""
    c = curves(runs)
    pe = per_edit(runs)
    if step is None:
        step = int(c["step"].max())
    at = c[c["step"] == step]
    agg = at.groupby("method", sort=False).agg(
        retention=("retention_rate", "mean"),
        retention_std=("retention_rate", "std"),
        unedited_acc=("unedited_accuracy", "mean"),
        unedited_acc_std=("unedited_accuracy", "std"),
        custom_acc=("custom_accuracy", "mean"),
        entropy=("generation_entropy", "mean"),
        weight_distance=("weight_distance", "mean"),
        broken_later=("broken_later", "mean"),
    )
    agg2 = pe.groupby("method", sort=False).agg(
        efficacy_right_after=("efficacy", "mean"),
        paraphrase_right_after=("paraphrase", "mean"),
        max_edit_norm=("this_edit_norm", "max"),
        sec_per_edit=("edit_time_sec", "mean"),
    )
    out = agg.join(agg2)
    out.insert(0, "after_edits", step)
    return out


def single_edit_cost(independent_run: Dict, a1_payload: Optional[Dict]) -> pd.DataFrame:
    """
    Single-editing quality of a method (independent mode) next to original ROME
    on exactly the same facts (notebook 1, run A1).
    """
    pe = per_edit([independent_run])
    rows = {}
    if a1_payload is not None:
        a1 = single_edit_cases(a1_payload).set_index("case_id")
        shared = [c for c in pe["case_id"] if c in a1.index]
        pe = pe[pe["case_id"].isin(shared)]
        base = a1.loc[shared]
        times = {c["case_id"]: c["edit_time_sec"] for c in a1_payload["cases"]}
        rows["ROME (notebook 1, A1)"] = {
            "n": len(shared),
            "efficacy": base["efficacy"].mean(),
            "paraphrase": base["paraphrase"].mean(),
            "neighborhood": base["neighborhood_post"].mean(),
            "mean_edit_norm": base["update_norm"].mean(),
            "max_edit_norm": base["update_norm"].max(),
            "sec_per_edit": float(np.mean([times[c] for c in shared])) if shared else np.nan,
        }
    rows[run_label(independent_run)] = {
        "n": len(pe),
        "efficacy": pe["efficacy"].mean(),
        "paraphrase": pe["paraphrase"].mean(),
        "neighborhood": pe["neighborhood"].mean(),
        "mean_edit_norm": pe["this_edit_norm"].mean(),
        "max_edit_norm": pe["this_edit_norm"].max(),
        "sec_per_edit": pe["edit_time_sec"].mean(),
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def find_runs(results_dir, num_edits: int) -> List[Dict]:
    """All finished sequential test-set runs with `num_edits` edits (tuning, similar-subject and random-400 runs excluded)."""
    runs = []
    for p in sorted(Path(results_dir).glob(f"sequential_*_T{num_edits}_order*.json")):
        if "_tuning" in p.name or p.name.startswith(("sequential_similar_", "sequential_random_")):
            continue
        run = load_json(p)
        if run.get("completed"):
            runs.append(run)
    return runs


def plot_denominators(runs: List[Dict], save_path: Optional[Path] = None):
    """Update denominator and key agreement vs edit size (explains very large edits)."""
    pe = per_edit(runs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method, g in pe.groupby("method", sort=False):
        axes[0].scatter(np.abs(g["denominator"]), g["this_edit_norm"], s=10, alpha=0.6, label=method)
        axes[1].scatter(g["key_cosine"], g["this_edit_norm"], s=10, alpha=0.6, label=method)
    for ax, xl in zip(axes, ["|denominator| of the update", "cos(key of edited sentence, averaged key)"]):
        ax.set_xlabel(xl)
        ax.set_ylabel("||ΔW_t||_F")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].set_xscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def paired_final_outcomes(runs: List[Dict], method_a: str, method_b: str, key: str = "edits") -> pd.DataFrame:
    """
    Per order seed, compare two methods item by item at the last evaluation point:
    edits still working (key="edits"), or never-edited facts still answered correctly
    (key="unedited_knowledge" / "custom_questions"). `b_better` / `a_better` count the
    discordant items; `p` is the exact two-sided McNemar test on them.
    """
    from math import comb

    def outcome(run):
        e = run["evaluations"][-1]
        if key == "edits":
            return {x["case_id"]: bool(x["efficacy_success"] >= 1) for x in e["edits"]}
        return {x["case_id"]: bool(x["correct"]) for x in e[key]["per_record"]}

    by = {(r["method"]["name"], r["order_seed"]): r for r in runs}
    rows = []
    for seed in sorted({s for (_, s) in by}):
        if (method_a, seed) not in by or (method_b, seed) not in by:
            continue
        a, b = outcome(by[(method_a, seed)]), outcome(by[(method_b, seed)])
        ids = sorted(a.keys() & b.keys())
        b_better = sum(b[i] and not a[i] for i in ids)
        a_better = sum(a[i] and not b[i] for i in ids)
        n, k = b_better + a_better, min(b_better, a_better)
        p = min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
        rows.append({"seed": seed, "n": len(ids), f"{method_a}_ok": sum(a[i] for i in ids),
                     f"{method_b}_ok": sum(b[i] for i in ids), "b_better": b_better, "a_better": a_better, "p": p})
    return pd.DataFrame(rows)


def find_tagged_runs(results_dir, tag: str, num_edits: int) -> List[Dict]:
    """Finished sequential runs of one edit set, e.g. tag="_similar" (notebook 4) or "_random" (notebook 5)."""
    runs = []
    for p in sorted(Path(results_dir).glob(f"sequential{tag}_*_T{num_edits}_order*.json")):
        run = load_json(p)
        if run.get("completed"):
            runs.append(run)
    return runs


EDIT_SET_COLS = ["retention_rate", "broken_later", "custom_accuracy", "unedited_accuracy",
                 "edited_neighborhood", "generation_entropy", "weight_distance"]


def compare_edit_sets(named_runs: Dict[str, List[Dict]], steps: Optional[List[int]] = None,
                      cols: List[str] = EDIT_SET_COLS) -> pd.DataFrame:
    """
    Methods across edit sets: rows (step, method), columns (metric, edit set); mean over edit orders.
    `steps=None` takes each set's last evaluation point (rows then show step "end").
    """
    parts = {}
    for label, runs in named_runs.items():
        if not runs:
            continue
        c = curves(runs)
        if steps is None:
            c = c[c["step"] == c["step"].max()].assign(step="end")
        else:
            c = c[c["step"].isin(steps)]
        parts[label] = c.groupby(["step", "method"], sort=False)[cols].mean()
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, axis=1, names=["edit_set"]).swaplevel(0, 1, axis=1)[cols]


def plot_edit_sets(named_runs: Dict[str, List[Dict]], metrics, save_path: Optional[Path] = None):
    """One panel per metric; colour = method, line style = edit set (mean over edit orders)."""
    styles = ["-", "--", ":", "-."]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.7 * len(metrics), 3.8))
    axes = np.atleast_1d(axes)
    methods = list(dict.fromkeys(run_label(r) for runs in named_runs.values() for r in runs))
    for ax, (col, label) in zip(axes, metrics):
        for (set_label, runs), ls in zip(named_runs.items(), styles):
            if not runs:
                continue
            c = curves(runs)
            for method, g in c.groupby("method", sort=False):
                s = g.groupby("step")[col].mean().dropna()
                ax.plot(s.index, s.values, ls, marker="o", ms=3, color=f"C{methods.index(method)}",
                        label=f"{method} ({set_label})")
        ax.set_title(label)
        ax.set_xlabel("number of edits")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def protection_gain(named_runs: Dict[str, List[Dict]], base: str, protected: str) -> pd.DataFrame:
    """
    Per edit set and order: what protection changes at the end, paired with `base` on the same edit order.
    Retention / broken-later / weight-distance differences, plus the per-edit McNemar counts of
    `paired_final_outcomes` (`b_better`: edits only the protected method still gets right).
    """
    rows = []
    for label, runs in named_runs.items():
        if not runs:
            continue
        end = curves(runs).sort_values("step").groupby(["method", "seed"]).last()
        for _, p in paired_final_outcomes(runs, base, protected, key="edits").iterrows():
            a, b = end.loc[(base, p["seed"])], end.loc[(protected, p["seed"])]
            rows.append({"edit_set": label, "seed": int(p["seed"]), "edits": int(p["n"]),
                         "retention_diff": b["retention_rate"] - a["retention_rate"],
                         "broken_later_diff": b["broken_later"] - a["broken_later"],
                         "weight_distance_ratio": b["weight_distance"] / a["weight_distance"],
                         "b_better": int(p["b_better"]), "a_better": int(p["a_better"]), "p": p["p"]})
    return pd.DataFrame(rows).set_index(["edit_set", "seed"]) if rows else pd.DataFrame()


def sibling_breakdown(named_runs: Dict[str, List[Dict]], similar_set: Dict) -> pd.DataFrame:
    """
    Accuracy on notebook 4's held-out siblings at the end, split by whether the sibling's own CounterFact
    target is also a target of its group's edits ("shared target": failure there is leakage of those edits).
    """
    targets = {}
    for r in similar_set["edit"]:
        targets.setdefault(r["similar_group"], set()).add(r["requested_rewrite"]["target_new"]["str"])
    shared = {r["case_id"]: r["requested_rewrite"]["target_new"]["str"] in targets[r["similar_group"]]
              for r in similar_set["siblings"]}
    rows = []
    for label, runs in named_runs.items():
        for run in runs:
            for x in run["evaluations"][-1]["custom_questions"]["per_record"]:
                if x["case_id"] in shared:
                    rows.append({"edit_set": label, "method": run_label(run), "seed": run["order_seed"],
                                 "siblings": "shared target" if shared[x["case_id"]] else "other target",
                                 "correct": x["correct"]})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    acc = df.pivot_table(index="method", columns=["edit_set", "siblings"], values="correct", aggfunc="mean", sort=False)
    n = {"shared target": sum(shared.values()), "other target": len(shared) - sum(shared.values())}
    acc.columns = pd.MultiIndex.from_tuples([(s, f"{t} (n={n[t]})") for s, t in acc.columns])
    return acc
