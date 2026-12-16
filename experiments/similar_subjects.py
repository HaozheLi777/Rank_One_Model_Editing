"""
Similar-subject edit set: a stress test for "protect earlier edits".

Edit j changes the output for an earlier key k_i by ΔW_j k_i ∝ k_jᵀ C⁻¹ k_i, so edits
only interfere when their keys are close in the C⁻¹ metric, which random facts rarely
are. This set makes them close on purpose:

  1. Group CounterFact facts by relation + first or last subject word ("P30: … Glacier").
  2. Keep facts GPT-2 XL knows (same filter as the main data splits).
  3. Rank groups by the mean pairwise C⁻¹-cosine of the averaged keys (the key ROME uses)
     of their most similar members; keep the most similar groups.
  4. Per group, edit `group_size` facts and hold out `siblings` facts that are never
     edited, to measure whether edits leak onto similar subjects.
"""

import contextlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import torch

from editing import _averaged_key
from evaluation import ROME_DIR, check_fact_preference, setup_rome_environment

STOPWORDS = {"the", "of", "and", "in", "for", "a", "an", "de", "la", "le", "von", "van",
             "der", "des", "du", "di", "da", "del", "el", "al", "on", "at", "to"}


def subject_words(subject: str) -> List[str]:
    return [w for w in re.findall(r"[\w'\-\.]+", subject) if w.lower() not in STOPWORDS and len(w) >= 3]


def lexical_groups(records: List[Dict], exclude: set, min_size: int) -> Dict[str, List[int]]:
    """
    Record indices grouped by "relation: first word …" and "relation: … last word"; a record
    in two groups goes to the larger one. Skips repeated, excluded and one-word subjects, and
    facts whose answer is in the subject ("Toyota Camry" -> Toyota).
    """
    count = Counter(r["requested_rewrite"]["subject"] for r in records)
    cand = defaultdict(list)
    for i, r in enumerate(records):
        rw = r["requested_rewrite"]
        s = rw["subject"]
        words = subject_words(s)
        if (count[s] > 1 or s in exclude or len(s.split()) < 2 or not words or "{" in s
                or rw["target_true"]["str"].lower() in s.lower()):
            continue
        cand[f"{rw['relation_id']}: {words[0]} …"].append(i)
        cand[f"{rw['relation_id']}: … {words[-1]}"].append(i)
    owner = {}
    for label in sorted(cand, key=lambda k: (-len(cand[k]), k)):
        for i in cand[label]:
            owner.setdefault(i, label)
    groups = defaultdict(list)
    for i, label in owner.items():
        groups[label].append(i)
    return {k: sorted(v) for k, v in sorted(groups.items()) if len(v) >= min_size}


def compute_keys(model, tok, hparams, records: List[Dict]) -> torch.Tensor:
    """Averaged key at the edited layer for each record, [n, d]."""
    setup_rome_environment()
    from rome.rome_main import get_context_templates

    layer = hparams.layers[0]
    with contextlib.redirect_stdout(io.StringIO()):
        templates = get_context_templates(model, tok, hparams.context_template_length_params)
    with torch.no_grad():
        return torch.stack([_averaged_key(model, tok, r["requested_rewrite"], hparams, layer, templates)
                            for r in records])


def inverse_covariance(model, tok, hparams) -> torch.Tensor:
    """ROME's C⁻¹ of the edited layer (cached by ROME)."""
    setup_rome_environment()
    from rome.compute_u import get_inv_cov

    with contextlib.redirect_stdout(io.StringIO()):
        return get_inv_cov(model, tok, hparams.rewrite_module_tmp.format(hparams.layers[0]),
                           hparams.mom2_dataset, hparams.mom2_n_samples, hparams.mom2_dtype)


def cinv_cosine(keys: torch.Tensor, inv_cov: torch.Tensor) -> np.ndarray:
    """Pairwise k_iᵀC⁻¹k_j / sqrt(k_iᵀC⁻¹k_i · k_jᵀC⁻¹k_j)."""
    keys = keys.to(inv_cov)
    g = keys @ inv_cov @ keys.T
    d = g.diagonal().clamp_min(1e-12).sqrt()
    return (g / d[:, None] / d[None, :]).cpu().numpy()


def mean_offdiag(sim: np.ndarray) -> float:
    n = len(sim)
    return float((sim.sum() - np.trace(sim)) / (n * (n - 1)))


def _most_similar_subset(sim: np.ndarray, k: int) -> List[int]:
    """Greedy: start from the most similar pair, add the member closest on average to the chosen ones."""
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    chosen = list(map(int, np.unravel_index(np.argmax(s), s.shape)))
    while len(chosen) < k:
        rest = [x for x in range(len(s)) if x not in chosen]
        chosen.append(max(rest, key=lambda x: s[x, chosen].mean()))
    return chosen


def build_similar_subject_set(
    model, tok, hparams, path: Path, exclude_subjects: Iterable[str] = (), n_edit: int = 400,
    group_size: int = 6, siblings: int = 1, max_checked_per_group: int = 24,
    max_per_relation: int = 48, seed: int = 42,
) -> Dict:
    """
    Build the set (or load it if `path` exists) and save it as one JSON file:
    {"edit": [...], "siblings": [...], "groups": [...]}. Every record carries its
    group label in "similar_group".
    """
    path = Path(path)
    if path.exists():
        print(f"Using saved similar-subject set {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    print("Building the similar-subject set (known filter + keys, ~10-20 min) ...")
    records = json.loads((ROME_DIR / "data" / "counterfact.json").read_text(encoding="utf-8"))
    need = group_size + siblings
    groups = lexical_groups(records, set(exclude_subjects), need)
    rng = random.Random(seed)
    inv_cov = inverse_covariance(model, tok, hparams)

    # Known facts per group (at most max_checked_per_group), then the most similar `need` of them
    scored = []
    for n, (label, idx) in enumerate(groups.items(), 1):
        rng.shuffle(idx)
        known = [i for i in idx[:max_checked_per_group]
                 if check_fact_preference(model, tok, records[i])["prefers_true"]]
        if len(known) >= need:
            sim = cinv_cosine(compute_keys(model, tok, hparams, [records[i] for i in known]), inv_cov)
            chosen = _most_similar_subset(sim, need)
            scored.append({"label": label, "relation_id": label.split(":")[0],
                           "cinv_cosine": mean_offdiag(sim[np.ix_(chosen, chosen)]),
                           "members": [known[c] for c in chosen]})
        if n % 50 == 0:
            print(f"  {n}/{len(groups)} groups", flush=True)

    # Most similar groups first, at most max_per_relation edited facts per relation
    edit, held_out, used = [], [], []
    per_relation = Counter()
    for g in sorted(scored, key=lambda g: -g["cinv_cosine"]):
        if len(edit) >= n_edit:
            break
        if per_relation[g["relation_id"]] + group_size > max_per_relation:
            continue
        members = g["members"]
        rng.shuffle(members)
        sib, ed = members[:siblings], members[siblings:siblings + min(group_size, n_edit - len(edit))]
        per_relation[g["relation_id"]] += len(ed)
        held_out += sib
        edit += ed
        used.append({"label": g["label"], "cinv_cosine": g["cinv_cosine"],
                     "edit": [records[i]["requested_rewrite"]["subject"] for i in ed],
                     "siblings": [records[i]["requested_rewrite"]["subject"] for i in sib]})
    if len(edit) < n_edit:
        raise RuntimeError(f"Only {len(edit)} facts found: lower group_size or raise max_per_relation.")

    group_of = {i: g["label"] for g in scored for i in g["members"]}
    out = {"edit": [], "siblings": [], "groups": used}
    for key, idx in (("edit", edit), ("siblings", held_out)):
        for i in idx:
            out[key].append({**json.loads(json.dumps(records[i])), "similar_group": group_of[i]})

    _drop_cross_edit_neighbors(out["edit"])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Saved {len(out['edit'])} edit facts in {len(used)} groups and {len(out['siblings'])} siblings to {path}")
    return out


def _drop_cross_edit_neighbors(records: List[Dict]) -> None:
    """Neighborhood prompts naming another edited subject would count a deliberate edit as a side effect."""
    edited = [r["requested_rewrite"]["subject"] for r in records]
    for r in records:
        own = r["requested_rewrite"]["subject"]
        keep = [p for p in r["neighborhood_prompts"] if not any(s in p for s in edited if s != own)]
        r["neighborhood_prompts"] = keep or r["neighborhood_prompts"]


def build_random_set(
    model, tok, hparams, path: Path, exclude_subjects: Iterable[str] = (), n_edit: int = 400, seed: int = 42,
) -> Dict:
    """
    Control for the similar-subject set: `n_edit` random CounterFact facts that GPT-2 XL knows,
    with unique subjects, none in `exclude_subjects`. Saved (or loaded if `path` exists) as
    {"edit": [...]} in the same format as `build_similar_subject_set`.
    """
    path = Path(path)
    if path.exists():
        print(f"Using saved random set {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    print(f"Building the random set ({n_edit} known facts, a few minutes) ...")
    records = json.loads((ROME_DIR / "data" / "counterfact.json").read_text(encoding="utf-8"))
    idx = list(range(len(records)))
    random.Random(seed).shuffle(idx)
    seen, edit = set(exclude_subjects), []
    for i in idx:
        if len(edit) >= n_edit:
            break
        s = records[i]["requested_rewrite"]["subject"]
        if s in seen:
            continue
        if check_fact_preference(model, tok, records[i])["prefers_true"]:
            seen.add(s)
            edit.append(json.loads(json.dumps(records[i])))
    if len(edit) < n_edit:
        raise RuntimeError(f"Only {len(edit)} known facts found.")
    _drop_cross_edit_neighbors(edit)

    out = {"edit": edit}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Saved {len(edit)} random edit facts to {path}")
    return out


def retention_by_later_siblings(runs: List[Dict], group_of: Dict[int, str]) -> pd.DataFrame:
    """
    Per edit at the last evaluation point: does it still work, and how many members of its
    own group were edited after it? Interference shows as retention falling with that count.
    """
    rows = []
    for run in runs:
        order = run["edit_case_ids"]
        pos = {c: i for i, c in enumerate(order)}
        for e in run["evaluations"][-1]["edits"]:
            g = group_of[e["case_id"]]
            rows.append({
                "method": run["method"]["name"],
                "seed": run["order_seed"],
                "group": g,
                "later_same_group": sum(group_of[c] == g for c in order[pos[e["case_id"]] + 1:]),
                "worked_when_made": e["worked_when_made"],
                "efficacy_final": e["efficacy_success"],
            })
    return pd.DataFrame(rows)
