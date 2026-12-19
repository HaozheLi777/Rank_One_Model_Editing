"""
ROME edit methods used by the sequential-editing and improvement experiments.

`EditConfig()` with every switch off is the original ROME update: it calls the
unmodified `compute_u` / `compute_v` from `rome/` and gives the same update as
`rome.execute_rome`. Each switch turns on one candidate improvement:

  consistent_keys   Gupta et al. (2024b, "Rebuilding ROME", §3.2): use the key
                    averaged over the random text beginnings in every place of
                    the update formula. Original ROME uses the averaged key in
                    C^-1 k, but the key of the single edited sentence in the
                    denominator (and in W k). Implemented exactly as the
                    `enable_random_prefix_keys` option of their public code.
  max_update_norm   Cap ||ΔW||_F of one edit. Since ||u|| = 1, ||ΔW||_F = ||v||,
                    so the right vector is scaled down when it is too large.
  protect_weight    Protect earlier edits: replace C by C + λ Σ_j k_j k_jᵀ,
                    where k_j are the keys of earlier edits in this run, so the
                    new update direction avoids them (same least-squares idea as
                    MEMIT §4.2, Eq. 14). λ is per key, relative to C, which is
                    the second moment E[k kᵀ] normalized per token.

The `rome/` folder itself is never modified.
"""

import contextlib
import io
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import torch

from evaluation import setup_rome_environment


@dataclass
class EditConfig:
    name: str = "ROME"
    consistent_keys: bool = False
    max_update_norm: Optional[float] = None
    protect_weight: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


ROME_BASELINE = EditConfig(name="ROME")


class EditState:
    """
    State carried across edits of one sequential run: the averaged keys of the
    edits applied so far (used only by `protect_weight`).
    """

    def __init__(self):
        self.prev_keys: List[torch.Tensor] = []

    def keys_tensor(self) -> Optional[torch.Tensor]:
        if not self.prev_keys:
            return None
        return torch.stack(self.prev_keys, dim=1)  # [d_in, m]

    def state_dict(self) -> Dict:
        return {"prev_keys": [k.detach().cpu() for k in self.prev_keys]}

    def load_state_dict(self, state: Dict, device: str = "cuda") -> None:
        self.prev_keys = [k.to(device) for k in state.get("prev_keys", [])]


def warm_up_context_templates(model, tok, hparams, seed: int = 42) -> List[str]:
    """
    ROME samples its random text beginnings once per Python session and caches them.
    Generate them right after loading, with a fixed seed, so every notebook and
    every method edits with the same templates.
    """
    setup_rome_environment()
    import rome.rome_main as rm

    if rm.CONTEXT_TEMPLATES_CACHE is None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            rm.get_context_templates(model, tok, hparams.context_template_length_params)
    return rm.CONTEXT_TEMPLATES_CACHE


def _prepare_request(request: Dict) -> Dict:
    request = deepcopy(request)
    if request["target_new"]["str"][0] != " ":
        # Space required for correct tokenization (same as rome.execute_rome)
        request["target_new"]["str"] = " " + request["target_new"]["str"]
    return request


def _averaged_key(model, tok, request, hparams, layer, context_templates) -> torch.Tensor:
    """
    Key of the subject's last token at the input of the edited matrix, averaged
    over the context templates (the same vector `compute_u` uses before C^-1).
    """
    from rome import repr_tools

    assert hparams.fact_token.startswith("subject_"), hparams.fact_token
    return repr_tools.get_reprs_at_word_tokens(
        model=model,
        tok=tok,
        context_templates=[t.format(request["prompt"]) for t in context_templates],
        words=[request["subject"] for _ in context_templates],
        layer=layer,
        module_template=hparams.rewrite_module_tmp,
        subtoken=hparams.fact_token[len("subject_") :],
        track="in",
    ).mean(0)


def _protected_left_vector(
    inv_cov: torch.Tensor, key: torch.Tensor, prev_keys: torch.Tensor, weight: float
) -> torch.Tensor:
    """
    This is the main change of dynamic C. 
    We dynamiclly calcualte the co-variance martix to protect pervious knowledge.
    
    u = (C + λ K Kᵀ)^-1 k / ||·||, computed with the Woodbury identity so the
    6400 x 6400 matrix is never inverted again:
        (C + λ K Kᵀ)^-1 = C^-1 - C^-1 K (I/λ + Kᵀ C^-1 K)^-1 Kᵀ C^-1
    """
    c_inv_k = inv_cov @ key  # [d]
    c_inv_K = inv_cov @ prev_keys  # [d, m]
    m = prev_keys.shape[1]
    small = torch.eye(m, device=key.device, dtype=key.dtype) / weight + prev_keys.T @ c_inv_K
    correction = c_inv_K @ torch.linalg.solve(small, prev_keys.T @ c_inv_k)
    u = c_inv_k - correction
    return u / u.norm()


@contextlib.contextmanager
def _consistent_key_patch(context_templates: List[str]):
    """
    Temporarily make `rome.compute_v` read the key and the matrix output averaged
    over all context templates instead of the single edited sentence. This is the
    `enable_random_prefix_keys` branch of the public r-ROME code
    (github.com/scalable-model-editing/rebuilding-rome, rome/compute_v.py).
    """
    import rome.compute_v as cv

    original_fn = cv.get_module_input_output_at_word

    def averaged_fn(model, tok, layer, context_template, word, module_template, fact_token_strategy):
        inputs, outputs = [], []
        for templ in context_templates:
            cur_in, cur_out = original_fn(
                model,
                tok,
                layer,
                context_template=templ.format(context_template),
                word=word,
                module_template=module_template,
                fact_token_strategy=fact_token_strategy,
            )
            inputs.append(cur_in)
            outputs.append(cur_out)
        return torch.stack(inputs).mean(0), torch.stack(outputs).mean(0)

    cv.get_module_input_output_at_word = averaged_fn
    try:
        yield
    finally:
        cv.get_module_input_output_at_word = original_fn


def compute_edit(
    model,
    tok,
    request: Dict,
    hparams,
    config: EditConfig = ROME_BASELINE,
    state: Optional[EditState] = None,
    verbose: bool = False,
) -> Dict:
    """
    Compute (but do not apply) the rank-one update for one request.
    Returns {weight_name: (u, v)} plus diagnostics. The model is unchanged.
    """
    setup_rome_environment()
    from rome.compute_u import compute_u, get_inv_cov
    from rome.compute_v import compute_v, get_module_input_output_at_word
    from rome.rome_main import get_context_templates

    request = _prepare_request(request)
    out = io.StringIO()
    redirect = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(out)

    deltas, diag = {}, {}
    with redirect:
        context_templates = get_context_templates(model, tok, hparams.context_template_length_params)
        for layer in sorted(hparams.layers):
            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            key_avg = _averaged_key(model, tok, request, hparams, layer, context_templates).detach()

            prev = state.keys_tensor() if state is not None else None
            if config.protect_weight > 0 and prev is not None:
                inv_cov = get_inv_cov(
                    model,
                    tok,
                    hparams.rewrite_module_tmp.format(layer),
                    hparams.mom2_dataset,
                    hparams.mom2_n_samples,
                    hparams.mom2_dtype,
                )
                u = _protected_left_vector(inv_cov, key_avg, prev, config.protect_weight)
            else:
                u = compute_u(model, tok, request, hparams, layer, context_templates)

            patch = (
                _consistent_key_patch(context_templates)
                if config.consistent_keys
                else contextlib.nullcontext()
            )
            with patch:
                v = compute_v(model, tok, request, hparams, layer, u, context_templates)

            # Denominator of the update formula as used: kᵀ u with the key the method uses
            key_prompt, _ = get_module_input_output_at_word(
                model,
                tok,
                layer,
                context_template=request["prompt"],
                word=request["subject"],
                module_template=hparams.rewrite_module_tmp,
                fact_token_strategy=hparams.fact_token,
            )
            denom_key = key_avg if config.consistent_keys else key_prompt
            raw_norm = float(v.norm().item())
            scaled = False
            if config.max_update_norm is not None and raw_norm > config.max_update_norm:
                v = v * (config.max_update_norm / raw_norm)
                scaled = True

            deltas[weight_name] = (u.detach(), v.detach())
            diag[weight_name] = {
                "denominator": float(torch.dot(denom_key, u).item()),
                "prompt_vs_avg_key_cosine": float(
                    torch.nn.functional.cosine_similarity(key_prompt, key_avg, dim=0).item()
                ),
                "raw_update_norm": raw_norm,
                "update_norm": float(v.norm().item() * u.norm().item()),
                "scaled_down": scaled,
            }
            if state is not None:
                state.prev_keys.append(key_avg)
    return {"deltas": deltas, "diagnostics": diag}


def apply_deltas(model, deltas: Dict) -> None:
    """Add the rank-one updates in place: W += u vᵀ (transposed for GPT-2 Conv1D)."""
    from rome.rome_main import upd_matrix_match_shape
    from util import nethook

    with torch.no_grad():
        for weight_name, (u, v) in deltas.items():
            w = nethook.get_parameter(model, weight_name)
            upd = upd_matrix_match_shape(u.unsqueeze(1) @ v.unsqueeze(0), w.shape)
            w[...] += upd
            del upd


def edit(
    model,
    tok,
    request: Dict,
    hparams,
    config: EditConfig = ROME_BASELINE,
    state: Optional[EditState] = None,
    verbose: bool = False,
) -> Dict:
    """Compute and apply one edit. Returns diagnostics and the edit time."""
    t0 = time.time()
    result = compute_edit(model, tok, request, hparams, config, state, verbose)
    apply_deltas(model, result["deltas"])
    # One edited layer for GPT-2 XL; report its diagnostics flat
    diag = next(iter(result["diagnostics"].values()))
    diag = dict(diag)
    diag["edit_time_sec"] = time.time() - t0
    del result
    return diag
