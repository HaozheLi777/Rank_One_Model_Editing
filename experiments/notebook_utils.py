"""
Helpers shared by the notebooks in `notebooks/` (local Jupyter or Google Colab):
downloading the public data files and locating / creating the fixed data splits.
"""

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Sequence

from evaluation import NLTK_CACHE_DIR, ROME_DIR, prepare_counterfact_splits

COUNTERFACT_URL = "https://rome.baulab.info/data/dsets/counterfact.json"


def download_counterfact() -> Path:
    """Download CounterFact (~43 MB) to rome/data/counterfact.json if missing."""
    path = ROME_DIR / "data" / "counterfact.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading CounterFact from {COUNTERFACT_URL} ...")
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(COUNTERFACT_URL, tmp)
        tmp.rename(path)
    return path


def download_nltk_punkt() -> None:
    """NLTK tokenizer used by the generation-entropy metric."""
    import nltk

    NLTK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if str(NLTK_CACHE_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_CACHE_DIR))
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", download_dir=str(NLTK_CACHE_DIR), quiet=True)


def split_names(unfiltered=100, test=300, unedited=200, tuning=50) -> Dict[str, str]:
    return {
        "unfiltered_sanity": f"unfiltered_sanity_{unfiltered}.json",
        "filtered_test": f"filtered_test_{test}.json",
        "filtered_unedited": f"filtered_unedited_{unedited}.json",
        "filtered_tuning": f"filtered_tuning_{tuning}.json",
    }


def ensure_splits(
    model,
    tok,
    out_dir: Path,
    search_dirs: Sequence[Path] = (),
    sizes: Dict[str, int] = None,
    seed: int = 42,
) -> Dict[str, Path]:
    """
    Use the saved splits if they exist in `out_dir` or one of `search_dirs`
    (copied into `out_dir`); otherwise create them once with the fixed seed.
    Splits must be created once and then reused by every experiment.
    """
    sizes = sizes or {}
    names = split_names(**sizes)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in [out_dir, *map(Path, search_dirs)]:
        if all((d / n).exists() for n in names.values()):
            if d.resolve() != out_dir.resolve():
                for n in list(names.values()) + ["dataset_splits_metadata.json"]:
                    if (d / n).exists():
                        shutil.copy2(d / n, out_dir / n)
            print(f"Using saved data splits from {d}")
            return {k: out_dir / n for k, n in names.items()}

    print("No saved splits found: creating them (scans CounterFact with the model, a few minutes) ...")
    download_counterfact()
    paths = prepare_counterfact_splits(
        model,
        tok,
        unfiltered_size=sizes.get("unfiltered", 100),
        test_size=sizes.get("test", 300),
        unedited_size=sizes.get("unedited", 200),
        tuning_size=sizes.get("tuning", 50),
        seed=seed,
        output_dir=out_dir,
    )
    return {k: Path(v) for k, v in paths.items() if k != "metadata"}


def load_records(path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def copy_if_missing(src: Path, dst: Path) -> None:
    """Seed the working results folder with a results file already in the repository."""
    if Path(src).exists() and not Path(dst).exists():
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Copied existing results {Path(src).name} -> {dst}")


# ------------------------------------------------- model/data cache in Google Drive

# Everything the code downloads lives under rome/data/ (see README "Required downloads")
CACHE_ITEMS = ["hf-hub", "counterfact.json", "stats", "nltk_data"]


def _cache_complete() -> bool:
    data = ROME_DIR / "data"
    return (
        (data / "counterfact.json").exists()
        and any((data / "hf-hub").glob("models--gpt2-xl/snapshots/*/model.safetensors"))
        and any((data / "stats").rglob("*.npz"))
        and (data / "nltk_data").exists()
    )


def restore_cache(cache_tar: Path) -> bool:
    """
    Unpack the cached model and data from Google Drive into rome/data/ on the local
    disk (one large sequential read is much faster than reading files through Drive,
    and the tar keeps the symlinks of the Hugging Face cache, which Drive cannot store).
    Returns False if there is no cache yet or it is damaged (then files are downloaded).
    """
    cache_tar = Path(cache_tar)
    if _cache_complete():
        print("Model and data already on the local disk.")
        return True
    if not cache_tar.exists():
        print(f"No cache at {cache_tar} yet: downloading this time, the cache is saved afterwards.")
        return False
    t0 = time.time()
    data = ROME_DIR / "data"
    data.mkdir(parents=True, exist_ok=True)
    print(f"Restoring model and data from {cache_tar} ({cache_tar.stat().st_size / 2**30:.1f} GB) ...")
    result = subprocess.run(["tar", "-xf", str(cache_tar), "-C", str(data)], capture_output=True, text=True)
    if result.returncode != 0 or not _cache_complete():
        print(f"Cache is damaged ({result.stderr.strip()[:200]}); deleting it and downloading instead.")
        cache_tar.unlink(missing_ok=True)
        return False
    print(f"Restored in {time.time() - t0:.0f}s.")
    return True


def save_cache(cache_tar: Path) -> None:
    """
    Pack rome/data/{hf-hub, counterfact.json, stats, nltk_data} into one tar in
    Google Drive, once (skipped if the tar exists). Written to a temporary name
    first, so a session that stops halfway never leaves a broken cache behind.
    """
    cache_tar = Path(cache_tar)
    if cache_tar.exists():
        return
    if not _cache_complete():
        print("Not caching yet: some downloads are missing.")
        return
    cache_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_tar.with_name(f"{cache_tar.name}.{os.getpid()}.tmp")
    t0 = time.time()
    print(f"Saving model and data to {cache_tar} (once, ~7 GB, a few minutes) ...")
    subprocess.run(["tar", "-cf", str(tmp), "-C", str(ROME_DIR / "data"), *CACHE_ITEMS], check=True)
    os.replace(tmp, cache_tar)
    print(f"Saved in {time.time() - t0:.0f}s. Keep this session open ~2 more minutes so Drive finishes uploading.")


def prefetch_layer_stats(model, tok, hparams) -> None:
    """
    Download (first time) and invert ROME's key covariance for the edited layer now,
    instead of at the first edit, so it is part of the Drive cache.
    """
    import contextlib
    import io

    from rome.compute_u import get_inv_cov

    for layer in hparams.layers:
        with contextlib.redirect_stdout(io.StringIO()):
            get_inv_cov(
                model,
                tok,
                hparams.rewrite_module_tmp.format(layer),
                hparams.mom2_dataset,
                hparams.mom2_n_samples,
                hparams.mom2_dtype,
            )
