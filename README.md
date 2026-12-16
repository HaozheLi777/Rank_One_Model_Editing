# Rank One Model Editing

ECE1553 course project. See `docs/project_architecture_and_experiment_design.md` for the project plan.

## Environment setup

From the repository root on Linux x86_64, create the Python 3.11 environment and install the pinned CUDA 12.8 dependencies:

```bash
uv venv --python 3.11
uv pip sync --torch-backend cu128 requirements.txt
uv pip check
```

The original ROME editing code requires an NVIDIA GPU with a working CUDA driver. Run ROME code from inside `rome/` so it can find `globals.yml`, `hparams/`, and `data/`. The environment covers the project's GPT-2 XL and CounterFact workflow through the ROME Python API. The upstream `experiments.evaluate` command also imports the legacy MEND and KE dependencies at startup.

Extended documentation is in `docs/`, corresponding to the course's suggested `/doc` directory.

## Required downloads

None of the files below are stored in this repository. The ROME code runs from inside the `rome/` folder and expects data under `rome/data/`, which is ignored by Git.

1. **Hugging Face Transformers and Datasets** — Installed through `requirements.txt`.

   - [Transformers documentation](https://huggingface.co/docs/transformers/installation)
   - [Datasets documentation](https://huggingface.co/docs/datasets/installation)

2. **GPT-2 XL model (~6.43 GB)** — Prefetch the weights and tokenizer from the repository root:

   ```bash
   HF_HUB_CACHE="$PWD/rome/data/hf-hub" HF_XET_CACHE="$PWD/rome/data/hf-xet" \
     .venv/bin/hf download gpt2-xl config.json generation_config.json merges.txt \
       model.safetensors tokenizer.json tokenizer_config.json vocab.json \
       --revision 15ea56dee5df4983c59b2538573817e1667135e2
   ```

   Set `HF_HUB_CACHE="$PWD/data/hf-hub"` when running from `rome/`. Pass `revision="15ea56dee5df4983c59b2538573817e1667135e2"` and `local_files_only=True` when loading the pinned model and tokenizer offline. Use `gpt2-xl` as the model name to match the statistics path expected by the original ROME implementation.

   - [Hugging Face model page](https://huggingface.co/openai-community/gpt2-xl)
   - [Model files](https://huggingface.co/openai-community/gpt2-xl/tree/main)

3. **CounterFact dataset (~43 MB)** — Contains factual editing requests and evaluation prompts. Downloaded automatically by ROME to `rome/data/`.

   - [Official download](https://rome.baulab.info/data/dsets/counterfact.json)
   - [Official dataset directory](https://rome.baulab.info/data/dsets/)
   - [Alternative Hugging Face download (unofficial mirror)](https://huggingface.co/datasets/wangzn2001/counteract/resolve/main/counterfact.json)

   For manual installation, save the file as `rome/data/counterfact.json`.

4. **GPT-2 XL Layer 17 second-moment statistics (~156 MB)** — Required by ROME for editing layer 17.

   - [Direct download](https://rome.baulab.info/data/stats/gpt2-xl/wikipedia_stats/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz)
   - [Official statistics directory](https://rome.baulab.info/data/stats/gpt2-xl/wikipedia_stats/)

   Downloaded automatically by ROME, or manually placed in `rome/data/stats/gpt2-xl/wikipedia_stats/`.

5. **Optional: original text-generation evaluation files** — Only required when running the original ROME evaluation with text-generation tests enabled.

   - [attribute_snippets.json (883 MB)](https://rome.baulab.info/data/dsets/attribute_snippets.json)
   - [idf.npy (11 MB)](https://rome.baulab.info/data/dsets/idf.npy)
   - [tfidf_vocab.json (30 MB)](https://rome.baulab.info/data/dsets/tfidf_vocab.json)
   - [Official dataset directory](https://rome.baulab.info/data/dsets/)

   Place these files under `rome/data/`. Generation entropy also uses NLTK's [`punkt_tab.zip`](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip). Extract it into `rome/data/nltk_data/tokenizers/` and set `NLTK_DATA="$PWD/data/nltk_data"` when running from `rome/`. The original TF-IDF loader currently needs a compatibility fix for the pinned scikit-learn version before the full generation evaluation can run.

6. **Course report template** — Download the mandatory template into `references/`. The ZIP includes the LaTeX source, style file, and example PDF. [Official report template](https://bereyhi-courses.github.io/dl-utoronto/assets/Project_Materials/Project_Report_Template.zip)

## Running experiments

Run scripts from the repository root using `.venv/bin/python` (the scripts automatically configure local Hugging Face / NLTK caches and `rome/` working paths, and cap PyTorch CUDA memory at 72% with `expandable_segments:True` to keep host VRAM safe on a 16 GB GPU):

```bash
# 1. Prepare fixed CounterFact dataset splits under data/ (seed=42)
.venv/bin/python experiments/evaluation.py --unfiltered_size 100 --test_size 300 --unedited_size 200 --tuning_size 50 --seed 42

# 2. Run Single Editing baseline (supports incremental checkpoints via --save_every and --resume)
.venv/bin/python experiments/single_edit.py \
  --dataset data/unfiltered_sanity_100.json \
  --output results/single_edit_unfiltered_100.json \
  --save_every 10 --resume --seed 42

# 3. Run Single Editing on the 18 curated custom questions (with saved generated text)
.venv/bin/python experiments/single_edit.py \
  --dataset data/custom_questions.json \
  --output results/single_edit_custom_18.json \
  --save_texts --save_every 6 --seed 42
```

## Notebooks (local Jupyter or Google Colab)

`notebooks/` has one notebook per experiment stage. Each one clones this repository on Colab, installs `transformers==4.36.2` and `datasets==2.21.0`, downloads GPT-2 XL / CounterFact / the layer-17 statistics, and saves data splits, results and checkpoints to Google Drive (`MyDrive/rome_project/`) so long runs survive a disconnect: rerun all cells and they resume.

| Notebook | Content |
|---|---|
| `01_single_fact_editing.ipynb` | Experiment A: one edit step by step, evaluation check against the original ROME code, data splits, single-editing runs (unfiltered 100 / filtered test 300 / custom 18), tables and failure analysis |
| `02_sequential_editing.ipynb` | Experiment B: sequential ROME over several edit orders; retention, unedited-knowledge accuracy, entropy, weight-change curves, retention heatmap, independent vs sequential. Also writes every ROME baseline the improvement notebooks use (test set and tuning set) |
| `03a_r_rome.ipynb` | Experiment C, r-ROME (Gupta et al. 2024b): the averaged key everywhere in the update; redo of the largest ROME edits; test-set comparison and single-editing cost |
| `03b_norm_cap.ipynb` | Experiment C, cap on each edit's size: cap chosen on the tuning set, then test-set comparison and single-editing cost |
| `03c_protect_edits.ipynb` | Experiment C, protecting earlier edits (`C + λ Σ k_j k_jᵀ`): λ chosen on the tuning set, then test-set comparison and single-editing cost |
| `03d_r_rome_protect.ipynb` | Experiment C, r-ROME combined with protecting earlier edits: 2 × 2 comparison (key handling × protection) on the test set, paired by edit order, with the denominator check |
| `04_similar_subjects.ipynb` | Stress test for protecting earlier edits: 400 facts with similar subjects (same relation and a shared subject word, groups ranked by the `C⁻¹`-cosine of their layer-17 keys, one held-out sibling per group), edited sequentially with ROME, r-ROME, ROME+cap3x and r-ROME+protect; paired protect vs r-ROME, interference within groups, denominators, random vs similar after 100 edits. Code in `experiments/similar_subjects.py` |
| `05_random_400.ipynb` | Control for notebook 4: 400 random known facts (unique subjects, none from the main splits or notebook 4's set) edited sequentially with the same four methods; notebook 4's siblings as control questions; key closeness to earlier edits, paired protect vs r-ROME with a per-edit McNemar test, denominators, and random vs similar subjects at 100/200/400 edits |
| `compare_results.ipynb` | Results only (no GPU): single editing, sequential ROME and the improvements (3a–3d) side by side; the 400-edit stress test (random vs similar subjects, notebooks 4–5): protection gain per edit set with a per-edit McNemar test, sibling leakage vs general damage; a one-row-per-method summary table. Run after the others |

Run order: notebook 1 (creates the data splits), then notebook 2. Notebooks 3a–3c never run ROME themselves, so they can run in parallel Colab sessions, also while notebook 2 is still running; their result cells only need notebook 1's and notebook 2's result files to exist. Each notebook keeps the shared experiment settings (`NUM_EDITS`, `ORDER_SEEDS`, `EVAL_POINTS`, …) at the top; they must be the same in notebooks 2 and 3a–3c.

The notebooks only set parameters and draw figures; the code is in `experiments/` (`editing.py` for ROME and its variants, `sequential_edit.py` for the sequential/independent runner, `analysis.py` for tables and figures, `notebook_utils.py` for downloads and data splits).

## Project Progress Log

### 2026-12-06
- Completed environment setup (`.venv` with Python 3.11, PyTorch 2.11 + CUDA 12.8, `requirements.txt`), offline GPT-2 XL weights cache, CounterFact dataset, layer-17 second-moment statistics, NLTK `punkt_tab`, and course report template.

### 2026-12-10
- Implemented shared evaluation, model loader, VRAM guard, and dataset-splitting utilities in `experiments/evaluation.py` and the Single Editing ROME runner (with atomic checkpointing and `--resume`) in `experiments/single_edit.py`.
- Verified our evaluation against original ROME `compute_rewrite_quality_counterfact` on 10 cases (max NLL diff `2.38e-05` with chunked batching; exact `0.00e+00` unchunked) and confirmed exact weight restoration (`residual = 0.0`).
- Generated reproducible CounterFact splits in `data/` (`seed=42`; 77.57% known rate across 711 scanned records): `unfiltered_sanity_100.json`, `filtered_test_300.json`, `filtered_unedited_200.json`, and `filtered_tuning_50.json` (disjoint subjects across filtered splits).
- Completed the 100-sample unfiltered paper alignment check (`results/single_edit_unfiltered_100.json`, 858.3s total, ~8.6s/case, peak allocated/reserved VRAM `8.76 / 9.05 GB`; summary figures saved under `results/figures/`):
  - Unedited GPT-2 XL: Efficacy 20.00%, Paraphrase 23.00%, Neighborhood 76.90% (±5.93%), Entropy 6.278.
  - ROME (Post): Efficacy 100.00% (±0.00%), Paraphrase 97.50% (±2.56%), Neighborhood 74.70% (±6.22%), Overall Score 89.17%, Entropy 6.168 — closely matching ROME Table 4 (Eff 100.0, Para 96.4, Neigh 75.4, Score 89.2, Entropy 6.22).
  - Early observation: one outlier edit (`case_id=1947`, subject `'Science'`) produced `||ΔW||_F = 2938.20` (typical ~7–10), dropping Neighborhood from 0.90 to 0.10 and Entropy from 6.400 to 5.265.

### 2026-12-11
- Built and verified 18 well-known CounterFact-format custom questions in `data/custom_questions.json` (e.g., Eiffel Tower, capital of Canada, CN Tower, Statue of Liberty, iPhone, Michael Jordan; 18/18 known by unedited GPT-2 XL with 100.0% pre-edit neighborhood accuracy).
- Ran ROME Single Editing with saved generated continuations on all 18 custom questions (`results/single_edit_custom_18.json`, 100.1s total, peak reserved VRAM `8.43 GB`): Efficacy 100.0%, Paraphrase 75.0%, Neighborhood 90.0% (pre 100.0%), Entropy `6.202 -> 6.075`.
- **Next**: Confirm final test-set size and Sequential Editing `T` with the team before running the full filtered Single Editing baseline and Sequential Editing baseline.

## References

- [Official ROME GitHub repository](https://github.com/kmeng01/rome)
- [ROME project website](https://rome.baulab.info/)

## ROME code

`rome/` is the original ROME code, unmodified: https://github.com/kmeng01/rome (commit `0874014`, MIT license, see `rome/LICENSE`).

To download it again or restore the original version, first delete or rename the existing `rome/` folder (`git clone` needs an empty target), then run from the project root:

```
git clone https://github.com/kmeng01/rome.git rome
git -C rome checkout 0874014
rm -rf rome/.git
```

The last command deletes the downloaded `.git` folder inside `rome/`, so the ROME files are saved in this repository. Otherwise git only records a link to the other repository and the files are not uploaded.
