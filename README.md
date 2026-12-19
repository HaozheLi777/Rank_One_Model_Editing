# Stabilizing Sequential Model Editing: Controlling Weight Updates and Knowledge Interference in ROME

ECE1553 course project. We study ROME (Rank-One Model Editing, Meng et al. 2022) on GPT-2 XL with the
CounterFact dataset:

1. **Single editing**: we reproduce ROME's results when one fact is edited at a time.
2. **Sequential editing**: we edit many facts one after another in the same model and measure how earlier
   edits and unedited knowledge degrade.
3. **Improvements**: we test r-ROME, a cap on edit size, Dynamic C (protecting the keys of earlier edits), and
   r-ROME combined with Dynamic C, on the same facts and edit orders as the ROME baseline.
4. **Stress test**: 400 sequential edits on facts with similar subjects, against 400 edits on random facts.

## Running the experiments: Google Colab

**We ran every experiment in Google Colab** on a GPU runtime (T4 or A100). Each notebook has an
*Open in Colab* badge at the top. To run one:

1. Open the notebook in Colab and choose **Runtime → Change runtime type → GPU**. ROME needs CUDA.
2. Run all cells. The setup cells then:
   - clone this repository into `/content/Rank_One_Model_Editing`,
   - install `transformers==4.36.2` and `datasets==2.21.0` (all other packages come with Colab),
   - mount Google Drive and save data splits, results, figures and checkpoints to `MyDrive/rome_project/`,
   - download GPT-2 XL, CounterFact and the layer-17 key statistics (about 6.6 GB) to the session's local disk.
3. If the session disconnects, run all cells again. Finished runs are loaded from Drive and unfinished runs
   continue from their last checkpoint.

Settings such as `USE_DRIVE`, `DRIVE_DIR` and `MAX_VRAM_FRACTION` are in the first code cell of each notebook.

## Notebooks

All notebooks are in [notebooks/](notebooks/). They set parameters, run experiments and draw figures. The
code they call is in [experiments/](experiments/).

### Main experiments

| Notebook | What it does |
|---|---|
| [01_single_fact_editing](notebooks/01_single_fact_editing.ipynb) | **Experiment A: single editing.** Walks through one ROME edit step by step, checks our evaluation code against the original ROME code, creates the fixed CounterFact data splits (seed 42), then edits each fact separately. |
| [02_sequential_editing](notebooks/02_sequential_editing.ipynb) | **Experiment B: sequential editing.** Edits 100 test facts one after another in the same model, with 3 edit orders. Also writes the ROME baselines (test and tuning sets) that the 3a–3d notebooks use. |
| [03a_r_rome](notebooks/03a_r_rome.ipynb) | **Improvement: r-ROME** (Gupta et al. 2024). Uses the same averaged key everywhere in the update. Redoes the largest ROME single edits with r-ROME, then compares with ROME on the test set and measures the cost on single editing. |
| [03b_norm_cap](notebooks/03b_norm_cap.ipynb) | **Improvement: edit-size cap.** Scales down any edit whose size `‖ΔW‖` is above a cap τ (a multiple of the median ROME edit size). Chooses the cap on the tuning set, then compares with ROME on the test set and measures the cost on single editing. |
| [03c_dynamic_c](notebooks/03c_dynamic_c.ipynb) | **Improvement: Dynamic C.** Adds the keys of earlier edits to ROME's key covariance, `u = (C + λ Σ k_j k_jᵀ)⁻¹ k*`, so new edits change the outputs of earlier edits less. Chooses λ on the tuning set, then compares with ROME on the test set and measures the cost on single editing. |
| [03d_r_rome_dynamic_c](notebooks/03d_r_rome_dynamic_c.ipynb) | **Improvement: r-ROME + Dynamic C.** Combines 3a and 3c, with λ from 3c. Gives a 2 × 2 comparison (ROME or r-ROME key, with or without Dynamic C) on the test set, paired by edit order, and checks the update denominator. |
| [04_similar_subjects](notebooks/04_similar_subjects.ipynb) | **Stress test: similar subjects.** Builds a set of 400 facts whose subjects are similar (same relation, a shared subject word, close layer-17 keys) and edits all of them sequentially with ROME, r-ROME, ROME + cap 3× and r-ROME + Dynamic C. Measures interference inside groups of similar subjects, denominators and edit sizes. |
| [05_random_400](notebooks/05_random_400.ipynb) | **Control for notebook 4.** Edits 400 random known facts sequentially with the same four methods. Uses notebook 4's held-out sibling facts as control questions and compares random with similar subjects after 100, 200 and 400 edits, with a per-edit McNemar test. |
| [compare_results](notebooks/compare_results.ipynb) | **All results side by side.** Reads the result files of notebooks 1–5 and puts single editing, sequential ROME, the improvements and the stress test in one place, ending with a one-row-per-method summary table. Run it last. |

### Supplementary experiments

These test one more change, an ε-damped update denominator: `v` is multiplied by `d² / (d² + ε²)`, which shrinks
only edits whose denominator `d` is close to zero. ε = 0.6 is fixed from the measured denominators before any
test run.

| Notebook | What it does |
|---|---|
| [sup1_03b_denom_eps](notebooks/sup1_03b_denom_eps.ipynb) | ROME + ε in the setup of notebook 3b (100-edit test set, 3 orders, cost on single editing), compared with ROME + cap 3× and r-ROME. |
| [sup2_05_random_400_denom_eps](notebooks/sup2_05_random_400_denom_eps.ipynb) | ROME + ε on notebook 5's 400 random facts, compared edit by edit with notebook 5's four methods. |
| [sup3_04_similar_subjects_denom_eps](notebooks/sup3_04_similar_subjects_denom_eps.ipynb) | ROME + ε on notebook 4's 400 similar-subject facts, compared with notebook 4's methods, and random vs similar subjects with ROME + ε. |

### Run order

1. **Notebook 01** first: it creates the data splits that every other notebook uses.
2. **Notebook 02**: the ROME baselines for 03a–03d.
3. **Notebooks 03a, 03b, 03c**: these can run in parallel Colab sessions, even while notebook 02 is still running. Their result cells only need the files from notebooks 01 and 02 to exist.
4. **Notebook 03d** after 03a and 03c. **Notebook 05** after 04. The supplementary notebooks after the notebook they extend.
5. **compare_results** last.

Shared settings (`NUM_EDITS`, `ORDER_SEEDS`, `EVAL_POINTS`, …) are at the top of each notebook and must be the
same in notebooks 02 and 03a–03d, because baseline result files are found by name.

## Repository layout

```
experiments/          project code
  editing.py            ROME and its variants (r-ROME, cap, Dynamic C)
  sequential_edit.py    sequential and independent editing runner, with checkpoints
  evaluation.py         model loading, evaluation, data splits
  single_edit.py        single-editing runner (also a command-line script)
  similar_subjects.py   builds the similar-subject edit set (notebook 4)
  analysis.py           tables and figures
  notebook_utils.py     downloads and data-split helpers for the notebooks
notebooks/            the experiments (see above)
data/                 custom_questions.json (other splits are created by notebook 01)
results/              result JSON files, CSV tables and figures/ from our runs
rome/                 original ROME code, unmodified
```

## Requirements

**On Colab** (We ran all of our experiments on Colab) nothing needs to be installed by hand: the notebooks install `transformers==4.36.2` and
`datasets==2.21.0` and use Colab's own PyTorch, NumPy, pandas, SciPy, scikit-learn, NLTK and Matplotlib. Use a
GPU runtime; GPT-2 XL with ROME needs about 9 GB of GPU memory, so a 16 GB T4 is enough.

**To run locally** [requirements.txt](requirements.txt) pins a full
environment for Linux x86_64, Python 3.11 and an NVIDIA GPU with CUDA 12.8:

```bash
uv venv --python 3.11
uv pip sync --torch-backend cu128 requirements.txt
uv pip check
```

The pins are needed for the original ROME code: `transformers==4.36.2` (with `tokenizers==0.15.2` and
`huggingface-hub<1.0`), `datasets==2.21.0`, `numpy==1.26.4` and `scikit-learn==1.5.2`. These CUDA wheels do not
install on macOS or Windows. Then start Jupyter from `notebooks/`. The notebooks detect that they are not on
Colab and use the repository's `data/` and `results/` folders. On a 16 GB desktop GPU, set `MAX_VRAM_FRACTION =
0.72` in the first cell.

## Data and model

The notebooks download everything automatically. None of it is stored in this repository.

| What | Size | Source |
|---|---|---|
| GPT-2 XL | ~6.4 GB | [Hugging Face](https://huggingface.co/openai-community/gpt2-xl) |
| CounterFact | ~43 MB | [rome.baulab.info](https://rome.baulab.info/data/dsets/counterfact.json) |
| Layer-17 second-moment statistics | ~156 MB | [rome.baulab.info](https://rome.baulab.info/data/stats/gpt2-xl/wikipedia_stats/) |
| NLTK `punkt_tab` (for entropy) | small | NLTK downloader |

ROME edits layer 17 (`mlp.c_proj`) with the original GPT-2 XL hyperparameters in `rome/hparams/`.

## ROME code

`rome/` is the original ROME code, unmodified: <https://github.com/kmeng01/rome> (commit `0874014`, MIT license,
see `rome/LICENSE`). To restore it, delete or rename `rome/`, then run from the repository root:

```bash
git clone https://github.com/kmeng01/rome.git rome
git -C rome checkout 0874014
rm -rf rome/.git
```

The last command removes the inner `.git` folder so the files are stored in this repository instead of as a
link to another repository.

## References

- Meng et al., *Locating and Editing Factual Associations in GPT* (ROME), NeurIPS 2022.
  [Code](https://github.com/kmeng01/rome) · [Project page](https://rome.baulab.info/)
- Gupta et al., *Rebuilding ROME: Resolving Model Collapse during Sequential Model Editing* (r-ROME), 2024.
- Meng et al., *Mass-Editing Memory in a Transformer* (MEMIT), ICLR 2023.
