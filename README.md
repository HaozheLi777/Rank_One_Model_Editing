# Rank One Model Editing

ECE1553 course project. See `docs/project_architecture_and_experiment_design.md` for the project plan.

## Required downloads

None of the files below are stored in this repository. The `rome/` code expects data under `rome/data/` (it is run from inside the `rome/` folder), and that folder is ignored by git.

1. **Hugging Face Transformers and Datasets**
   Python libraries for loading the model and data: `pip install transformers datasets`
   https://huggingface.co/docs/transformers/installation

2. **GPT-2 XL model** (about 6 GB)
   Downloaded automatically the first time the model is loaded.
   https://huggingface.co/openai-community/gpt2-xl
   Load it with the name `gpt2-xl`: the ROME code uses this name to find the covariance file in step 4.

3. **CounterFact dataset** (43 MB)
   The facts to edit and their test sentences. Downloaded automatically by the ROME code to `rome/data/`.
   https://rome.baulab.info/data/dsets/counterfact.json

4. **Covariance statistics for layer 17 of GPT-2 XL** (156 MB)
   Needed by ROME to update layer 17. Downloaded automatically by the ROME code, or download it manually and place it in `rome/data/stats/gpt2-xl/wikipedia_stats/`.
   https://rome.baulab.info/data/stats/gpt2-xl/wikipedia_stats/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz

5. **Optional: files for the original generated-text tests** (883 MB, 11 MB, 30 MB)
   `attribute_snippets.json`, `idf.npy`, `tfidf_vocab.json`. Only needed if the original ROME evaluation is run with its generated-text tests turned on.
   https://rome.baulab.info/data/dsets/

## ROME code

`rome/` is the original ROME code, unmodified: https://github.com/kmeng01/rome (commit `0874014`, MIT license, see `rome/LICENSE`).

To download it again or restore the original version, first delete or rename the existing `rome/` folder (`git clone` needs an empty target), then run from the project root:

```
git clone https://github.com/kmeng01/rome.git rome
git -C rome checkout 0874014
rm -rf rome/.git
```

The last command deletes the downloaded `.git` folder inside `rome/`, so the ROME files are saved in this repository. Otherwise git only records a link to the other repository and the files are not uploaded.
