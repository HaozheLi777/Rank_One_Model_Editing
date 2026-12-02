# Rank One Model Editing

ECE1553 course project. See `docs/project_architecture_and_experiment_design.md` for the project plan.

## Required downloads

None of the files below are stored in this repository. The ROME code runs from inside the `rome/` folder and expects data under `rome/data/`, which is ignored by Git.

1. **Hugging Face Transformers and Datasets** — Python libraries for loading the model and datasets.

   - Installation: `pip install transformers datasets`
   - [Transformers documentation](https://huggingface.co/docs/transformers/installation)
   - [Datasets documentation](https://huggingface.co/docs/datasets/installation)

2. **GPT-2 XL model (~6 GB)** — Downloaded automatically when the model is first loaded.

   - [Hugging Face model page](https://huggingface.co/openai-community/gpt2-xl)
   - [Model files](https://huggingface.co/openai-community/gpt2-xl/tree/main)

   Use `gpt2-xl` as the model name to match the statistics path expected by the original ROME implementation.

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

   Place these files under `rome/data/`.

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
