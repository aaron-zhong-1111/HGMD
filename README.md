# HGMD

Code for **HGMD: Knowledge-Enhanced Target-Centered Heterogeneous Graph for Word-Level Metaphor Detection**, accepted at AAAI-27 (Main Track).

Qijun Zhong, Yuyao Wang, Zhan Bu, Guangliang Gao, Jiawei Miao, and Yangyang Liu.

HGMD combines contextual representations from RoBERTa, a heterogeneous graph centered on each target word, and WordNet-based matching between contextual and basic meanings. This repository contains the HGMD implementation, the VUA20 experiment and ablation configurations, and scripts for preparing knowledge resources and analyzing predictions.

## Setup

From the repository root, install the Python dependencies in a virtual environment with `python -m pip install -r requirements.txt`. The training code loads standard `roberta-base` and `roberta-large` weights through Transformers.

### VUA20

Obtain the benchmark from the [original shared task](https://github.com/EducationalTestingService/metaphor/tree/master/VUA-shared-task). The following pinned files match the TSV inputs used by HGMD. Run these commands from the repository root.

```sh
curl -fL --create-dirs -o data/VUA20/train.tsv https://huggingface.co/datasets/CreativeLang/vua20_metaphor/resolve/47c04ab/train.tsv
curl -fL --create-dirs -o data/VUA20/test.tsv https://huggingface.co/datasets/CreativeLang/vua20_metaphor/resolve/47c04ab/test.tsv
```

Use `curl.exe` in Windows PowerShell if `curl` resolves to `Invoke-WebRequest`. The VUA20 resource and its attribution are documented in the [dataset card](https://huggingface.co/datasets/CreativeLang/vua20_metaphor).

### Knowledge resources

```sh
python tools/download_wordnet_resources.py
```

The full configurations additionally expect the processed external graph at `data/knowledge/processed/external_metaphor_knowledge_stage3_runtime_slim.json`. If you have the graph used in the experiments, place it at that path. Its sources are [Mapping Metaphor with the Historical Thesaurus](https://mappingmetaphor.arts.gla.ac.uk/) and the [Master Metaphor List](https://araw.mede.uic.edu/~alansz/metaphor/METAPHORLIST.pdf). The repository includes the download, filtering, and graph-pruning scripts. The historical graph also used a manual cleanup of parsed mappings. Running the available scripts on fresh upstream downloads does not necessarily recover the exact experimental graph.

## Train and evaluate

```sh
python -m src.train --config_path configs/hgmd_base.json
python -m src.train --config_path configs/hgmd_large.json
```

These configurations use training seeds 7, 13, 21, and 42 and a sentence-level validation split with seed 13. Per-run metrics and predictions are written under `outputs/`. For a run without the external graph, use the corresponding configuration in `configs/ablations_base/` or `configs/ablations_large/`.

To generate part-of-speech results from saved base-model predictions, run the equivalent of `scripts/run_posthoc_pos_analysis.ps1` or use `python tools/posthoc_ensemble_search.py --help` for the analysis options. The ablation configurations match the archived runs described in the paper. The configurations named `without_graph` implement the joint graph and WordNet removal discussed in the final paper.

This repository covers HGMD. The comparison baselines use their respective implementations, cited in the paper.
