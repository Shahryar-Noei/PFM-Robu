# Selecting pathology foundation models under centre-induced domain shift

Code for the paper *Selecting pathology foundation models under centre-induced domain shift:
a large-scale validation study* (S. Noei, L. Xausa and G. Jurman; under review).

We ask whether development-time scores, computed only from source and validation centres,
anticipate how frozen pathology foundation models (encoders) perform at an unseen target centre.
Ten encoders are evaluated on eight multicentre patch-classification tasks with three classifiers
(logistic regression, RBF-SVM and MLP). Source, validation and target roles rotate over all centres
(106 settings × 5 seeds). Thirty-nine scores are compared, including the two task-aware indices
introduced in the paper:

- **SBBM** (Shared Biological Boundary Margin): class separation along a source-derived
  discriminant direction, required to hold within and across centres (robustness);
- **WBM** (Within-centre Biological Margin): the same separation averaged within each centre
  (separability).

Both are implemented in `experiments/model_selection/metrics.py` (`biological_boundary_scores`).

![Study design and task-aware indices](assets/study_design.png)

*Study design and task-aware indices. (a) Patches from eight multicentre tasks are embedded by ten
frozen encoders. Classifiers (logistic regression, RBF-SVM and MLP) are trained on the source
embeddings, and development-time scores are computed from the source and validation embeddings.
Scores are compared with the classifiers' outcomes at the rotating target centre on target
performance, performance drop and encoder selection. (b) Source features define a class direction;
reference and validation features are projected onto it. SBBM takes the weakest standardised class
gap within and across centres; WBM averages the two within-centre gaps.*

## Repository layout

```
src/pfm_robu/            embedding extraction library (encoder adapters, readers, tissue masking, storage)
experiments/
  benchmark_data.py      curation of the eight tasks and group-disjoint, centre-rotated splits
  benchmark_embeddings.py  resumable feature extraction for the curated patches
  benchmark_metrics.py   source-only linear probes and the development-time score panel
  compare_probe_heads.py RBF-SVM and MLP heads on the same splits; target evaluation
  model_selection/       score definitions (metrics.py), evaluation, reporting and SBBM ablations
  metric_prediction/     shared cohort, split and probe utilities
analysis/                statistics of the paper: drop endpoints, bootstrap intervals, variance
                         components, encoder-level orderings, paired comparisons, additional analyses
configs/                 dataset, experiment and analysis configurations
scripts/                 launchers for embedding extraction and environment checks
tests/                   unit tests (no data or model weights required)
```

## Installation

Python ≥ 3.11 on Linux (the experiments used Python 3.12). Encoder inference needs a CUDA GPU; all later steps run on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[encoders,metrics,parquet,dev]' \
  --extra-index-url https://download.pytorch.org/whl/cu130
pytest -q
```

The `encoders` extra pins PyTorch 2.13 / torchvision 0.28 CUDA 13 builds; adapt the index URL to
your CUDA version if needed. `requirements/constraints-GPU.txt` lists the exact package versions
used for the experiments (`pip install -c requirements/constraints-GPU.txt ...`). The launchers in
`scripts/` and `experiments/` activate `.venv`.

## Data

Datasets are not redistributed. Download them from their original sources and place them under
`Data/`:

| Task(s) | Dataset | Expected location |
|---|---|---|
| Lymph-node metastasis; pan-cancer tissue of origin | PathoROB release of Kömen et al., *Nat. Commun.* 2026, doi:10.1038/s41467-026-73923-2 | `Data/PathoROB/<cohort>/data/*.parquet` |
| Renal tissue compartments | Brummer et al., *Br. J. Cancer* 2023, doi:10.1038/s41416-023-02329-4 | `Data/CCRCC/tissue_classification.zip` |
| Ovarian tumour detection | HISTOPANTUM, Zenodo doi:10.5281/zenodo.14555794 | `Data/HISTOPANTUM/ovarian.tar.gz` |
| Lung, breast, brain and endometrial subtyping | TCGA-UT, Zenodo doi:10.5281/zenodo.5889558 | `Data/TCGA-UT/<cohort>.zip`, `Data/TCGA-UT/train_val_test_split.csv` |

Task definitions, centres, classes and seeds are fixed in `configs/experiments/patch_benchmark.yaml`;
the GDC diagnosis and tissue-source-site metadata used for the TCGA-UT labels are in
`configs/datasets/benchmark_metadata.json`.

## Encoder weights

Weights are not downloaded by the code. Obtain each checkpoint from its official release (subject
to its licence) and place it under `Models/<name>/`; missing files raise an explicit error.
`pfm-robu doctor --models-dir Models` and `pfm-robu models` report what is available.

| Encoder | Input (px) | Feature dimension | Output |
|---|---:|---:|---|
| UNI2-h | 224 | 1536 | CLS |
| H-optimus-0 | 224 | 1536 | CLS |
| H0-mini | 224 | 768 | CLS |
| GenBio-PathFM | 224 | 4608 | concatenated CLS |
| Kaiko ViT-B/8 | 224 | 768 | CLS |
| Virchow2 | 224 | 2560 | CLS + patch mean |
| CONCH v1.5 | 448 | 768 | image embedding (TITAN-bundled checkpoint) |
| Phikon-v2 | 224 | 1024 | CLS |
| MUSK | 384 | 2048 | image embedding |
| CTransPath | 224 | 768 | image embedding |

All encoders are applied to the same released patch crops with their own preprocessing; no stain
normalisation is used. MUSK's architecture code is fetched from its pinned upstream release by
`python -m pfm_robu.encoders.sources --models-dir Models` (weights are never downloaded).

## Reproducing the study

Every step is resumable, writes to `outputs/`, and records the identity (checksums of inputs, code
and settings) of what it produced. Run directories are named by this identity, so the run IDs in
the commands below must be replaced with the directories created on your machine.

**1. Curate the tasks and splits** (no features, no classifiers):

```bash
python -m experiments.benchmark_data prepare
```

Writes the retained patch manifests, separate label files, the five seeds of group-disjoint
source/validation/target partitions and the source-only cross-validation folds to
`outputs/patch_benchmark/prepared-<id>/`.

**2. Extract embeddings** (GPU; one process per encoder):

```bash
bash scripts/embed_patch_benchmark.sh            # all ten encoders
bash scripts/embed_patch_benchmark.sh uni2-h     # or a subset
```

**3. Fit source-only logistic probes and compute the score panel** (CPU):

```bash
python -m experiments.benchmark_metrics run \
  --config configs/experiments/patch_model_selection_balanced.yaml
```

This uses the class- and centre-balanced splits of the paper. The probes are written to
`outputs/patch_benchmark/balanced_probes/patch_probes-<id>/`, the scores and target evaluation to
`outputs/model_selection_balanced/patch_model_selection_balanced-<id>/`.

**4. SBBM/WBM margin-combination controls.** This step also provides the WBM scores used in step 5:

```bash
python -m experiments.model_selection.ablation \
  --run balanced=outputs/model_selection_balanced/patch_model_selection_balanced-<id>
```

Writes `outputs/model_selection_ablation/shared_boundary/balanced/`.

**5. Add the RBF-SVM and MLP classifiers** on the same splits and evaluate all scores for the three
classifiers:

```bash
python -m experiments.compare_probe_heads \
  --selection-run outputs/model_selection_balanced/patch_model_selection_balanced-<id> \
  --aggregation-run outputs/model_selection_ablation/shared_boundary/balanced \
  --output outputs/probe_head_comparison_balanced \
  --seeds 0 1 2 3 4 --panels-per-cohort 0 --all-metrics
```

Target labels are read only after all predictions and scores have been written.

**6. SBBM sample cap and weighting:**

```bash
python -m experiments.model_selection.ablation \
  --sampling-weighting-head-run outputs/probe_head_comparison_balanced/heads-<id>
```

**7. Statistical analysis.** Set the run directories of steps 3–6 in `configs/analysis.yaml`, then:

```bash
python -m analysis
```

This writes, under `outputs/analysis/`, the summary tables (selection results per classifier and
task, fixed-encoder baselines, the score catalogue, per-encoder means) and, under
`outputs/analysis/stats/`, the statistics reported in the paper: within-setting correlations of all
scores with smaller drop, source-adjusted target MCC and retention; hierarchical-bootstrap intervals
(tasks, targets within tasks, validation centres within targets; 2,000 replicates) and paired
differences; variance components (REML, with a seed effect shared by all encoders) and seed
reliability; encoder-level orderings with BCa intervals; regret reduction relative to random
choice; per-task and held-out-size checks. `outputs/analysis/review/` holds the additional analyses
(validation drop as a score, fixed encoders chosen without target outcomes, the five strongest
encoders, tasks without TCGA data, single seeds). Each module can also be run on its own
(`python -m analysis.<module>`, in the order listed in `analysis/__main__.py`).

## Tests

```bash
pytest -q
ruff check src tests scripts experiments analysis
```

The tests use small synthetic inputs and do not need data, GPUs or model weights.

## Licence

This repository is licensed under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/)
(CC BY 4.0); see [`LICENSE`](LICENSE). The exception is
[`src/pfm_robu/encoders/ctranspath.py`](src/pfm_robu/encoders/ctranspath.py), which adapts code
from [TransPath](https://github.com/Xiyue-Wang/TransPath) and is distributed under GPL-3.0.
Datasets and encoder weights are not included and remain under their own licences.

## Citation

```bibtex
@article{noei2027selecting,
  title  = {Selecting pathology foundation models under centre-induced domain shift:
            a large-scale validation study},
  author = {Noei, Shahryar and Xausa, Lucia and Jurman, Giuseppe},
  note   = {Under review},
  year   = {2027}
}
```
