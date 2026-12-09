## TraceST: Reference-Conditioned Style Transfer with Trust-Guided Label Curation for Single-Cell Spatial Transcriptomics Annotation

## Abstract

Accurate cell-type annotation at single-cell resolution is fundamental to characterizing tissue organization and cellular interactions in spatial transcriptomics (ST). Annotated scRNA-seq atlases provide rich cell-type knowledge, offering a practical route to annotate unlabeled spatial cells. However, systematic differences between scRNA-seq and ST in gene coverage, sparsity, and measurement noise induce a reference-to-spatial domain shift. Existing methods typically rely on expression alignment or direct label transfer, with limited attention to preserving ST-specific expression characteristics during knowledge transfer. The resulting target labels are often treated as final predictions or filtered by confidence, without incorporating spatial context into label selection. To address this challenge, we propose TraceST, a trust-guided reference-conditioned framework for robust cell-level ST annotation across tissues and platforms. The core of TraceST is a layer-wise reference-conditioned style-transfer module coupled with a trust-guided graph reinforcement policy. The former combines matched scRNA-seq content prototypes with ST-specific style representations to generate target-compatible features, whereas the latter uses classifier evidence and trusted-neighborhood support to curate candidate pseudo-labels. A spatial graph neural network (GNN) annotator then learns from the curated supervision to produce final cell-type predictions. Extensive benchmarks on seven paired scRNA-seq and cell-level ST datasets spanning CosMx SMI, Xenium, and MERFISH demonstrate that TraceST sets a new state of the art for reference-guided cell-level ST annotation, outperforming representative baselines in overall annotation quality and spatial neighborhood preservation.

## Overview

TraceST is a trust-guided reference-conditioned framework for single-cell spatial transcriptomics annotation. This repository includes the TraceST implementation and a self-contained reproduction case for the Lung9_1 experiment, with a fixed experiment configuration, processed reference and target AnnData objects, and an executable evaluation notebook.

![TraceST](fig1.png)
**Figure 1:** TraceST transfers cell-type knowledge from annotated scRNA-seq references to unlabeled cell-level spatial transcriptomics data and produces spatially resolved cell-type annotations.

![TraceST](fig2.png)
**Figure 2:** Overview of TraceST. Reference-conditioned style transfer combines matched scRNA-seq content prototypes with ST-specific style to generate spatial features. A trust-guided graph policy then curates pseudo-labels using classifier evidence and trusted-neighbor support, after which a spatial GNN produces final cell-type annotations.

## Package layout

```text
Code_and_Data/
|-- README.md
|-- requirements.txt
|-- TraceST.py
|-- model.py
|-- preprocess.py
|-- utils.py
|-- __init__.py
|-- assets/
|   `-- fig2.png
|-- configs/
|   `-- Lung9_1.yaml
|-- data/
|   |-- NSCLC_9_1_reference.h5ad
|   `-- NSCLC_9_1_target.h5ad
`-- notebooks/
    `-- Demo_Lung9_1.ipynb
```

The source files contain the pipeline controller, neural network modules, AnnData loading and spatial graph construction, loss functions, and reproducibility utilities. All paths used by the released experiment are relative to this directory.

## Environment

The dependency specification targets the following tested setup:

| Component         | Version                |
| ----------------- | ---------------------- |
| Python            | 3.10.19                |
| CUDA              | 12.1                   |
| PyTorch           | 2.1.2                  |
| PyTorch Geometric | 2.7.0                  |
| Reference GPU     | NVIDIA RTX 3090, 24 GB |

Create an isolated environment from the package root:

```bash
conda create -n tracest python=3.10.19 pip -y
conda activate tracest
python -m pip install -r requirements.txt
```

The released YAML sets `device: cuda`; an NVIDIA CUDA GPU is therefore required for the unmodified experiment. The AnnData matrices are stored as compressed CSR matrices to reduce archive size, but the current loader materializes them as dense arrays during execution.

`requirements.txt` installs the model dependencies and Jupyter kernel support. A Jupyter-compatible frontend, such as Jupyter Notebook, JupyterLab, or the VS Code notebook interface, is also required to open the demo.

## Data and evaluation protocol

All data used in this work are available at:  https://zenodo.org/records/20608538

| File                            | Role                           |        Shape | Observation fields                                    |
| ------------------------------- | ------------------------------ | -----------: | ----------------------------------------------------- |
| `data/NSCLC_9_1_reference.h5ad` | Annotated scRNA-seq reference  | 49,467 x 952 | `obs["label"]`                                        |
| `data/NSCLC_9_1_target.h5ad`    | Spatial transcriptomics target | 85,904 x 952 | `obs["x"]`, `obs["y"]`; `obs["label"]` for evaluation |

The two AnnData objects contain the same ordered set of 952 genes. The packaged objects retain the complete prepared Lung9_1 reference and target data used by this demo; no region-of-interest or observation subsampling is applied. Their expression matrices are stored sparsely on disk without changing observation, feature, or coordinate order.

## Reproduce the Lung9_1 demo

The notebook intentionally uses paths relative to its own directory. Start the Jupyter kernel from `Code_and_Data/notebooks`:

```bash
cd Code_and_Data/notebooks
jupyter notebook Demo_Lung9_1.ipynb
```

Select the environment in which `requirements.txt` was installed, then choose **Restart Kernel and Run All Cells**. The notebook performs the following steps:

1. loads `configs/Lung9_1.yaml`;
2. trains the reference-conditioned style-transfer model and reference classifier;
3. curates spatial pseudo-labels with the trust-guided RL policy;
4. trains the spatial GraphSAGE annotator;
5. predicts one label for each of the 85,904 target observations;
6. reports Accuracy, Macro-F1, and MCC; and
7. visualizes predicted and ground-truth annotations with a shared color mapping.

##  Citing

TraceST: Reference-Conditioned Style Transfer with Trust-Guided Label Curation for Single-Cell Spatial Transcriptomics Annotation, AAAI 2027
