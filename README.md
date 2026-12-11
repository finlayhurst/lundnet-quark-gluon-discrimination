# LundNet for Quark-Gluon Jet Discrimination

Code accompanying my UCL MSci Natural Sciences dissertation (PHAS0097, 2026): *Quark-Gluon Jet Discrimination with LundNet and ParT in ATLAS Dijet Events* (supervisor: Prof. Mario Campanelli).

> Note: Repository tidied after submission to remove scratch notebooks, cluster-specific paths, and leftover top-tagging files. The model, training, and evaluation logic is preserved as submitted.

## Overview

This project evaluates LundNet (a graph neural network operating on the Cambridge/Aachen declustering tree of the Lund Jet Plane) against the Particle Transformer (ParT) for quark-gluon jet discrimination in simulated ATLAS MC20 dijet events at $\sqrt{s} = 13\ \text{TeV}$ across four kinematic bins:

| Kinematic bin | $p_T$ range [GeV] | $|\eta|$ range | LundNet (AUC) | ParT (AUC) | Combiner (AUC) |
|---|---|---|---:|---:|---:|
| Central high $p_T$ | 160-1300 | 0-1.2 | 0.8295 | 0.8371 | 0.8381 |
| Central low $p_T$ | 0-160 | 0-1.2 | 0.7751 | 0.7747 | 0.7790 |
| Forward low $p_T$ | 0-160 | 3.2-4.5 | 0.6438 | 0.6882 | 0.6874 |
| Forward high $p_T$ | 160-1300 | 3.2-4.5 | 0.6760 | 0.7386 | 0.7352 |

In the central detector, a lightweight combiner trained on LundNet and ParT scores outperforms both models, showing that the Lund tree encodes complementary substructure information. In the forward calorimeter, where tracking coverage is absent, LundNet degrades relative to ParT. The repo also includes an exploratory hybrid quantum-classical variant (`QLundNet` in `tools/GNN_model_weight/quantum_layers.py`) built with PennyLane.

## Repository layout

- `Make_data_SRJ.py` / `preprocess_SRJ_CPU.py`: Build C/A Lund tree graphs (`torch_geometric.data.Data`) and 2D KDE kinematic reweighting from jet ntuples.
- `weight_ONLY_TRAINS_SRJ.py`: Train LundNet and QLundNet models on kinematic bins.
- `weight_ONLY_TRAINS_COMBINER_SRJ.py`: Train the two-score LundNet + ParT combiner network.
- `test_make_scores_SRJ.py` / `make_scores_combiner_SRJ.py`: Score held-out test jets.
- `tools/GNN_model_weight/`: Model architectures (`models.py`), PennyLane quantum EdgeConv layer (`quantum_layers.py`), and graph/data utilities (`utils_newdata.py`).
- `plotting/utils_plots_matplotlib.py`: Plotting helper used during preprocessing and training.
- `configs/`: YAML configuration templates for each pipeline stage (update input/output paths for your environment).
- `notebooks/`: Evaluation and plotting notebooks for the four reported kinematic bins (outputs stripped).
- `submit/`: Example Slurm submission scripts used on UCL's DIAS HEP cluster.

## Requirements & usage

Training and evaluation were run on UCL's DIAS HEP GPU cluster using PyTorch, PyTorch Geometric, PennyLane (for `QLundNet`), NumPy, SciPy, scikit-learn, and PyYAML. Update the data and checkpoint paths in the relevant YAML file under `configs/`, then run the pipeline stages in order:

```bash
python Make_data_SRJ.py configs/config_make_data_SRJ.yaml
python preprocess_SRJ_CPU.py configs/config_preprocess_SRJ.yaml
python weight_ONLY_TRAINS_SRJ.py configs/config_ONLY_TRAIN_SRJ.yaml
python test_make_scores_SRJ.py configs/config_make_scores_SRJ.yaml
```

The ATLAS MC20 dijet ntuples are not included in this repository.

## Acknowledgements & Licence

Built upon the LundNet architecture by Dreyer & Qu (2021, [fdreyer/LundNet](https://github.com/fdreyer/LundNet), GPL-3.0) and adapted from the `lundtoptagger` codebase by Jad Sardain and Toni Mlinarevic. Licensed under GPL-3.0.
