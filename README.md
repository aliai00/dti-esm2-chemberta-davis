# Drug-Target Interaction (DTI) Prediction using Dual-Tower ESM-2 & ChemBERTa

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-green.svg)](https://www.rdkit.org/)

## Overview
Predicting the binding affinity ($pK_d$) between small-molecule drugs and target proteins is a foundational task in computational drug discovery. This repository implements a compute-efficient **Dual-Tower Neural Network** for **Drug-Target Interaction (DTI)** prediction on the **DAVIS** kinase benchmark dataset (30,056 interactions across 68 drugs and 442 proteins).

To enable fast training on standard GPU hardware without sacrificing representational depth, we use **offline pre-computed embeddings** from pre-trained chemical and protein language models (**ChemBERTa** and **ESM-2**) fused with **ECFP4 Morgan fingerprints**.

---

## Architecture & Methodology
* **Drug Representation (1,792-D):** Concatenation of semantic SMILES embeddings from `seyonec/ChemBERTa-zinc-base-v1` (768-D) and RDKit Morgan circular fingerprints (`radius=2`, ECFP4, 1,024-D).
* **Protein Representation (320-D):** Mean-pooled sequence embeddings from `facebook/esm2_t6_8M_UR50D`.
* **Regularized Dual-Tower Encoders:** Separate encoders project drug and protein features into a shared 96-D latent space ($h_d, h_p$). To mitigate drug memorization on the 68 unique drugs, heavy dropout (`0.45 / 0.40`) is applied to the drug tower compared to the protein tower (`0.25`).
* **Interaction Fusion Layer:** Combines element-wise product ($h_d \odot h_p$), absolute difference ($\vert{}h_d - h_p\vert{}$), and sum ($h_d + h_p$) into a 288-D interaction vector fed to an MLP regression head.

---

## Evaluation Results (DAVIS Dataset)
Evaluated under strict **Cold-Drug** (unseen drugs) and **Cold-Target** (unseen proteins) splits:

| Evaluation Setting | Test Interactions | RMSE | Pearson $r$ | Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: |
| **Cold-Drug Split** (Baseline: ChemBERTa only) | 6,188 (14 unseen drugs) | 0.8733 | 0.3303 | 0.1883 |
| **Cold-Drug Split** (ChemBERTa + ECFP4 + Reg.) | 6,188 (14 unseen drugs) | **0.8423** | **0.4016** | **0.2785** |
| **Cold-Target Split** (ChemBERTa + ECFP4 + Reg.) | ~6,052 (89 unseen proteins) | **0.7584** | **0.6324** | **0.5477** |

---

## Repository Structure
```text
├── notebooks/
│   └── 01_DAVIS_Prep_and_Embeddings.ipynb
├── davis_pkd_distribution.png
├── dti_cold_splits_comparison.png
└── README.md
