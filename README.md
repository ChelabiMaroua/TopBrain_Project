<div align="center">

# 🧠 TopBrain — Cerebrovascular Segmentation from 3D CTA

**Semantic segmentation of brain vessels with deep learning and a NoSQL (MongoDB) ETL pipeline**

*Master's thesis project · Surgical Vision Lab, Brigham and Women's Hospital – Harvard Medical School · supervised by Dr. Nazim Haouchine*

![Python](https://img.shields.io/badge/Python-3.10-ff69b4?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MONAI](https://img.shields.io/badge/MONAI-c471ed?style=flat-square)
![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=flat-square&logo=mongodb&logoColor=white)
![Dataset](https://img.shields.io/badge/dataset-TopBrain%20%2F%20MICCAI%202025-f7a1c4?style=flat-square)

<img src="docs/figures/3Darteries.png" width="85%"/>

</div>

This repository presents a research pipeline for semantic segmentation of brain vessels from 3D CTA images using deep learning, with a focus on the impact of integrating a NoSQL database (MongoDB) into the data and model pipeline. The project compares several model architectures (including hierarchical segmentation) and shows that a structured database for data management and ETL improves the performance and reproducibility of AI models in medical imaging.

**Key points:**
- Main research question: _Does integrating a database into the AI pipeline improve segmentation results for brain vessels?_
- 10 model/data configurations compared (UNet2D, UNet3D, nnU-Net, SwinUNETR) under 5-fold cross-validation on 25 patients.
- MongoDB-based storage and ETL lead to faster, more stable training and better scores.
- Ultra-thin vessels remain a major open challenge, identified as a topic for doctoral research.

## ✨ Highlights

| | |
|---|---|
| 🏆 Best binary segmentation | **nnU-Net + MongoDB binary storage — Dice 0.68 ± 0.03, IoU 0.57 ± 0.03** |
| 🩸 Hierarchical 41-class pipeline | **Dice 0.807** on the vertebro-basilar group (128×128×96, 8 GB GPU) |
| ⚡ Data loading per epoch | **28.06 s → 0.0014 s** with binary storage (≈ 19,800× faster) |

## Problem

Segmenting brain vessels is difficult because of:

- extreme class imbalance (41 vessel classes occupy ~0.3 % of the volume, background-to-vessel ratio > 300:1)
- high anatomical variability across patients
- thin structures and low local contrast

## Method Overview

- Automated ETL flows using MongoDB for data storage, annotation and experiment management (three storage strategies compared: raw NIfTI, polygons, binary buffers)
- Patch-based 3D training (PyTorch / MONAI), foreground oversampling and DiceCE loss
- A 3-stage hierarchical SwinUNETR cascade: binary vessels → 7 vascular families → 41 fine classes, with inter-stage weight transfer

<div align="center"><img src="docs/figures/pipeline_hierarchique.png" width="90%"/></div>

## 📊 Results

**Binary foreground segmentation, 5-fold cross-validation (mean ± std):**

| Model | Storage strategy | Dice FG | IoU FG | Combined |
|---|---|---|---|---|
| UNet2D | DirectFiles | 0.30 ± 0.04 | 0.24 ± 0.03 | 0.27 ± 0.04 |
| UNet2D | Polygons | 0.41 ± 0.05 | 0.33 ± 0.04 | 0.37 ± 0.05 |
| UNet2D | Binary | 0.37 ± 0.06 | 0.30 ± 0.05 | 0.34 ± 0.06 |
| UNet3D | DirectFiles | 0.44 ± 0.07 | 0.36 ± 0.06 | 0.40 ± 0.07 |
| UNet3D | Polygons | 0.49 ± 0.06 | 0.40 ± 0.05 | 0.45 ± 0.06 |
| UNet3D | Binary | 0.57 ± 0.05 | 0.47 ± 0.04 | 0.52 ± 0.05 |
| nnU-Net | DirectFiles | 0.61 ± 0.04 | 0.51 ± 0.04 | 0.56 ± 0.04 |
| nnU-Net | Polygons | 0.58 ± 0.05 | 0.48 ± 0.04 | 0.53 ± 0.05 |
| **nnU-Net** | **Binary** | **0.68 ± 0.03** | **0.57 ± 0.03** | **0.63 ± 0.03** |

<div align="center"><img src="docs/figures/comparaison_finale.png" width="85%"/></div>

**Hierarchical stage 2 (vascular families), fold 2 validation, 96-slice model:** mean Dice FG 0.292 ± 0.038; vertebro-basilar 0.807 ± 0.044; carotids 0.267 ± 0.059. Small families (MCA, ACA, PCA, communicating arteries) stay below 0.05, which is the main limitation of this work.

## 🖼️ Visual Outputs

<div align="center">
<img src="docs/figures/fig_vues_groupes_en.png" width="95%"/>
<br/><sub>Segmentation by anatomical group (axial, coronal, sagittal views)</sub>
<br/><br/>
<img src="docs/figures/KPI1.png" width="55%"/>
<br/><sub>Data loading time per epoch for the three storage strategies (log scale)</sub>
</div>

## Reproducibility

### 1) Environment

```powershell
python -m venv env_gpu
env_gpu\Scripts\activate
pip install -r requirements.txt
```

### 2) Data & DB setup

- Configure MongoDB credentials in `.env` (see `.env.example`).
- Main DB used in experiments: `TopBrain_DB`.

## Repository Layout

```text
TopBrain_Project/
|- 1_ETL/                 # Extract/Transform/Load pipeline
|- 2_data_augmentation/   # MONAI-based augmentation utilities
|- 3_Data_Partitionement/ # Fold definitions and split materialization
|- 4_Unet3D/              # Stage-1 training + core 3D model scripts
|- 5_HierarchicalSeg/
|  |- level1_families/    # Stage-2 family-level segmentation
|  |- level2_fine/        # Stage-3 fine-grained segmentation
|  |- checkpoints/
|- diagnose_stage1_recall.py
|- diagnose_level1_families.py
|- diagnose_level2_fine.py
|- results/               # Diagnostics and run reports
|- docs/                  # Method notes, experiment documentation, figures
```

## Tech Stack

Python · PyTorch · MONAI · NumPy / SciPy · nibabel · MongoDB + PyMongo · matplotlib · napari · Three.js

## Scientific Rigor Notes

- Fixed fold protocol via [3_Data_Partitionement/partition_materialized.json](3_Data_Partitionement/partition_materialized.json)
- Explicit diagnostics scripts for each stage
- Separate evaluation of global foreground performance and clinically relevant classes
- Hierarchical class definition tracked in [class_hierarchy.json](class_hierarchy.json)

## Roadmap

- Run full CV5 on Stage 3 and aggregate confidence intervals
- Improve rare-class sampling and loss reweighting on Level-2
- Topology-aware losses and metrics (clDice) for thin vessels — see [vessel-seg-metrics](https://github.com/ChelabiMaroua/vessel-seg-metrics)
- Add per-class calibration and uncertainty maps
- Package reproducible training/evaluation entry points under `src/`

## Disclaimer

This repository contains research code and experiment artifacts. Dataset access may be restricted depending on licensing and institutional rules.

---
<div align="center"><sub>Made with 💕 by <a href="https://github.com/ChelabiMaroua">Maroua Cerine Chelabi</a></sub></div>
