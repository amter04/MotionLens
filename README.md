# MotionLens — Analyse du mouvement vidéo

**De l'optical flow classique au deep learning.** Projet de soutenance (Angers, mai 2026), né sous le nom « Dance Hero ».

Le projet extrait des métriques de mouvement (répétitions, cadence, rythme, phases, trajectoire) à partir d'une simple vidéo, en comparant deux familles d'approches :

1. **Pipeline classique (OpenCV)** : flux optique Farnebäck et Lucas-Kanade, trackers CSRT / KCF, soustraction de fond MOG2, heatmaps de mouvement.
2. **Pipeline deep learning** : flux optique **RAFT**, suivi sémantique par **ViT**, profondeur monoculaire **MiDaS** (trajectoire pseudo-3D), tracking multi-objets **YOLOv8 + DeepSORT** et fusion multimodale.
3. **Squelette + DTW** : landmarks **MediaPipe BlazePose** et *Dynamic Time Warping* pour compter les répétitions malgré les variations de rythme.

Contribution originale : un **stride adaptatif** qui mesure la différence L1 médiane entre frames et saute les paires trop similaires, soit 2 à 8× moins de paires RAFT à calculer pour une précision équivalente.

📄 Rapport complet : [`docs/Rapport.pdf`](docs/Rapport.pdf) · 🎤 Présentation : [`docs/presentation_finale.pptx`](docs/presentation_finale.pptx)

---

## Structure du dépôt

```
MotionLens/
├── notebooks/        Notebooks principaux (démarche pas à pas)
├── src/              Scripts Python finaux (ligne de commande)
│   └── presentation/ Scripts de génération des vidéos de soutenance
├── RAFT/             Code RAFT officiel (princeton-vl, licence BSD-3)
├── models/           Poids des modèles (non versionnés)
├── data/
│   ├── videos/       Vidéos d'entrée
│   └── calibration/  Damier et calibration caméra
├── results/          Sorties générées (vidéos, figures, CSV)
├── web/              Applications HTML de visualisation
├── docs/             Rapport final, présentation, notes d'oral, docs des notebooks
└── archive/          Premiers essais, anciennes versions et brouillons de rapport
```

### Notebooks (`notebooks/`)

| Ordre | Notebook | Contenu | Doc |
|---|---|---|---|
| 1 | `analyse_video_opticalflow_notebook.ipynb` | Pipeline classique OpenCV | [docs/notebook_opticalflow.md](docs/notebook_opticalflow.md) |
| 2 | `analyse_video_raft_notebook.ipynb` | RAFT + ViT + MiDaS + DeepSORT | [docs/notebook_raft.md](docs/notebook_raft.md) |
| 3 | `notebook3_advanced.ipynb` | Analyses avancées | — |

> Les notebooks utilisent des chemins relatifs (`VIDEO_PATH = "ex4.mp4"`, `sys.path.insert(0, "RAFT/core")`). Depuis `notebooks/`, adapter la première cellule : `VIDEO_PATH = "../data/videos/ex4.mp4"` et `"../RAFT/core"`.

### Scripts (`src/`)

| Script | Rôle |
|---|---|
| `analyse_biomecanique.py` | Pipeline classique complet (flux optique, trackers, BGS, heatmap, dashboard) |
| `analyse_video_raft.py` | Pipeline deep learning complet (RAFT, ViT, MiDaS, DeepSORT, stride adaptatif) |
| `fusion_multimodale.py` | Fusion RAFT + MiDaS + ViT par objet DeepSORT |
| `raft_visualisation.py` | Visualisation des 4 étapes internes de RAFT |
| `analyse_skeleton_dtw.py` | Squelette MediaPipe + DTW, comptage de répétitions |
| `presentation/*.py` | Montages vidéo multi-panneaux pour la soutenance |

---

## Installation

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS : source venv/bin/activate)
pip install -r requirements.txt
```

> PyTorch ne supporte pas toujours la dernière version de Python : utiliser **Python 3.12**. Un GPU CUDA est recommandé pour RAFT, ViT et MiDaS.

### Modèles

Les poids ne sont pas inclus dans Git (voir [`models/README.md`](models/README.md)) :

```bash
cd RAFT && bash download_models.sh   # → RAFT/models/raft-sintel.pth
```

YOLOv8n, ViT et MiDaS sont téléchargés automatiquement au premier lancement.

---

## Utilisation

Lancer les scripts **depuis la racine du dépôt** (les chemins par défaut `RAFT/` et `RAFT/models/raft-sintel.pth` sont relatifs à la racine) :

```bash
# Pipeline classique
python src/analyse_biomecanique.py data/videos/exemple2.mp4 --output-dir results/biomecanique

# Pipeline deep learning (RAFT + ViT + MiDaS + DeepSORT)
python src/analyse_video_raft.py data/videos/ex4.mp4 --output-dir results/raft

# Fusion multimodale
python src/fusion_multimodale.py data/videos/ex4.mp4 --output-dir results/fusion

# Squelette + DTW (comptage de répétitions)
python src/analyse_skeleton_dtw.py "data/videos/biceps curls.mp4" --output-dir results/skeleton_dtw
```

Chaque script accepte `--help` pour la liste complète des options.

---

## Résultats

Les sorties obtenues pendant le projet sont dans [`results/`](results/) :

- `soutenance/` : une vidéo par méthode classique (Farnebäck, Lucas-Kanade, CSRT, KCF, heatmap, MOG2, multi-ROI, stride)
- `raft/` : comparaisons Farnebäck vs RAFT, étapes RAFT, profondeur, trajectoires 3D interactives (`.html`)
- `fusion/` : vidéo annotée DeepSORT + features fusionnées
- `skeleton_dtw/` : squelettes annotés, signaux, détection des répétitions par DTW
- `biomecanique/` : dashboard, heatmap, tracking
- `figures_interactives/` : figures Plotly du rapport

---

## Crédits

- **RAFT** : Teed & Deng, *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*, ECCV 2020, [princeton-vl/RAFT](https://github.com/princeton-vl/RAFT) (licence dans `RAFT/LICENSE`)
- **MiDaS** : Intel ISL · **ViT** : Google · **YOLOv8** : Ultralytics · **DeepSORT** : `deep-sort-realtime` · **MediaPipe** : Google

Auteur : Amine Terbouche
