# Modèles

Les poids ne sont pas versionnés (voir `.gitignore`). À placer ici ou à retélécharger :

| Fichier | Utilisation | Source |
|---|---|---|
| `yolov8n.pt` | Détection d'objets (DeepSORT) | Téléchargé automatiquement par `ultralytics` |
| `MOF_sintel.pth` | Poids de flux optique testés pendant le projet (non utilisés par le code final) | — |
| `../RAFT/models/raft-sintel.pth` | Poids RAFT (utilisés par défaut par les scripts) | `bash RAFT/download_models.sh` |

ViT (`google/vit-base-patch16-224`) et MiDaS (`intel-isl/MiDaS`, DPT_Hybrid) sont téléchargés automatiquement au premier lancement.
