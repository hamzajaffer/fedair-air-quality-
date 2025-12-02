# FedAIR Model Description

## 1. Model Overview

- **Architecture**: CNN → GRU → Self-Attention → Dense head  
- **Input**: 24-hour sequence of engineered features (~52 dims) per station  
- **Output**: 24-hour PM2.5 forecast  
- **Components**:
  - 1D CNN stack with filters `[32, 64, 128]`, kernel size 3
  - 2-layer GRU (`hidden=128`, dropout=0.2)
  - Multi-head self-attention (`heads=8`, `embed_dim=128`)
  - Fully-connected projection to horizon length

Implementation lives in `models/fedair_client.py`. Server aggregation (FedAvg/FedProx) is implemented in `models/fedair_server.py`.

## 2. Training Configuration

| Parameter | Value | Location |
|-----------|-------|----------|
| Rounds | 50 (5 for quick test) | `utils/config.FEDERATED_CONFIG` |
| Clients per round | 5 | Config |
| Local epochs | 5 | Config |
| Batch size | 32 | Config |
| Optimizer | Adam (`lr=1e-3`, `weight_decay=1e-4`) | `fed_learning/federated_trainer.ClientTrainer` |
| Loss | MSE | same |

## 3. Producing Trained Weights

```bash
python training/train_federated.py
```

Artifacts:
- `models/global_model_round_<N>.pth` – checkpoint after round N
- `outputs/training_history.json` – per-round stats
- `outputs/training_curve.png` – visualization

Ensure MLflow (`mlflow ui --port 5000`) is running to capture metrics when desired.

## 4. Loading Models

Example (also used by `monitoring/monitor_api.py`):

```python
from models.fedair_client import create_client_model
from utils import config
import torch
from pathlib import Path

model_path = max(Path(config.MODEL_DIR).glob("global_model*.pth"), key=lambda p: p.stat().st_mtime)
model = create_client_model(config.CLIENT_CONFIG)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()
```

## 5. Versioning & Registry

- Register models in MLflow using `FederatedTrainer.save_model()`
- Tag releases with `fedair-global-v<version>` and store alongside evaluation JSON results
- Record metadata (rounds, config overrides) in `outputs/experiments/*.json`

## 6. Deployment Targets

| Target | Artifact | Notes |
|--------|----------|-------|
| Monitoring API | `global_model_latest.pth` | Loaded at startup; keep copy in `models/` |
| Dashboard (optional inference) | Same as API | Use CPU inference for Streamlit |
| Edge client | Quantized or pruned variant | Start from `smaller_model` experiment |

---

_Update this file whenever hyperparameters change or new checkpoints are promoted._ 


