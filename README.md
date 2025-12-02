# FedAIR: Federated Air Quality Forecasting System

An end-to-end machine learning system for air quality forecasting using federated learning, based on the research paper:

**"FedAIR: Federated Air Quality Forecasting via Cross-Client Self-Attention and Spatiotemporal Modeling"**

## 🎯 Overview

This system implements a federated learning framework for predicting PM2.5 and other air quality metrics across 9 monitoring stations in Nanjing, China. The system enables collaborative model training without sharing raw data, preserving privacy while improving prediction accuracy.

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    FedAIR System                            │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐ │
│  │ Data         │    │ Data         │    │ Model        │ │
│  │ Ingestion    │───▶│ Preprocessing│───▶│ Architecture │ │
│  └──────────────┘    └──────────────┘    └──────────────┘ │
│         │                    │                    │         │
│         ▼                    ▼                    ▼         │
│  ┌──────────────────────────────────────────────────────┐  │
│  │         Federated Learning Engine                    │  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐          │  │
│  │  │ Client 1  │  │ Client 2 │  │ Client N │          │  │
│  │  └────┬──────┘  └────┬──────┘  └────┬──────┘          │  │
│  │       │              │              │                 │  │
│  │       └──────────────┼──────────────┘                 │  │
│  │                      ▼                                 │  │
│  │              ┌──────────────┐                         │  │
│  │              │   Server     │                         │  │
│  │              │ Aggregation  │                         │  │
│  │              └──────────────┘                         │  │
│  └──────────────────────────────────────────────────────┘  │
│         │                    │                    │         │
│         ▼                    ▼                    ▼         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐ │
│  │ Monitoring   │    │  Drift       │    │  Dashboard   │ │
│  │  & API       │    │ Detection    │    │  (Streamlit) │ │
│  └──────────────┘    └──────────────┘    └──────────────┘ │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
MlOps_Project/
├── data_ingestion/          # Data loading and streaming
│   ├── ingest_stream.py
│   └── node_simulator.py
├── data_preprocessing/       # Data cleaning and feature engineering
│   ├── preprocess.py
│   └── feature_engineering.py
├── models/                  # FedAIR model architectures
│   ├── fedair_client.py
│   └── fedair_server.py
├── fed_learning/            # Federated learning engine
│   ├── federated_trainer.py
│   └── aggregator.py
├── training/                # Training pipeline
│   └── train_federated.py
├── monitoring/              # Monitoring and drift detection
│   ├── monitor_api.py
│   └── drift_detector.py
├── dashboard/                # Streamlit dashboards
│   ├── health_dashboard.py
│   └── citizen_dashboard.py
├── mlops_pipeline/          # MLOps infrastructure
│   ├── docker/
│   │   └── Dockerfile
│   └── k8s/
│       └── deployment.yaml
├── utils/                   # Utilities and configuration
│   └── config.py
├── .github/workflows/        # CI/CD pipelines
│   └── mlops_ci_cd.yaml
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (optional, for faster training)
- Docker and Kubernetes (for deployment)

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd MlOps_Project
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Configure data path**
Update `utils/config.py` to point to your dataset location:
```python
DATA_ROOT = Path(r"C:\Users\zayan\Downloads\kvgwcrbjm3-1\kvgwcrbjm3-1\pollutant\pollutant")
```

### Running the System

#### 1. Federated Training
```bash
python training/train_federated.py
```

This will:
- Load and preprocess data from all 9 stations
- Train federated models using FedAIR architecture
- Evaluate on test set
- Save models and generate training curves

#### 2. Monitoring API
```bash
python -m uvicorn monitoring.monitor_api:app --host 0.0.0.0 --port 8000
```

Access the API at `http://localhost:8000`

#### 3. Health Authority Dashboard
```bash
streamlit run dashboard/health_dashboard.py
```

#### 4. Citizen Dashboard
```bash
streamlit run dashboard/citizen_dashboard.py
```

## 📊 Dataset

The system uses the **Hourly Air Pollution Data — Nanjing (9 Stations)** dataset from Mendeley Data, containing:

- **9 monitoring stations**: CCM, MGQ, OTZX, PK, RJL, SXL, XLDXC, XWH, ZHM
- **Features**: PM2.5, PM10, NO2, O3, CO, SO2, AQI
- **Temporal resolution**: Hourly
- **Time period**: 2017-2020 (varies by station)

Each station's data is treated as a separate federated client.

## 🧠 Model Architecture

### FedAIR Client Model

The client model consists of:

1. **1D CNN Layers**: Extract temporal features from input sequences
2. **GRU Layers**: Model temporal dependencies
3. **Self-Attention Layer**: Cross-client attention mechanism
4. **Output Head**: Predicts PM2.5 for future 24 hours

### FedAIR Server

The server implements:

1. **FedAvg/FedProx Aggregation**: Weighted averaging of client models
2. **Global Attention Fusion**: Fuses client embeddings using self-attention
3. **Secure Aggregation**: Optional differential privacy support

## 🔄 Federated Learning Process

1. **Initialization**: Server initializes global model
2. **Client Selection**: Randomly select subset of clients per round
3. **Local Training**: Each client trains on local data
4. **Aggregation**: Server aggregates model updates
5. **Distribution**: Updated global model sent to clients
6. **Evaluation**: Periodic evaluation on validation set

## 📈 Features

### Data Preprocessing
- Missing value handling (interpolation, forward/backward fill)
- Per-node normalization (preserves local distributions)
- Temporal feature engineering (hour, day, month, cyclical encoding)
- Lag features (1h, 3h, 6h, 12h, 24h)
- Sliding window sequence generation

### Drift Detection
- **KL Divergence**: Detects distribution shifts
- **ADWIN**: Adaptive windowing for concept drift
- Automatic retraining triggers

### Monitoring
- Real-time PM2.5 predictions via REST API
- Latency monitoring
- Model accuracy tracking
- Prometheus/Grafana integration

### Dashboards
- **Health Authority Dashboard**: Pollution heatmaps, risk scores, forecasts, alerts
- **Citizen Dashboard**: Personalized alerts, historical trends, recommendations

## 🐳 Docker Deployment

### Build Docker Image
```bash
docker build -t fedair-server -f mlops_pipeline/docker/Dockerfile .
```

### Run Container
```bash
docker run -p 8000:8000 -v $(pwd)/models:/app/models fedair-server
```

## ☸️ Kubernetes Deployment

### Deploy to Kubernetes
```bash
kubectl apply -f mlops_pipeline/k8s/deployment.yaml
```

### Check Status
```bash
kubectl get pods -n fedair
kubectl get services -n fedair
```

## 🔧 Configuration

All configuration is centralized in `utils/config.py`:

- **Dataset paths**: Data location and station names
- **Model architecture**: CNN filters, GRU hidden size, attention dimensions
- **Federated learning**: Number of rounds, clients per round, local epochs
- **Training**: Batch size, learning rate, device
- **Drift detection**: Thresholds and methods
- **MLOps**: MLflow tracking URI, Docker/K8s settings

## 📊 MLflow Integration

The system uses MLflow for experiment tracking:

1. **Start MLflow server**:
```bash
mlflow ui --port 5000
```

2. **View experiments**: Navigate to `http://localhost:5000`

3. **Tracked metrics**:
   - Training loss per round
   - Validation MAE/RMSE
   - Client participation
   - Model versions

## 🧪 Testing

Run tests:
```bash
pytest tests/ -v
```

## 📝 CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/mlops_ci_cd.yaml`) includes:

- **Test**: Unit tests and linting
- **Build**: Docker image creation
- **Train**: Scheduled federated training
- **Deploy**: Kubernetes deployment
- **Monitor**: Model performance monitoring

## 🔍 Monitoring Endpoints

### Health Check
```bash
curl http://localhost:8000/health
```

### Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "station": "CCM",
    "features": [[...24 feature vectors...]]
  }'
```

### Metrics
```bash
curl http://localhost:8000/metrics
```

### Prometheus Metrics
```bash
curl http://localhost:8000/prometheus/metrics
```

## 🎓 Methodology

This implementation follows the FedAIR paper methodology:

1. **Cross-Client Self-Attention**: Enables clients to learn from each other's patterns
2. **Spatiotemporal Modeling**: CNN + GRU for temporal feature extraction
3. **Federated Aggregation**: FedAvg with optional FedProx for non-IID data
4. **Global Attention Fusion**: Server-side attention for embedding fusion

## 📚 References

- **FedAIR Paper**: "FedAIR: Federated Air Quality Forecasting via Cross-Client Self-Attention and Spatiotemporal Modeling"
- **Dataset**: Hourly Air Pollution Data — Nanjing (9 Stations) from Mendeley Data

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

[Specify your license here]

## 👥 Authors

[Your name/team]

## 🙏 Acknowledgments

- Nanjing air quality monitoring stations
- Mendeley Data for dataset
- FedAIR research paper authors

---

For detailed documentation, see the inline code comments and docstrings in each module.

