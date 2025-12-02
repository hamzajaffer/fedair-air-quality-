# FedAIR Project - Detailed Review

## Executive Summary

**FedAIR** is a **production-ready, end-to-end MLOps system** that uses **Federated Learning** to predict air quality (specifically PM2.5 levels) across 9 monitoring stations in Nanjing, China. The system enables multiple stations to collaboratively train a machine learning model **without sharing their raw data**, preserving privacy while improving prediction accuracy through collective learning.

---

## 🎯 Core Problem & Solution

### The Problem

**Traditional Approach:**
- To train a good air quality prediction model, you'd typically need to:
  1. Collect all data from all 9 stations to a central server
  2. Train a single model on the combined dataset
  3. Deploy the model for predictions

**Issues with Traditional Approach:**
- ❌ **Privacy Concerns**: Stations may not want to share sensitive air quality data
- ❌ **Data Regulations**: GDPR, data sovereignty laws prevent data sharing
- ❌ **Network Costs**: Transferring large datasets is expensive
- ❌ **Single Point of Failure**: Centralized data storage is risky
- ❌ **Non-IID Data**: Each station has different pollution patterns (urban vs. industrial areas)

### The Solution: Federated Learning

**FedAIR's Approach:**
- ✅ **Data Stays Local**: Each station keeps its data on-site
- ✅ **Collaborative Training**: Stations train models locally, then share only model updates (not data)
- ✅ **Privacy Preserved**: Raw data never leaves the stations
- ✅ **Better Accuracy**: Model learns from all stations' patterns without seeing their data
- ✅ **Distributed**: No single point of failure

---

## 🏗️ System Architecture Overview

The system follows a **complete MLOps pipeline** from data ingestion to deployment:

```
┌─────────────────────────────────────────────────────────────┐
│                    FedAIR System                            │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  [Data Sources]                                              │
│  9 Monitoring Stations (CCM, MGQ, OTZX, PK, RJL, SXL, etc.) │
│         │                                                     │
│         ▼                                                     │
│  [Data Ingestion]                                            │
│  - Load CSV files per station                                │
│  - Simulate federated nodes                                  │
│  - Stream data in batches                                    │
│         │                                                     │
│         ▼                                                     │
│  [Data Preprocessing]                                        │
│  - Handle missing values (interpolation)                      │
│  - Normalize per station (preserve local distributions)       │
│  - Create temporal features (hour, day, month)                │
│  - Create lag features (1h, 3h, 6h, 12h, 24h ago)            │
│  - Build sequences (24h input → 24h output)                   │
│         │                                                     │
│         ▼                                                     │
│  [Federated Learning Engine]                                 │
│  ┌─────────────────────────────────────────────┐            │
│  │  Round 1, 2, 3, ... N:                       │            │
│  │                                               │            │
│  │  1. Server selects 5 random stations        │            │
│  │  2. Server sends global model to stations    │            │
│  │  3. Each station trains locally (5 epochs)   │            │
│  │  4. Stations send model updates to server    │            │
│  │  5. Server aggregates updates (FedAvg)       │            │
│  │  6. Server creates new global model          │            │
│  │  7. Repeat for next round                    │            │
│  └─────────────────────────────────────────────┘            │
│         │                                                     │
│         ▼                                                     │
│  [Model Evaluation]                                           │
│  - Test on held-out test set                                 │
│  - Calculate MAE, RMSE per station                            │
│  - Generate training curves                                   │
│         │                                                     │
│         ▼                                                     │
│  [Deployment & Monitoring]                                    │
│  - FastAPI service for real-time predictions                  │
│  - Drift detection (KL divergence, ADWIN)                     │
│  - Streamlit dashboards (Health Authority + Citizens)         │
│  - MLflow experiment tracking                                │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Detailed Component Breakdown

### 1. Data Ingestion System

**Purpose**: Load and simulate federated learning nodes

**Components**:
- **`node_simulator.py`**: 
  - Loads 9 CSV files (one per monitoring station)
  - Each station becomes a "federated client"
  - Provides data access per station
  - Returns metadata (record counts, date ranges)

- **`ingest_stream.py`**:
  - Simulates streaming data ingestion
  - Creates batches for federated learning
  - Sorts data by timestamp
  - Logs ingestion events

**Key Features**:
- ✅ Handles 9 different stations with different data sizes
- ✅ Simulates real-world federated scenario
- ✅ Supports streaming/batch processing

---

### 2. Data Preprocessing

**Purpose**: Clean, normalize, and prepare data for training

**Components**:

#### `preprocess.py`:
- **Missing Value Handling**: 
  - Interpolation (linear)
  - Forward fill / backward fill
  - Ensures no NaN values remain

- **Per-Node Normalization**:
  - **Critical for Federated Learning**: Each station gets its own scaler
  - Why? Different stations have different pollution levels:
    - Urban station: PM2.5 ~50-100 µg/m³
    - Industrial station: PM2.5 ~100-200 µg/m³
  - Normalizing per station preserves these local characteristics
  - Prevents one station's scale from dominating others

- **Train/Val/Test Split**:
  - 70% train, 15% validation, 15% test
  - **Temporal split** (no shuffling) to preserve time order
  - Each station gets its own splits

#### `feature_engineering.py`:
- **Temporal Features**:
  - Hour of day (0-23)
  - Day of week (0-6)
  - Month (1-12)
  - Is weekend (0/1)
  - **Cyclical encoding**: sin/cos transforms for hour, day, month
    - Why? Hour 23 and hour 0 are close (cyclical pattern)
    - sin(2π * hour / 24) captures this

- **Lag Features**:
  - For each pollutant (PM2.5, PM10, NO2, etc.):
    - Value 1 hour ago
    - Value 3 hours ago
    - Value 6 hours ago
    - Value 12 hours ago
    - Value 24 hours ago
  - Captures short-term dependencies

- **Rolling Statistics** (optional):
  - Rolling mean, std, max, min over 3h, 6h, 12h, 24h windows
  - Captures trends and volatility

- **Sequence Building**:
  - Creates sliding windows:
    - **Input**: 24 hours of historical data (features)
    - **Output**: 24 hours of future PM2.5 predictions
  - Format: (batch_size, 24, n_features) → (batch_size, 24)

**Result**: ~52 features per timestep (7 original + 11 temporal + 35 lag features)

---

### 3. Model Architecture (FedAIR)

**Purpose**: Neural network that predicts PM2.5 for next 24 hours

#### Client Model (`fedair_client.py`)

**Architecture**:
```
Input: (batch_size, 24 hours, 52 features)
    │
    ▼
[1D CNN Layers]
- Filter sizes: [32, 64, 128]
- Kernel size: 3
- Purpose: Extract local temporal patterns (hourly variations)
    │
    ▼
[GRU Layers]
- Hidden size: 128
- Layers: 2
- Purpose: Model long-term dependencies (daily patterns)
    │
    ▼
[Self-Attention Layer]
- Heads: 8
- Dimension: 128
- Purpose: Focus on important time steps, cross-client attention
    │
    ▼
[Output Head]
- Linear layers: 128 → 64 → 24
- Purpose: Predict PM2.5 for next 24 hours
    │
    ▼
Output: (batch_size, 24) - PM2.5 predictions
```

**Why This Architecture?**
- **CNN**: Captures local patterns (e.g., morning rush hour pollution spike)
- **GRU**: Captures long-term dependencies (e.g., weekly patterns)
- **Self-Attention**: Allows model to focus on important time steps (e.g., sudden pollution events)
- **Multi-step prediction**: Predicts entire day ahead (practical for planning)

#### Server Model (`fedair_server.py`)

**Purpose**: Aggregate client models into a global model

**Aggregation Methods**:

1. **FedAvg (Federated Averaging)**:
   ```
   Global Model = Σ (Client Model_i × Weight_i)
   ```
   - Weights based on data size or uniform
   - Most common federated learning algorithm
   - Simple and effective

2. **FedProx**:
   ```
   Global Model = FedAvg + μ × (Client Model - Global Model)
   ```
   - Adds "proximal term" to prevent clients from diverging too much
   - Better for non-IID data (when stations have different patterns)
   - Helps convergence when data distributions differ

**Global Attention Fusion**:
- Server uses self-attention to fuse client embeddings
- Learns relationships between different stations
- Enables cross-station knowledge transfer

---

### 4. Federated Learning Engine

**Purpose**: Orchestrate the federated training process

#### How Federated Learning Works:

**Round 1:**
1. Server initializes a global model (random weights)
2. Server selects 5 random stations (out of 9)
3. Server sends global model to selected stations
4. Each station:
   - Receives global model
   - Trains on local data for 5 epochs
   - Computes model updates (gradients/weights)
   - Sends updated model back to server
5. Server aggregates all 5 models using FedAvg
6. Server creates new global model
7. Server evaluates on validation set

**Round 2, 3, ... N:**
- Repeat with updated global model
- Different stations may be selected
- Model improves over rounds

**Key Features**:
- ✅ **Client Selection**: Random selection each round (5 out of 9)
- ✅ **Local Training**: Each client trains independently
- ✅ **Secure Aggregation**: Optional differential privacy
- ✅ **MLflow Tracking**: All metrics logged to MLflow
- ✅ **Early Stopping**: Stops if validation doesn't improve

#### Files:

**`federated_trainer.py`**:
- Manages federated rounds
- Coordinates client training
- Handles model distribution
- Logs metrics to MLflow
- Evaluates global model

**`aggregator.py`**:
- Implements FedAvg/FedProx aggregation
- Handles secure aggregation (optional DP)
- Manages model synchronization

---

### 5. Training Pipeline

**Purpose**: End-to-end orchestration of the entire training process

**Flow**:
1. **Data Preparation**:
   - Load all 9 stations
   - Preprocess each station
   - Engineer features
   - Create sequences
   - Split train/val/test

2. **Model Initialization**:
   - Create server and aggregator
   - Initialize global model
   - Set up MLflow tracking

3. **Federated Training Loop**:
   - For each round (1 to N):
     - Select clients
     - Distribute global model
     - Train clients locally
     - Aggregate models
     - Evaluate on validation set
     - Log to MLflow
     - Early stopping check

4. **Evaluation**:
   - Test on held-out test set
   - Calculate MAE, RMSE per station
   - Generate overall metrics

5. **Saving**:
   - Save trained models
   - Save training history (JSON)
   - Generate training curves (plots)
   - Log to MLflow model registry

---

### 6. Monitoring & Drift Detection

**Purpose**: Monitor model performance and detect data distribution shifts

#### Drift Detection (`drift_detector.py`):

**KL Divergence Detector**:
- Compares current data distribution to reference distribution
- Uses Kullback-Leibler divergence
- Detects when data distribution changes significantly
- Triggers retraining if threshold exceeded

**ADWIN (Adaptive Windowing)**:
- Monitors mean and variance changes
- Automatically adjusts window size
- Detects concept drift in real-time

**Why Important?**
- Air quality patterns change over time:
  - Seasonal changes (winter vs. summer)
  - New pollution sources
  - Policy changes
- Model performance degrades if data distribution shifts
- Automatic retraining when drift detected

#### Monitoring API (`monitor_api.py`):

**FastAPI Service**:
- **Endpoint**: `POST /predict`
  - Input: Station name + 24h feature sequence
  - Output: 24h PM2.5 predictions
  - Latency tracking

- **Endpoint**: `GET /health`
  - Service health check
  - Model availability

- **Endpoint**: `GET /metrics`
  - Model performance metrics
  - Prediction statistics

- **Endpoint**: `GET /prometheus/metrics`
  - Prometheus-compatible metrics
  - For Grafana dashboards

**Features**:
- Model caching for fast inference
- Prediction history logging
- Latency monitoring
- Error handling

---

### 7. Dashboards

**Purpose**: Visual interfaces for different user types

#### Health Authority Dashboard (`health_dashboard.py`):

**Features**:
- **Real-time Metrics**: PM2.5, PM10, AQI, Risk Level
- **Pollution Heatmap**: Visualize pollution across all 9 stations
- **Forecasts**: 24h/48h PM2.5 predictions
- **Anomaly Alerts**: Highlights stations with high pollution
- **Station Comparison**: Compare multiple stations
- **Auto-refresh**: Updates every 5 minutes

**Use Cases**:
- Monitor air quality across city
- Identify high-risk areas
- Plan public health interventions
- Issue air quality alerts

#### Citizen Dashboard (`citizen_dashboard.py`):

**Features**:
- **Personalized Alerts**: Alerts based on location/preferences
- **Historical Trends**: View pollution trends over time
- **Daily Patterns**: Hourly patterns (when is air quality worst?)
- **Recommendations**: Health recommendations based on air quality
- **Station Comparison**: Compare nearby stations

**Use Cases**:
- Check air quality before outdoor activities
- Understand pollution patterns
- Make informed health decisions

---

### 8. MLOps Infrastructure

**Purpose**: Production deployment and automation

#### Docker (`mlops_pipeline/docker/Dockerfile`):
- Containerizes the monitoring API
- Includes all dependencies
- Ready for deployment

#### Kubernetes (`mlops_pipeline/k8s/deployment.yaml`):
- Orchestrates services:
  - Federated server
  - Monitoring API
  - Dashboards
- Auto-scaling
- Load balancing
- Health checks

#### CI/CD (`.github/workflows/mlops_ci_cd.yaml`):
- Automated testing
- Docker image building
- Kubernetes deployment
- Model retraining triggers

#### MLflow Integration:
- Experiment tracking
- Model versioning
- Hyperparameter comparison
- Metrics visualization
- Model registry

---

## 🔄 Complete Workflow Example

### Scenario: Training a New Model

1. **Data Collection**:
   - System loads 9 CSV files from monitoring stations
   - Each file contains hourly air quality data (PM2.5, PM10, NO2, O3, CO, SO2, AQI)
   - Data spans multiple years (2017-2020)

2. **Preprocessing**:
   - Missing values filled (interpolation)
   - Each station normalized separately
   - Temporal features created (hour, day, month, cyclical)
   - Lag features created (1h, 3h, 6h, 12h, 24h)
   - Sequences built (24h input → 24h output)
   - Split into train/val/test (70/15/15)

3. **Federated Training** (5 rounds, 5 clients per round):
   
   **Round 1**:
   - Server selects: CCM, MGQ, OTZX, PK, RJL
   - Each station trains locally for 5 epochs
   - Stations send model updates
   - Server aggregates: `Global Model = (CCM + MGQ + OTZX + PK + RJL) / 5`
   - Validation RMSE: 12.5

   **Round 2**:
   - Server selects: SXL, XLDXC, XWH, ZHM, CCM (different mix)
   - Each station trains on updated global model
   - Server aggregates again
   - Validation RMSE: 11.8 (improved!)

   **Round 3-5**: Continue improving...

4. **Evaluation**:
   - Test on held-out test set
   - Overall RMSE: 10.5 µg/m³
   - Per-station RMSE: CCM=9.2, MGQ=11.1, ...

5. **Deployment**:
   - Model saved to `models/global_model.pth`
   - Monitoring API loads model
   - Dashboards connect to API
   - System ready for predictions

6. **Monitoring**:
   - API receives prediction requests
   - Drift detector monitors incoming data
   - If drift detected → trigger retraining

---

## 📈 Key Metrics & Performance

### Model Performance:
- **Target**: Predict PM2.5 for next 24 hours
- **Metrics**: MAE (Mean Absolute Error), RMSE (Root Mean Squared Error)
- **Evaluation**: Per-station and overall metrics

### Federated Learning Metrics:
- **Communication Rounds**: 5-100 (configurable)
- **Clients per Round**: 5 out of 9 (configurable)
- **Local Epochs**: 5 per round
- **Convergence**: Monitored via validation RMSE

### System Metrics:
- **Prediction Latency**: <100ms (target)
- **API Uptime**: Monitored via health checks
- **Drift Detection**: KL divergence threshold = 0.1

---

## 🔐 Privacy & Security

### Privacy Preserved:
- ✅ **Raw data never leaves stations**: Only model updates shared
- ✅ **Differential Privacy**: Optional noise addition
- ✅ **Secure Aggregation**: Cryptographic aggregation (simulated)
- ✅ **No Data Centralization**: Each station keeps its data

### Security Features:
- Secure model transmission
- Authentication for API endpoints
- Encrypted communication (in production)

---

## 🎓 Research Foundation

**Based on**: "FedAIR: Federated Air Quality Forecasting via Cross-Client Self-Attention and Spatiotemporal Modeling"

**Key Contributions**:
1. **Cross-Client Self-Attention**: Enables clients to learn from each other's patterns
2. **Spatiotemporal Modeling**: CNN + GRU for temporal feature extraction
3. **Federated Aggregation**: FedAvg/FedProx for model aggregation
4. **Global Attention Fusion**: Server-side attention for embedding fusion

---

## 🚀 Production Readiness

### What Makes It Production-Ready:

1. **Complete MLOps Pipeline**:
   - Data ingestion → Training → Deployment → Monitoring
   - Automated retraining triggers
   - Model versioning

2. **Scalability**:
   - Docker containerization
   - Kubernetes orchestration
   - Horizontal scaling support

3. **Monitoring**:
   - Real-time API monitoring
   - Drift detection
   - Performance metrics
   - Health checks

4. **User Interfaces**:
   - REST API for programmatic access
   - Streamlit dashboards for visualization
   - MLflow UI for experiment tracking

5. **Documentation**:
   - Comprehensive README
   - Code comments
   - Deployment guides
   - API documentation

---

## 📊 Data Flow Summary

```
9 CSV Files (Stations)
    ↓
Node Simulator (9 Federated Clients)
    ↓
Preprocessing (Per-Station Normalization)
    ↓
Feature Engineering (Temporal + Lag Features)
    ↓
Sequence Building (24h → 24h)
    ↓
Federated Training (5 Rounds, 5 Clients/Round)
    ↓
Model Aggregation (FedAvg/FedProx)
    ↓
Global Model
    ↓
Evaluation (Test Set)
    ↓
Deployment (FastAPI + Dashboards)
    ↓
Monitoring (Drift Detection + Metrics)
```

---

## 🎯 Use Cases

### 1. Public Health Monitoring
- Health authorities monitor city-wide air quality
- Issue alerts when pollution exceeds thresholds
- Plan interventions based on forecasts

### 2. Citizen Awareness
- Citizens check air quality before outdoor activities
- Receive personalized health recommendations
- Understand pollution patterns in their area

### 3. Research
- Study air quality patterns across stations
- Compare different prediction models
- Analyze federated learning effectiveness

### 4. Policy Making
- Evaluate impact of pollution control policies
- Identify pollution hotspots
- Plan monitoring station locations

---

## 🔧 Technical Stack

- **Language**: Python 3.9+
- **ML Framework**: PyTorch
- **API**: FastAPI
- **Dashboards**: Streamlit
- **Tracking**: MLflow
- **Deployment**: Docker, Kubernetes
- **Monitoring**: Prometheus, Grafana (integration ready)
- **Data**: Pandas, NumPy
- **Visualization**: Plotly, Matplotlib

---

## 📝 Key Files Summary

| File | Purpose |
|------|---------|
| `data_ingestion/node_simulator.py` | Simulates 9 federated nodes |
| `data_preprocessing/preprocess.py` | Cleans and normalizes data |
| `data_preprocessing/feature_engineering.py` | Creates temporal/lag features |
| `models/fedair_client.py` | Client neural network model |
| `models/fedair_server.py` | Server aggregation logic |
| `fed_learning/federated_trainer.py` | Federated training orchestration |
| `fed_learning/aggregator.py` | Model aggregation |
| `training/train_federated.py` | End-to-end training pipeline |
| `monitoring/drift_detector.py` | Data drift detection |
| `monitoring/monitor_api.py` | FastAPI prediction service |
| `dashboard/health_dashboard.py` | Health authority dashboard |
| `dashboard/citizen_dashboard.py` | Citizen dashboard |
| `utils/config.py` | Centralized configuration |

---

## 🎉 Summary

**FedAIR** is a **complete, production-ready federated learning system** that:

1. **Predicts air quality** (PM2.5) for 24 hours ahead
2. **Uses federated learning** to train collaboratively without sharing data
3. **Preserves privacy** - raw data never leaves stations
4. **Provides real-time predictions** via REST API
5. **Monitors model performance** and detects data drift
6. **Offers user-friendly dashboards** for different stakeholders
7. **Tracks experiments** with MLflow
8. **Deploys easily** with Docker/Kubernetes

The system demonstrates a **complete MLOps pipeline** from data ingestion to production deployment, with a focus on **privacy-preserving collaborative learning** for air quality forecasting.

