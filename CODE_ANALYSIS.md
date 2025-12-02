# FedAIR Codebase Analysis

## Overview
This is a **Federated Learning System for Air Quality Forecasting** (FedAIR) that predicts PM2.5 levels across 9 monitoring stations in Nanjing, China. The system implements federated learning to train models collaboratively without sharing raw data, preserving privacy while improving prediction accuracy.

---

## System Architecture

The system follows a modular architecture with the following main components:

```
Data Ingestion → Data Preprocessing → Feature Engineering → 
Federated Learning (Client Training + Server Aggregation) → 
Model Evaluation → Monitoring & Dashboards
```

---

## File-by-File Analysis

### 1. Configuration Files

#### `utils/config.py`
**Purpose**: Centralized configuration for the entire system

**Key Configurations**:
- **Data Paths**: `DATA_ROOT` points to the dataset location (9 CSV files, one per station)
- **Stations**: 9 stations: CCM, MGQ, OTZX, PK, RJL, SXL, XLDXC, XWH, ZHM
- **Model Architecture**: 
  - Client model: CNN filters [32, 64, 128], GRU hidden size 128, attention heads 8
  - Server: FedAvg/FedProx aggregation methods
- **Federated Learning**: 5 rounds (configurable), 5 clients per round, 5 local epochs
- **Training**: Batch size 32, learning rate 0.001, device (CPU/CUDA)
- **Drift Detection**: KL divergence threshold 0.1, ADWIN delta 0.002
- **MLOps**: MLflow tracking URI, monitoring API port 8000

#### `utils/logger.py`
**Purpose**: Logging utility for consistent logging across modules
- Sets up file and console handlers
- Creates log files in `logs/` directory with timestamps

---

### 2. Data Ingestion Module

#### `data_ingestion/node_simulator.py`
**Purpose**: Simulates 9 federated learning nodes (one per monitoring station)

**Key Classes**:
- **`NodeSimulator`**: 
  - Loads CSV data for all 9 stations
  - Provides access to station-specific data
  - Returns metadata (record counts, date ranges, missing values)

**Functions**:
- `get_node_data(station)`: Returns DataFrame for a specific station
- `get_node_info()`: Returns metadata dictionary for all stations
- `create_node_batches()`: Creates JSON-serializable batches for federated learning

**How it works**:
1. On initialization, loads all 9 CSV files from `DATA_ROOT`
2. Each station becomes a "node" in the federated learning setup
3. Data is sorted by timestamp for temporal modeling

#### `data_ingestion/ingest_stream.py`
**Purpose**: Simulates streaming data ingestion for real-time scenarios

**Key Classes**:
- **`StreamingIngester`**: 
  - Streams data batches from all nodes in time order
  - Supports date filtering
  - Can simulate real-time delays
  - Logs ingestion timestamps

- **`BatchProcessor`**: 
  - Converts batch dictionaries to DataFrames
  - Validates batch structure

**How it works**:
1. Collects batches from all nodes
2. Sorts by timestamp
3. Yields batches one at a time (simulating real-time streaming)

---

### 3. Data Preprocessing Module

#### `data_preprocessing/preprocess.py`
**Purpose**: Cleans and normalizes data per node (preserving local distributions)

**Key Classes**:
- **`DataPreprocessor`**: 
  - Handles missing values (interpolation, forward/backward fill)
  - Normalizes data per station (each station gets its own scaler)
  - Splits data into train/val/test (70/15/15) per node
  - Saves/loads scalers for inference

**Key Methods**:
- `handle_missing_values()`: Uses interpolation or forward/backward fill
- `normalize_per_node()`: Creates separate scaler per station (important for federated learning - preserves local data distributions)
- `split_train_val_test()`: Temporal split (no shuffling to preserve time order)

**Why per-node normalization?**
- In federated learning, each node has different data distributions
- Normalizing per node preserves these local characteristics
- Prevents one station's scale from dominating others

#### `data_preprocessing/feature_engineering.py`
**Purpose**: Creates temporal and lag features for time series forecasting

**Key Classes**:
- **`FeatureEngineer`**: 
  - Creates temporal features: hour, day_of_week, month, is_weekend
  - Cyclical encoding: sin/cos transforms for hour, day, month (captures cyclical patterns)
  - Lag features: 1h, 3h, 6h, 12h, 24h for all features
  - Rolling statistics: mean, std, max, min over windows (3h, 6h, 12h, 24h)

- **`SequenceBuilder`**: 
  - Creates sliding window sequences for sequence-to-sequence modeling
  - Input: 24 hours of historical data
  - Output: 24 hours of future predictions

**Feature Engineering Pipeline**:
1. Extract temporal features from timestamps
2. Create lag features (past values)
3. Create rolling window statistics
4. Build sequences: (batch_size, 24, n_features) → (batch_size, 24) predictions

**Why these features?**
- Temporal features capture daily/weekly/monthly patterns
- Lag features capture short-term dependencies
- Rolling statistics capture trends and volatility

---

### 4. Model Architecture

#### `models/fedair_client.py`
**Purpose**: Implements the client-side neural network model

**Architecture**:
```
Input (24h × features) 
  → 1D CNN Layers (32, 64, 128 filters) [Temporal feature extraction]
  → GRU (128 hidden, 2 layers) [Temporal modeling]
  → Self-Attention (8 heads) [Cross-client attention]
  → Output Head [24h PM2.5 predictions]
```

**Key Classes**:
- **`SelfAttention`**: Multi-head self-attention mechanism
  - Enables the model to learn relationships across time steps
  - Uses query, key, value projections
  - Implements scaled dot-product attention

- **`FedAIRClient`**: Main client model
  - **CNN layers**: Extract local temporal patterns
  - **GRU**: Models long-term dependencies
  - **Self-attention**: Allows model to focus on important time steps
  - **Output head**: Predicts PM2.5 for next 24 hours

**Key Methods**:
- `forward()`: Standard forward pass for predictions
- `get_embeddings()`: Extracts embeddings for server-side fusion

**Why this architecture?**
- CNN captures local patterns (hourly variations)
- GRU captures long-term dependencies (daily patterns)
- Self-attention allows focusing on important time steps
- Multi-step prediction (24h ahead) for practical forecasting

#### `models/fedair_server.py`
**Purpose**: Implements server-side aggregation and global model management

**Key Classes**:
- **`GlobalAttentionFusion`**: 
  - Fuses client embeddings using multi-layer self-attention
  - Enables server to learn relationships between different stations

- **`FedAIRServer`**: 
  - Manages global model
  - Implements FedAvg (Federated Averaging) aggregation
  - Implements FedProx aggregation (adds proximal term for non-IID data)

**Aggregation Methods**:
1. **FedAvg**: Weighted average of client model parameters
   - Weights can be uniform or based on data sizes
   - Most common federated learning algorithm

2. **FedProx**: FedAvg + proximal term
   - Penalizes deviation from global model
   - Better for non-IID (non-identically distributed) data
   - Helps with convergence when clients have different data distributions

**How aggregation works**:
1. Server receives updated models from selected clients
2. Weights parameters by data size (or uniform)
3. Averages parameters to create new global model
4. Distributes global model back to clients

---

### 5. Federated Learning Engine

#### `fed_learning/aggregator.py`
**Purpose**: Handles secure aggregation and model synchronization

**Key Classes**:
- **`SecureAggregator`**: 
  - Implements differential privacy (optional)
  - Adds noise to model parameters before aggregation
  - Protects against inference attacks

- **`FederatedAggregator`**: 
  - Main aggregator coordinating with FedAIR server
  - Logs aggregation history
  - Supports secure aggregation if enabled

**Security Features**:
- Differential privacy: Adds calibrated noise to protect individual contributions
- Secure aggregation: Simulates cryptographic secure aggregation

#### `fed_learning/federated_trainer.py`
**Purpose**: Orchestrates federated learning rounds

**Key Classes**:
- **`ClientTrainer`**: 
  - Trains a single client model locally
  - Uses Adam optimizer, MSE loss
  - Evaluates model performance

- **`FederatedTrainer`**: 
  - Main coordinator for federated learning
  - Selects clients per round
  - Executes federated rounds
  - Evaluates global model
  - Integrates with MLflow for experiment tracking

**Federated Learning Process**:
1. **Round Start**: Server selects subset of clients (e.g., 5 out of 9)
2. **Model Distribution**: Server sends global model to selected clients
3. **Local Training**: Each client trains on local data for N epochs
4. **Model Upload**: Clients send updated models to server
5. **Aggregation**: Server aggregates models using FedAvg/FedProx
6. **Evaluation**: Periodic evaluation on validation set
7. **Repeat**: Next round with updated global model

**Why federated learning?**
- Privacy: Raw data never leaves the stations
- Collaboration: Stations learn from each other's patterns
- Scalability: Can add more stations without centralizing data

---

### 6. Training Pipeline

#### `training/train_federated.py`
**Purpose**: End-to-end training orchestrator

**Key Class**:
- **`FederatedTrainingPipeline`**: 
  - Orchestrates entire training process
  - Prepares data for all nodes
  - Runs federated training rounds
  - Evaluates on test set
  - Saves models and generates plots

**Training Flow**:
1. **Data Preparation**:
   - Load data for all 9 stations
   - Preprocess (missing values, normalization)
   - Feature engineering (temporal, lags, sequences)
   - Create train/val/test splits

2. **Model Initialization**:
   - Create server and aggregator
   - Initialize global model
   - Create federated trainer

3. **Training Loop**:
   - For each round:
     - Select clients
     - Train clients locally
     - Aggregate models
     - Evaluate on validation set
     - Early stopping if no improvement

4. **Evaluation**:
   - Test on held-out test set
   - Calculate MAE, RMSE per station and overall

5. **Saving**:
   - Save trained models
   - Save training history (JSON)
   - Generate training curves (plots)

**Early Stopping**:
- Monitors validation RMSE
- Stops if no improvement for N rounds (patience=20)
- Saves best model

---

### 7. Monitoring & Drift Detection

#### `monitoring/drift_detector.py`
**Purpose**: Detects data distribution shifts (concept drift)

**Key Classes**:
- **`KLDivergenceDetector`**: 
  - Uses Kullback-Leibler divergence to detect distribution shifts
  - Compares current data distribution to reference distribution
  - Threshold-based detection

- **`ADWINDetector`**: 
  - Adaptive Windowing algorithm
  - Monitors mean and variance changes
  - Automatically adjusts window size

- **`DriftDetector`**: 
  - Main detector combining methods
  - Triggers retraining if drift detected
  - Maintains drift history

**Why drift detection?**
- Air quality patterns change over time (seasons, pollution sources)
- Model performance degrades if data distribution shifts
- Automatic retraining when drift detected

#### `monitoring/monitor_api.py`
**Purpose**: FastAPI service for real-time predictions and monitoring

**Endpoints**:
- `GET /`: Service info
- `GET /health`: Health check
- `POST /predict`: Make PM2.5 predictions
- `GET /metrics`: Model performance metrics
- `GET /prometheus/metrics`: Prometheus-compatible metrics

**Features**:
- Loads trained models on startup
- Caches models for fast inference
- Tracks prediction latency
- Logs prediction history
- Integrates with Prometheus/Grafana

**Prediction Flow**:
1. Receive request with station and feature sequence (24h)
2. Load model for station
3. Convert features to tensor
4. Run inference
5. Return 24h PM2.5 predictions
6. Log latency and prediction

---

### 8. Dashboards

#### `dashboard/health_dashboard.py`
**Purpose**: Streamlit dashboard for health authorities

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

#### `dashboard/citizen_dashboard.py`
**Purpose**: Streamlit dashboard for citizens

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

### 9. Entry Points & Scripts

#### `run_training.py`
**Purpose**: Main script to run federated training
- Tests imports
- Loads data
- Tests preprocessing
- Tests model creation
- Runs full training pipeline

#### `run_quick_test.py`
**Purpose**: Quick system verification
- Tests data loading
- Tests preprocessing
- Tests model architecture
- Tests federated components
- Doesn't run full training (faster)

---

## Data Flow

### Training Flow:
```
1. Data Ingestion
   ├─ Load 9 CSV files (one per station)
   └─ NodeSimulator creates 9 federated nodes

2. Data Preprocessing
   ├─ Handle missing values (interpolation)
   ├─ Normalize per station (preserve local distributions)
   └─ Split train/val/test (70/15/15)

3. Feature Engineering
   ├─ Temporal features (hour, day, month, cyclical)
   ├─ Lag features (1h, 3h, 6h, 12h, 24h)
   └─ Create sequences (24h input → 24h output)

4. Federated Training
   ├─ Round 1-N:
   │   ├─ Select 5 clients
   │   ├─ Distribute global model
   │   ├─ Local training (5 epochs each)
   │   ├─ Aggregate models (FedAvg)
   │   └─ Evaluate on validation set
   └─ Early stopping if no improvement

5. Evaluation
   ├─ Test on held-out test set
   └─ Calculate MAE, RMSE

6. Model Saving
   ├─ Save global model
   ├─ Save training history
   └─ Generate plots
```

### Inference Flow:
```
1. Receive prediction request
   ├─ Station name
   └─ 24h feature sequence

2. Load Model
   └─ Load trained global model

3. Preprocess
   ├─ Normalize features (using saved scaler)
   └─ Convert to tensor

4. Inference
   └─ Model predicts 24h PM2.5 values

5. Return Results
   ├─ Predictions (24h)
   ├─ Latency
   └─ Confidence (optional)
```

---

## Key Design Decisions

### 1. Per-Node Normalization
- **Why**: Each station has different pollution levels
- **Benefit**: Preserves local data characteristics
- **Trade-off**: Need separate scalers per station

### 2. Temporal Split (No Shuffling)
- **Why**: Time series data must preserve temporal order
- **Benefit**: Realistic evaluation (predicting future from past)
- **Trade-off**: Can't use random splits

### 3. Federated Learning
- **Why**: Privacy-preserving collaborative learning
- **Benefit**: Stations learn from each other without sharing data
- **Trade-off**: More complex than centralized training

### 4. Multi-Step Prediction (24h)
- **Why**: Practical forecasting needs future predictions
- **Benefit**: Predict entire day ahead
- **Trade-off**: Harder than single-step prediction

### 5. CNN + GRU + Attention
- **Why**: Captures different temporal patterns
- **Benefit**: 
  - CNN: Local patterns (hourly)
  - GRU: Long-term dependencies (daily)
  - Attention: Focus on important time steps
- **Trade-off**: More complex than simple models

---

## Configuration Highlights

### Model Architecture:
- **Input**: 24 hours × ~52 features (after engineering)
- **CNN**: 3 layers (32, 64, 128 filters)
- **GRU**: 2 layers, 128 hidden units
- **Attention**: 8 heads, 128 dimensions
- **Output**: 24 hours of PM2.5 predictions

### Federated Learning:
- **Rounds**: 5 (configurable, typically 100 for full training)
- **Clients per round**: 5 out of 9
- **Local epochs**: 5 per round
- **Aggregation**: FedAvg (or FedProx)

### Training:
- **Batch size**: 32
- **Learning rate**: 0.001
- **Optimizer**: Adam
- **Loss**: MSE (Mean Squared Error)
- **Early stopping**: Patience 20 rounds

---

## Dependencies

### Core ML:
- `torch`: PyTorch for neural networks
- `numpy`, `pandas`: Data processing
- `scikit-learn`: Preprocessing (scalers)

### MLOps:
- `mlflow`: Experiment tracking
- `fastapi`, `uvicorn`: API server
- `streamlit`: Dashboards
- `prometheus-client`: Metrics

### Visualization:
- `plotly`: Interactive charts
- `matplotlib`: Static plots

---

## File Structure Summary

```
MLOPS_I220554/
├── data_ingestion/          # Load and simulate federated nodes
│   ├── node_simulator.py    # 9 stations as federated nodes
│   └── ingest_stream.py    # Streaming data ingestion
│
├── data_preprocessing/       # Clean and normalize data
│   ├── preprocess.py        # Missing values, normalization, splits
│   └── feature_engineering.py  # Temporal, lag, rolling features
│
├── models/                  # Neural network architectures
│   ├── fedair_client.py     # Client model (CNN+GRU+Attention)
│   └── fedair_server.py     # Server aggregation (FedAvg/FedProx)
│
├── fed_learning/            # Federated learning engine
│   ├── aggregator.py        # Secure aggregation
│   └── federated_trainer.py # Training rounds, client selection
│
├── training/                # End-to-end training pipeline
│   └── train_federated.py   # Orchestrates entire training
│
├── monitoring/              # Monitoring and drift detection
│   ├── drift_detector.py    # KL divergence, ADWIN
│   └── monitor_api.py       # FastAPI for predictions
│
├── dashboard/               # Streamlit dashboards
│   ├── health_dashboard.py  # Health authority view
│   └── citizen_dashboard.py # Citizen view
│
├── utils/                   # Utilities
│   ├── config.py            # Centralized configuration
│   └── logger.py            # Logging setup
│
├── mlops_pipeline/          # Deployment
│   ├── docker/              # Docker containerization
│   └── k8s/                 # Kubernetes deployment
│
├── tests/                   # Unit tests
├── outputs/                 # Training results, plots
├── models/                  # Saved models
├── logs/                    # Log files
│
├── run_training.py          # Main training script
├── run_quick_test.py        # Quick system test
├── requirements.txt         # Python dependencies
└── README.md                # Documentation
```

---

## How to Use

### 1. Training:
```bash
python run_training.py
# or
python training/train_federated.py
```

### 2. Monitoring API:
```bash
python -m uvicorn monitoring.monitor_api:app --port 8000
```

### 3. Dashboards:
```bash
# Health Authority
streamlit run dashboard/health_dashboard.py

# Citizen
streamlit run dashboard/citizen_dashboard.py
```

### 4. Quick Test:
```bash
python run_quick_test.py
```

---

## Summary

This is a **complete, production-ready federated learning system** for air quality forecasting. It:

1. **Preserves Privacy**: Uses federated learning so stations don't share raw data
2. **Collaborative Learning**: Stations learn from each other's patterns
3. **Production-Ready**: Includes monitoring, drift detection, dashboards, API
4. **MLOps Integration**: MLflow tracking, Docker, Kubernetes deployment
5. **Real-time Inference**: FastAPI service for predictions
6. **User-Friendly**: Streamlit dashboards for different user types

The system implements the FedAIR research paper methodology with CNN+GRU+Attention architecture, federated aggregation, and comprehensive MLOps infrastructure.


