# MLflow Guide for FedAIR Federated Learning

This guide explains how to use MLflow for tracking and visualizing federated learning experiments in the FedAIR system.

## Table of Contents

1. [Overview](#overview)
2. [Quick Start](#quick-start)
3. [Starting MLflow UI](#starting-mlflow-ui)
4. [Running Federated Training with MLflow](#running-federated-training-with-mlflow)
5. [Viewing Experiments in MLflow UI](#viewing-experiments-in-mlflow-ui)
6. [Key Metrics Tracked](#key-metrics-tracked)
7. [Comparing Experiments](#comparing-experiments)
8. [Model Registry](#model-registry)
9. [Troubleshooting](#troubleshooting)

---

## Overview

MLflow is integrated into the FedAIR system to track:
- **Federated learning rounds**: Metrics per round (loss, client participation)
- **Validation metrics**: RMSE, MAE across validation sets
- **Hyperparameters**: Learning rate, batch size, aggregation method, etc.
- **Model versions**: Track trained models for deployment
- **Per-client metrics**: Individual station performance

---

## Quick Start

### 1. Start MLflow UI

**Windows:**
```bash
start_mlflow_ui.bat
```

**Linux/Mac:**
```bash
chmod +x start_mlflow_ui.sh
./start_mlflow_ui.sh
```

**Or manually:**
```bash
mlflow ui --port 5000
```

The UI will be available at: **http://localhost:5000**

### 2. Run Federated Training

```bash
python training/train_federated.py
```

Training will automatically log to MLflow if the server is running, or use file-based tracking in `./mlruns/`.

### 3. View Results

Open http://localhost:5000 in your browser to see:
- All training runs
- Metrics over time
- Model comparisons
- Hyperparameter analysis

---

## Starting MLflow UI

### Option 1: Using Helper Scripts

**Windows:**
```bash
start_mlflow_ui.bat
```

**Linux/Mac:**
```bash
./start_mlflow_ui.sh
```

### Option 2: Manual Start

```bash
mlflow ui --port 5000 --host 0.0.0.0
```

### Option 3: With Custom Backend Store

If you want to use a database backend:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### Configuration

The MLflow tracking URI is configured in `utils/config.py`:

```python
MLFLOW_CONFIG = {
    "tracking_uri": "http://localhost:5000",  # Server URI
    "experiment_name": "fedair_air_quality",   # Experiment name
    "log_artifacts": True,
    "log_models": True
}
```

For file-based tracking (no server needed):
```python
"tracking_uri": "file:./mlruns"  # Local file storage
```

---

## Running Federated Training with MLflow

### Automatic MLflow Integration

The training pipeline automatically:
1. Starts an MLflow run at the beginning
2. Logs all hyperparameters
3. Logs metrics per federated round
4. Logs validation metrics periodically
5. Saves models to MLflow registry

### Example Training Run

```bash
# Start MLflow UI (in one terminal)
mlflow ui --port 5000

# Run training (in another terminal)
python training/train_federated.py
```

### What Gets Logged

**Hyperparameters:**
- `num_rounds`: Number of federated rounds
- `num_clients_per_round`: Clients selected per round
- `local_epochs`: Local training epochs
- `batch_size`: Batch size
- `learning_rate`: Learning rate
- `aggregation_method`: FedAvg or FedProx
- `cnn_filters`: CNN architecture
- `gru_hidden`: GRU hidden size
- `attention_heads`: Attention heads

**Metrics (per round):**
- `avg_client_loss`: Average training loss
- `std_client_loss`: Standard deviation of losses
- `min_client_loss`: Minimum client loss
- `max_client_loss`: Maximum client loss
- `num_clients`: Number of clients in round
- `total_data_samples`: Total samples aggregated
- `client_loss_{station}`: Per-station losses

**Validation Metrics (every 10 rounds):**
- `val_rmse`: Validation RMSE
- `val_mae`: Validation MAE
- `val_rmse_{station}`: Per-station validation RMSE
- `val_mae_{station}`: Per-station validation MAE
- `best_val_rmse`: Best validation RMSE so far

---

## Viewing Experiments in MLflow UI

### 1. Experiment List

Navigate to http://localhost:5000 to see:
- All experiments in the sidebar
- Click on "fedair_air_quality" experiment

### 2. Run List

You'll see a table with:
- **Run Name**: Timestamp-based name
- **Status**: Running/Finished/Failed
- **Start Time**: When training started
- **Duration**: Training time
- **Metrics**: Latest values (RMSE, MAE, loss)
- **Parameters**: Hyperparameters used

### 3. Individual Run Details

Click on a run to see:

**Overview Tab:**
- Run metadata
- Parameters (hyperparameters)
- Metrics (latest values)
- Tags (run name, etc.)

**Metrics Tab:**
- Time series plots of all metrics
- Filter by metric name
- Compare multiple metrics
- Export data

**Artifacts Tab:**
- Saved models
- Training curves
- Configuration files

**Code Tab:**
- Source code snapshot
- Git commit info (if available)

---

## Key Metrics Tracked

### Training Metrics

| Metric | Description | When Logged |
|--------|-------------|-------------|
| `avg_client_loss` | Average training loss across selected clients | Every round |
| `std_client_loss` | Standard deviation of client losses | Every round |
| `min_client_loss` | Minimum client loss | Every round |
| `max_client_loss` | Maximum client loss | Every round |
| `client_loss_{station}` | Individual station loss | Every round |
| `num_clients` | Number of clients in round | Every round |
| `total_data_samples` | Total samples aggregated | Every round |

### Validation Metrics

| Metric | Description | When Logged |
|--------|-------------|-------------|
| `val_rmse` | Overall validation RMSE | Every 10 rounds |
| `val_mae` | Overall validation MAE | Every 10 rounds |
| `val_rmse_{station}` | Per-station validation RMSE | Every 10 rounds |
| `val_mae_{station}` | Per-station validation MAE | Every 10 rounds |
| `best_val_rmse` | Best validation RMSE achieved | When improved |

### Example: Viewing Training Progress

1. Open MLflow UI
2. Select a run
3. Go to "Metrics" tab
4. Select `avg_client_loss` to see training curve
5. Add `val_rmse` to compare training vs validation

---

## Comparing Experiments

### Compare Multiple Runs

1. In MLflow UI, select multiple runs (checkboxes)
2. Click "Compare" button
3. View side-by-side comparison:
   - **Parameters**: Hyperparameter differences
   - **Metrics**: Metric comparisons
   - **Scatter plots**: Parameter vs metric relationships

### Example Comparisons

**Compare Aggregation Methods:**
- Select runs with `aggregation_method = fedavg`
- Select runs with `aggregation_method = fedprox`
- Compare `val_rmse` to see which performs better

**Compare Learning Rates:**
- Filter runs by different `learning_rate` values
- Compare `avg_client_loss` to find optimal rate

**Compare Model Architectures:**
- Compare different `cnn_filters` configurations
- Compare `gru_hidden` sizes
- Analyze impact on `val_rmse`

### Using the Notebook

See `notebooks/04_mlflow_visualization.ipynb` for programmatic comparison:

```python
import mlflow
from utils.config import MLFLOW_CONFIG

mlflow.set_tracking_uri(MLFLOW_CONFIG["tracking_uri"])
runs = mlflow.search_runs(experiment_names=[MLFLOW_CONFIG["experiment_name"]])

# Compare validation metrics
comparison = runs[['metrics.val_rmse', 'metrics.val_mae', 
                   'params.learning_rate', 'params.aggregation_method']]
print(comparison)
```

---

## Model Registry

### Viewing Registered Models

1. Go to "Models" tab in MLflow UI
2. See all registered models
3. View model versions
4. See which run produced each model

### Model Versioning

Models are automatically registered when:
- Training completes successfully
- Best validation score is achieved
- Manual save is triggered

### Loading Models from Registry

```python
import mlflow
import mlflow.pytorch

# Load latest model
model = mlflow.pytorch.load_model("models:/FedAIR_Global_Model/latest")

# Load specific version
model = mlflow.pytorch.load_model("models:/FedAIR_Global_Model/1")
```

### Model Deployment

Models in the registry can be:
- Deployed to production
- Used for inference
- Compared across versions
- Rolled back if needed

---

## Advanced Usage

### Custom Metrics

Add custom metrics in your code:

```python
import mlflow

# Log custom metric
mlflow.log_metric("custom_metric", value, step=round_num)

# Log custom parameter
mlflow.log_param("custom_param", value)
```

### Artifacts

Save additional artifacts:

```python
# Save plot
plt.savefig("training_curve.png")
mlflow.log_artifact("training_curve.png")

# Save JSON
import json
with open("results.json", "w") as f:
    json.dump(results, f)
mlflow.log_artifact("results.json")
```

### Nested Runs

The system uses nested runs for each federated round:

```python
with mlflow.start_run(nested=True):
    mlflow.log_metric("round_loss", loss, step=round_num)
```

### Querying Runs Programmatically

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
runs = client.search_runs(
    experiment_ids=[experiment_id],
    filter_string="metrics.val_rmse < 10.0"
)

for run in runs:
    print(f"Run {run.info.run_id}: RMSE = {run.data.metrics['val_rmse']}")
```

---

## Troubleshooting

### MLflow UI Not Starting

**Problem**: `mlflow ui` command fails

**Solutions**:
1. Check if port 5000 is already in use:
   ```bash
   # Windows
   netstat -ano | findstr :5000
   
   # Linux/Mac
   lsof -i :5000
   ```
2. Use a different port:
   ```bash
   mlflow ui --port 5001
   ```
3. Update `MLFLOW_CONFIG["tracking_uri"]` in `utils/config.py`

### No Metrics Appearing

**Problem**: Metrics not showing in UI

**Solutions**:
1. Check if training completed successfully
2. Verify MLflow server is running
3. Check `mlruns/` directory exists and has data
4. Refresh the MLflow UI page
5. Check logs for MLflow errors

### File-Based Tracking

If MLflow server is not available, the system automatically falls back to file-based tracking:

```python
# Automatically uses file:./mlruns
mlflow.set_tracking_uri("file:./mlruns")
```

View file-based tracking:
```bash
mlflow ui --backend-store-uri file:./mlruns --port 5000
```

### Connection Errors

**Problem**: Cannot connect to MLflow server

**Solutions**:
1. Verify server is running: `curl http://localhost:5000`
2. Check firewall settings
3. Use file-based tracking instead
4. Check `MLFLOW_CONFIG["tracking_uri"]` is correct

### Missing Metrics

**Problem**: Some metrics not logged

**Solutions**:
1. Check if training reached those rounds
2. Verify validation evaluation ran (every 10 rounds)
3. Check for exceptions in logs
4. Ensure MLflow is enabled in trainer

---

## Best Practices

### 1. Start MLflow Before Training

Always start MLflow UI before running training to ensure all metrics are captured.

### 2. Use Descriptive Run Names

Runs are automatically named with timestamps, but you can add tags:

```python
mlflow.set_tag("experiment_type", "baseline")
mlflow.set_tag("dataset_version", "v1.0")
```

### 3. Compare Systematically

When comparing experiments:
- Keep one variable different at a time
- Use consistent validation sets
- Run multiple times for statistical significance

### 4. Document Experiments

Add notes to runs:

```python
mlflow.set_tag("notes", "Testing FedProx with mu=0.05")
```

### 5. Regular Cleanup

Periodically clean up old runs:
- Archive completed experiments
- Delete failed runs
- Keep only relevant model versions

---

## Integration with Notebooks

### Using MLflow in Jupyter

See `notebooks/04_mlflow_visualization.ipynb` for:
- Querying runs programmatically
- Creating custom visualizations
- Comparing experiments
- Exporting results

### Example: Plot Training Curves

```python
import mlflow
from mlflow.tracking import MlflowClient

client = MlflowClient()
run_id = "your-run-id"
metrics = client.get_metric_history(run_id, "avg_client_loss")

rounds = [m.step for m in metrics]
losses = [m.value for m in metrics]

plt.plot(rounds, losses)
plt.xlabel("Federated Round")
plt.ylabel("Loss")
plt.title("Training Progress")
plt.show()
```

---

## Summary

MLflow provides comprehensive tracking for federated learning:

✅ **Automatic logging** of all metrics and parameters  
✅ **Visual UI** for exploring experiments  
✅ **Model registry** for versioning  
✅ **Comparison tools** for analyzing results  
✅ **Programmatic access** via Python API  

**Quick Commands:**

```bash
# Start UI
mlflow ui --port 5000

# Run training
python training/train_federated.py

# View results
# Open http://localhost:5000
```

For more details, see:
- `notebooks/04_mlflow_visualization.ipynb` - Visualization examples
- `training/train_federated.py` - Training pipeline with MLflow
- `fed_learning/federated_trainer.py` - MLflow integration in trainer

