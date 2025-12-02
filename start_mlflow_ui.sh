#!/bin/bash
# Start MLflow UI for FedAIR Federated Learning

echo "Starting MLflow UI..."
echo ""
echo "MLflow UI will be available at: http://localhost:5000"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

mlflow ui --port 5000 --host 0.0.0.0

