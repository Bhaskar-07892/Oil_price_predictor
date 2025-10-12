#!/bin/bash

# Get the port assigned by the Hugging Face environment
PORT=${PORT:-8080}

echo "1. Installing project dependencies..."
# Install libraries from requirements.txt
pip install -r requirements.txt

echo "2. Starting Uvicorn server (FastAPI) on port $PORT in background..."
# Start the FastAPI server. nohup and & run it in the background.
nohup uvicorn app:app --host 0.0.0.0 --port $PORT &

echo "FastAPI API is running. Serving static files now."

# 3. Keep the script running indefinitely so the Space stays "Running".
# This is crucial for Static SDK deployment.
tail -f /dev/null