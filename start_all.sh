#!/bin/bash

# Start the CLI Pipeline or Gradio Web App
if [ "$1" = "cli" ] || [ "$CLI_MODE" = "true" ]; then
    echo "Starting CLI pipeline..."
    /app/.venv/bin/python main.py
else
    echo "Starting Gradio Web App..."
    /app/.venv/bin/python app_gradio.py
fi
