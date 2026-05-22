#!/bin/bash

# Start the layout service in the background
echo "Starting Layout Service..."
/app/.venv/bin/gunicorn -k uvicorn.workers.UvicornWorker --chdir /app/src drivers.rest.app:app --bind 0.0.0.0:5060 --timeout 10000 &

# Wait for layout service to start up
echo "Waiting for Layout Service to be ready on port 5060..."
for i in {1..30}; do
    if curl -s http://localhost:5060/info > /dev/null; then
        echo "Layout Service is ready!"
        break
    fi
    sleep 2
done

# Start the CLI Pipeline or Gradio Web App
if [ "$1" = "cli" ] || [ "$CLI_MODE" = "true" ]; then
    echo "Starting CLI pipeline..."
    export LAYOUT_API_URL=http://localhost:5060
    /workspace/venv/bin/python main.py
else
    echo "Starting Gradio Web App..."
    export LAYOUT_API_URL=http://localhost:5060
    /workspace/venv/bin/python app_gradio.py
fi
