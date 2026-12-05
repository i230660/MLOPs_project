"""Host the NVDA model API on Modal: `modal deploy modal_app.py`.

Modal serves only the model: GET /health, GET /model, POST /predict (see src/serving.py).
The model is trained and gated at image build time from the development CSV, with the
same command as `make train`, so the hosted artifact is reproducible. The replay agent and
its connect popup run from the repository with Docker Compose, not here.
"""

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements("requirements.txt")
    .env({"PYTHONPATH": "/root"})
    .add_local_file("dataset/all_stocks_5yr.csv", "/data/all_stocks_5yr.csv", copy=True)
    .add_local_dir("src", "/root/src", copy=True, ignore=["**/__pycache__"])
    .run_commands("cd /root && python -m src.operations.retraining /data/all_stocks_5yr.csv /model")
)
app = modal.App("nvda-model-api", image=image)


@app.function()
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    from src.serving import create_app

    return create_app("/model")
