"""MLflow tracking utilities for experiment management."""

import mlflow
import yaml


def load_mlflow_config(config_path: str = "configs/mlflow.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)["tracking"]


def init_tracking(config_path: str = "configs/mlflow.yaml") -> str:
    """Initialize MLflow tracking from config. Returns the experiment ID."""
    cfg = load_mlflow_config(config_path)
    mlflow.set_tracking_uri(cfg["uri"])
    experiment = mlflow.set_experiment(cfg["experiment_name"])
    return experiment.experiment_id


def start_run(run_name: str, config_path: str = "configs/mlflow.yaml", **tags):
    """Start an MLflow run with the given name and optional tags."""
    init_tracking(config_path)
    return mlflow.start_run(run_name=run_name, tags=tags)
