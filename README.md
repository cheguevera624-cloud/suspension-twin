# Suspension Digital Twin: AI-Enabled Ride Comfort Prediction

## Goal
Proof of concept: sensor fusion + quarter-car digital twin + ML comfort
prediction (ISO 2631-1) with uncertainty and a supported/unsupported flag.

## Pipeline
Simulated sensors (noise, delay, dropout) -> sync/clean -> Kalman fusion
-> quarter-car twin -> residuals -> ML comfort model (+confidence) -> dashboard

## Folder structure
configs/ data/ src/{simulator,sensors,pipeline,fusion,comfort,models,dashboard}
tests/ notebooks/ mlruns/

## Coding rules
- Python 3.11+, type hints, docstrings on every function
- All parameters come from YAML files in configs/, no hard-coded values
- Fixed random seeds (seed=42) for reproducibility
- Write pytest tests for every module
- Run pytest before finishing any task
- Split train/test by scenario (GroupKFold), never by row
- Log experiments to MLflow
- Do not modify files outside the task scope