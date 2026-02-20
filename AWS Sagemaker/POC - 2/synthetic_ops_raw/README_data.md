# Synthetic Ops Metrics (Generated)

This folder contains **synthetic** CloudWatch-like metrics for a Predictive Ops POC.

## Schema per CSV
- `timestamp` (UTC ISO)
- `entity_id` (e.g., i-sim-001)
- `cpu` (0-100, %)
- `mem` (0-100, %)
- `oom_kills` (int, 0/1 spurts)
- `restarts` (int, 0/1)
- `deploy_flag` (int, 0/1)

Files are partitioned as `date=YYYY-MM-DD/entity=<id>.csv`.
