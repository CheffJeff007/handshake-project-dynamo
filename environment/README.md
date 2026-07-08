# Temporal Feature Pipeline Incident

The nightly churn training dataset started showing unexpectedly strong validation metrics after a data-loader refactor, while production performance dropped. The pipeline runs without crashing, but the generated feature matrices may be leaking future information or using records that would not have been available at training time.

Fix `/app/pipeline/build_dataset.py` so it follows the rules in `/app/config/features.json` and the task instruction. Then run it to create the output artifacts in `/app/output`.
