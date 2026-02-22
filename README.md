# Credit Risk Feature Engineering Agent Workflow

This repository includes a lightweight multi-agent workflow that generates production-minded PySpark feature engineering code for credit risk use-cases.

## What it does

Given:
- an input table name,
- an output table name,
- a primary key,
- and a base column schema,

the workflow executes three agents:

1. **FeatureSchemaAgent**: creates a baseline feature schema.
2. **FeatureCalculationValidatorAgent**: validates feature calculations.
3. **DataQualityGuardAgent**: adds checks for nulls, duplicate keys, and NaN risks.

Then a final generator emits **PySpark-compatible code** with cache materialization and quality check gates.

## Run the workflow

```bash
python credit_risk_feature_workflow.py
```

The script prints:
- generated feature schema,
- validation issues,
- generated PySpark code.

## Notes

- The generated PySpark code uses `persist(StorageLevel.MEMORY_AND_DISK)` and materializes cache with `count()`.
- Quality checks fail fast with `ValueError` before writing output.
- You can customize the feature templates and quality checks inside `credit_risk_feature_workflow.py`.
