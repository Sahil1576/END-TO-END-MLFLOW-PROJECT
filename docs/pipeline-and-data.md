# ML Pipeline and Data Flow

## Pipeline orchestration

`src/train_pipeline.py` defines `PipelineRunner`. It receives the six stage objects and executes them in this order:

1. `DataIngestion`
2. `DataValidation`
3. `DataTransformation`
4. `ModelTrainer`
5. `ModelEvaluation`
6. `ModelRegistry`

A stage failure is logged and raised as a custom exception; subsequent stages do not continue.

## 1. Data ingestion

Source inputs:

- Raw dataset: `data/raw/TelecomCustomerChurn.csv`
- Recent prediction records: PostgreSQL `predictions` table (up to 2,000 rows in the current implementation)

The ingestion stage reads the CSV, obtains prediction history through `database.db_connection.get_predictions`, concatenates both DataFrames, and writes:

`artifacts/ingestion/TelecomCustomerChurn.csv`

Operational note: the prediction table query currently returns the predicted churn field as `Churn`, while the source CSV uses its own target representation. Confirm that the returned records have the same schema and compatible target labels as the training CSV before relying on retraining with prediction history. Prediction records are model outputs, not verified ground-truth labels; using them as training labels can introduce self-training feedback and should be treated as a deliberate design decision.

## 2. Data validation

`src/stages/data_validation.py` creates `artifacts/validation/validation_report.json`.

The report includes:

- Generation timestamp and source filename/size.
- Row and column counts.
- Column names and per-column data types.
- Non-null counts, null counts, null percentages and unique-value counts.
- Total null values and overall null percentage.
- Duplicate row count and duplicate percentage.
- Constant columns.
- Approximate DataFrame memory usage.

The validation stage currently generates a report. The transformation stage applies the configured hard checks.

## 3. Data transformation

`src/stages/data_transformation.py`:

- Reads the ingested CSV and validation report.
- Converts `Churn` values `"Yes"` and `"No"` to `1` and `0`.
- Rejects the dataset if overall null percentage is greater than 5%.
- Rejects the dataset if duplicate row count is greater than 50.
- Drops duplicate rows after the checks pass.
- Splits data into train and test sets using `test_size: 0.2` and `random_state=42`.
- Fits a preprocessing pipeline on training data only.
- Applies the fitted pipeline to test data without refitting.

Numerical columns:

- `SeniorCitizen`
- `Tenure`
- `MonthlyCharges`
- `TotalCharges`

Numerical preprocessing:

- `SimpleImputer(strategy="mean")`
- `StandardScaler()`

Categorical columns:

- `Gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`

Categorical preprocessing:

- `SimpleImputer(strategy="most_frequent")`
- `OneHotEncoder(handle_unknown="ignore")`

A `FixDatatypes` transformer converts `MonthlyCharges` and `TotalCharges` to numeric values and turns blank strings into missing values.

Saved outputs include:

- `data/processed/X_train.pkl`
- `data/processed/X_test.pkl`
- `data/processed/y_train.pkl`
- `data/processed/y_test.pkl`
- `artifacts/transformation/preprocessor.pkl`
- `artifacts/transformation/feature_names.pkl`

The imputer and scaler are fitted using training data, then reused for test data and inference. This avoids fitting preprocessing statistics on the held-out test set.

## 4. Model training

`src/stages/model_training.py` trains an `XGBClassifier` inside an imbalanced-learn pipeline with SMOTE.

Current configured model parameters in `config/config.yaml`:

| Parameter | Current value |
|---|---:|
| `learning_rate` | `0.01` |
| `max_depth` | `4` |
| `n_estimators` | `500` |
| `subsample` | `0.8` |
| `colsample_bytree` | `0.8` |
| `eval_metric` | `logloss` |
| `random_state` | `42` |
| SMOTE `sampling_strategy` | `0.8` |

The trained pipeline is saved to `artifacts/training/pipeline.pkl`.

## 5. Model evaluation

`src/stages/model_evaluation.py` evaluates the candidate model using the held-out test data. The implementation generates/logs metrics and evaluation artifacts, including:

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrix
- Classification report
- ROC curve
- Feature-importance visualization
- Evaluation JSON report

Configured output paths are under `artifacts/evaluation/`.

MLflow is configured using the `TRACKING_URI` environment variable in the evaluation stage. The experiment name is derived from the model name, currently `XGBClassifier_pipeline`.

## 6. Model registration

`src/stages/model_register.py` retrieves the latest registered model version and its metrics. The current comparison requires:

- Candidate F1 score >= previous registered model F1 score.
- Candidate ROC-AUC >= previous registered model ROC-AUC.

If both checks pass, the candidate is registered. If either metric is lower, registration is rejected. This is a two-metric gate, not a weighted score or a comparison of only one metric.

## Artifact lifecycle

| Artifact | Purpose |
|---|---|
| `artifacts/ingestion/TelecomCustomerChurn.csv` | Combined training input |
| `artifacts/validation/validation_report.json` | Data quality report |
| `data/processed/*.pkl` | Train/test matrices and labels |
| `artifacts/transformation/preprocessor.pkl` | Fitted inference preprocessing |
| `artifacts/transformation/feature_names.pkl` | Transformed feature names |
| `artifacts/training/pipeline.pkl` | Trained classifier pipeline |
| `artifacts/evaluation/*` | Metrics, reports and charts |

## Data and model governance considerations

- A prediction is not a confirmed customer outcome. Before using prediction rows as future training labels, obtain verified churn labels or explicitly document the pseudo-labeling strategy.
- Keep a stable, representative evaluation dataset for meaningful comparisons between model versions. If the evaluation split changes on every retraining run, metric comparisons may not be directly comparable.
- Track dataset version, code version, parameters and model artifacts together.
- Restrict access to raw customer data and prediction history.
