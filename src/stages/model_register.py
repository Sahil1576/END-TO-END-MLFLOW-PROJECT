import yaml
import mlflow
import mlflow.sklearn
from mlflow.client import MlflowClient
import json
from LogHandler.logger import logger
from LogHandler.custome_exception import CustomException
import pickle
from mlflow.models import infer_signature
import pandas as pd
import os


class ModelRegistryConfig:

    def __init__(self):
        with open("././config/config.yaml", "r") as f:
            config = yaml.safe_load(f)

        model_registery = config['model_registry']

        self.X_test_data_path = model_registery['X_test_data_path']
        self.y_test_data_path = model_registery['y_test_data_path']

        self.feature_names = model_registery['feature_names']
        self.pipeline_path = model_registery['pipeline_path']
        self.evaluation_report = model_registery['evaluation_report']

        model = config['model']

        self.name = model['name']


class ModelRegistry:

    def __init__(self):
        self.config = ModelRegistryConfig()

    def load_pipeline(self, pipeline_path, feature_name_path):
        
        try:
            with open(pipeline_path, "rb") as f:
                pipeline = pickle.load(f)

            with open(feature_name_path, "rb") as f:
                feature_names = pickle.load(f)

            return pipeline, feature_names

        except Exception as e:
            raise CustomException(e)

        
    def load_report(self, path) -> dict:

        try:

            with open(path, "r") as f:
                report = json.load(f)

            return report

        except Exception as e:
            raise CustomException(e)

    def load_test_data(
            self,
            X_test_path,
            y_test_path
    ):
        try:
            with open(X_test_path, 'rb') as f:
                X_test = pickle.load(f)

            with open(y_test_path, 'rb') as f:
                y_test = pickle.load(f)

            return X_test, y_test

        except Exception as e:
            raise CustomException(e)

        
    def register_model_if_better(
        self,
        feature_names,
        pipeline,
        new_f1,
        new_roc_auc
    ) -> str:

        try:
            # Load test data
            X_test, y_test = self.load_test_data(
                X_test_path=self.config.X_test_data_path,
                y_test_path=self.config.y_test_data_path
            )

            # Prepare dataframe for model schema
            if not isinstance(X_test, pd.DataFrame):
                X_test = pd.DataFrame(
                    X_test,
                    columns=feature_names
                )

            # MLflow configuration
            mlflow.set_tracking_uri(os.environ("MLFLOW_TRACKING_URI"))
            mlflow.set_experiment(
                f"{self.config.name}_pipeline"
            )

            model_name = f"{self.config.name}_pipeline"
            client = MlflowClient()

            # CHANGED: get_latest_versions()[0] reliable nathi, etle
            # version number thi sacho latest version shodhiye
            old_f1 = 0.0
            old_roc_auc = 0.0

            versions = client.search_model_versions(
                f"name='{model_name}'"
            )

            if versions:
                latest_version = max(
                    versions,
                    key=lambda v: int(v.version)
                )

                logger.info(
                    f"Latest registered version: {latest_version.version}, "
                    f"run_id: {latest_version.run_id}"
                )

                old_metrics = {}

                # 1) Previous model run na metrics
                if latest_version.run_id:
                    old_run = client.get_run(latest_version.run_id)
                    old_metrics = dict(old_run.data.metrics)

                # 2) Fallback: MLflow 3 logged model na metrics
                if (
                    "f1_score" not in old_metrics
                    and getattr(latest_version, "model_id", None)
                ):
                    try:
                        logged_model = client.get_logged_model(
                            latest_version.model_id
                        )
                        for m in (logged_model.metrics or []):
                            old_metrics.setdefault(m.key, m.value)
                    except Exception as ex:
                        logger.warning(
                            f"Could not read logged model metrics: {ex}"
                        )

                # 3) Fallback: model version tags
                if "f1_score" not in old_metrics:
                    tag_f1 = latest_version.tags.get("f1_score")
                    tag_roc = latest_version.tags.get("roc_auc_score")
                    if tag_f1 is not None:
                        old_metrics["f1_score"] = float(tag_f1)
                    if tag_roc is not None:
                        old_metrics["roc_auc_score"] = float(tag_roc)

                logger.info(f"Old model metrics found: {old_metrics}")

                old_f1 = old_metrics.get("f1_score", 0.0)
                old_roc_auc = old_metrics.get("roc_auc_score", 0.0)

            logger.info(
                f"New model performance: "
                f"F1={new_f1:.4f}, ROC AUC={new_roc_auc:.4f}"          
            )

            logger.info(
                f"Old model performance: "
                f"F1={old_f1:.4f}, ROC AUC={old_roc_auc:.4f}"
            )

            # Check model performance
            if not (
                new_f1 >= old_f1
                and new_roc_auc >= old_roc_auc
            ):
                raise ValueError(
                    "Model performance did not improve. "
                    f"Old F1: {old_f1:.4f}, "
                    f"New F1: {new_f1:.4f}, "
                    f"Old ROC AUC: {old_roc_auc:.4f}, "
                    f"New ROC AUC: {new_roc_auc:.4f}"
                )

            # Generate model signature
            X_sample = X_test.iloc[:5].copy()
            y_sample = pipeline.predict(X_sample)

            signature = infer_signature(
                model_input=X_sample,
                model_output=y_sample
            )

            # Start MLflow run
            with mlflow.start_run() as run:

                # Log evaluation metrics
                mlflow.log_metrics({
                    "f1_score": new_f1,
                    "roc_auc_score": new_roc_auc
                })

                # Log model with schema
                model_info = mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    name="model",
                    signature=signature,
                    input_example=X_sample,
                    skops_trusted_types=[
                        "imblearn.over_sampling._smote.base.SMOTE",
                        "imblearn.pipeline.Pipeline",
                        "xgboost.sklearn.XGBClassifier",
                        "xgboost.core.Booster"
                    ]
                )

                # Register new model version
                registered_model = mlflow.register_model(
                    model_uri=model_info.model_uri,
                    name=model_name
                )

                new_version = registered_model.version

                # Update description
                client.update_model_version(
                    name=model_name,
                    version=new_version,
                    description=(
                        "Telecom Customer Churn Prediction Pipeline "
                        f"using {self.config.name} with preprocessing "
                        "and SMOTE. Model evaluated using "
                        "F1 Score and ROC AUC."
                    )
                )

                # Set model version tags
                tags = {
                    "algorithm": self.config.name,
                    "task": "Binary Classification",
                    "project": "Telecom Customer Churn",
                    "pipeline": (
                        f"Preprocessing + SMOTE + {self.config.name}"
                    ),
                    "status": "candidate",
                    # CHANGED: metrics registry ma pan dekhay ane fallback tarike kaam aave
                    "f1_score": str(new_f1),
                    "roc_auc_score": str(new_roc_auc)
                }

                for key, value in tags.items():
                    client.set_model_version_tag(
                        name=model_name,
                        version=new_version,
                        key=key,
                        value=value
                    )

                logger.info(
                    f"Model registered successfully. "
                    f"Version: {new_version}, "
                    f"Run ID: {run.info.run_id}, "
                    f"F1: {old_f1:.4f} -> {new_f1:.4f}, "
                    f"ROC AUC: {old_roc_auc:.4f} -> "
                    f"{new_roc_auc:.4f}"
                )

                return (
                    f"Model registered successfully. "
                    f"Version: {new_version}"
                )

        except Exception as e:
            logger.error(f"Model registration failed: {e}")
            raise CustomException(e)


    def register(self):

        try:

            logger.info("load pipeline...")
            pipeline, feature_names = self.load_pipeline(
                pipeline_path=self.config.pipeline_path,
                feature_name_path=self.config.feature_names
            )

            logger.info("load report...")
            report = self.load_report(self.config.evaluation_report)

            logger.info("Extract new f1_score and ROC_AUC score...")
            new_f1 = report['classification_metrics']['f1_score']
            new_roc_auc = report['classification_metrics']['roc_auc_score']

            logger.info("log model on mlflow if better...")
            msg = self.register_model_if_better(
                feature_names=feature_names,
                pipeline=pipeline,
                new_f1=new_f1,
                new_roc_auc=new_roc_auc
            )

            return f"{msg}"

        except Exception as e:
            logger.error(f"Error : {e}")
            raise CustomException(e)

if __name__ == "__main__":

    ModelRegistry().register()