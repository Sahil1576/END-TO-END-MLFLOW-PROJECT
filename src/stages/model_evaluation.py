import yaml
import pickle
from LogHandler.logger import logger
from LogHandler.custome_exception import CustomException
import mlflow
import mlflow.sklearn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
from sklearn.model_selection import cross_val_score
import os


class ModelEvaluationConfig:

    def __init__(self):
        with open("././config/config.yaml", "r") as f:
            config = yaml.safe_load(f)

        model_evaluation = config['model_evaluation']

        self.X_train_data_path = model_evaluation['X_train_data_path']
        self.y_train_data_path = model_evaluation['y_train_data_path']

        self.X_test_data_path = model_evaluation['X_test_data_path']
        self.y_test_data_path = model_evaluation['y_test_data_path']


        self.preprocessor_path = model_evaluation['preprocessor_path']
        self.pipeline_path = model_evaluation['pipeline_path']
        self.feature_names = model_evaluation['feature_names']

        self.roc_auc_path = model_evaluation['roc_auc_path']
        self.evaluation_report = model_evaluation['evaluation_report']
        self.classification_report = model_evaluation['classification_report']
        self.confusion_metrics = model_evaluation['confusion_metrics']
        self.feature_importance = model_evaluation['feature_importance']

        model = config['model']

        self.name = model['name']
        self.learning_rate = model['learning_rate']
        self.max_depth = model['max_depth']
        self.n_estimators = model['n_estimators']
        self.subsample = model['subsample']
        self.colsample_bytree = model['colsample_bytree']

        self.train_sample = model['train_sample']
        self.test_sample = model['test_sample']

        self.sampling_strategy = model['sampling_strategy']


class ModelEvaluation:

    def __init__(self):
        self.config = ModelEvaluationConfig()

    def load_model_and_data(self):

        try:

            artifacts = {
                "pipeline": self.config.pipeline_path,
                "X_test": self.config.X_test_data_path,
                "y_test": self.config.y_test_data_path,
                "X_train": self.config.X_train_data_path,
                "y_train": self.config.y_train_data_path,
                "feature_names": self.config.feature_names
            }

            loaded = {}

            for name, path in artifacts.items():
                try:
                    with open(path, "rb") as f:
                        loaded[name] = pickle.load(f)

                except Exception as e:
                    raise CustomException(
                        f"Failed to load artifact '{name}' from path '{path}'. Error: {e}"
                    )


            return (
                loaded['pipeline'],
                loaded['X_test'],
                loaded['y_test'],
                loaded['X_train'],
                loaded['y_train'],
                loaded['feature_names']
            )

        except Exception as e:
            raise CustomException(e)

    def generating_confusion_matrix_image(
            self,
            y_pred,
            y_test,
            artifact_dir
    ):

        confusion_mat = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8,6))
        sns.heatmap(confusion_mat, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Metrics")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        plt.savefig(artifact_dir)
        mlflow.log_artifact(artifact_dir)

        return

    def generating_feature_importance_image(
            self,
            pipeline,
            feature_names,
            artifact_dir
    ):

        importance = pipeline.named_steps[
            "model"
        ].feature_importances_

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importance
        }).sort_values(
            by="importance",
            ascending=False
        )

        plt.figure(figsize=(10, 8))

        sns.barplot(
            data=importance_df.head(20),
            x="importance",
            y="feature"
        )

        plt.title("Top 20 Important Features")
        plt.xlabel("Importance")
        plt.ylabel("Feature")

        plt.tight_layout()

        plt.savefig(
            artifact_dir
        )

        mlflow.log_artifact(
            artifact_dir
        )

        plt.close()

        return

    def generating_evaluation_report(
            self,
            feature_names,
            accuracy,
            precision,
            recall,
            f1,
            roc_auc,
            cm,
            cv_mean,
            cv_std
    ) -> dict:

        report = {
            "model_info": {
                "model_name": self.config.name
            },

            "dataset_info": {
                "train_samples": self.config.train_sample,
                "test_samples": self.config.test_sample,
                "num_features": list(feature_names),
                "sampling_strategy": self.config.sampling_strategy
            },

            "classification_metrics": {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "roc_auc_score": roc_auc
            },

            "confusion_matrix": {
                "true_negative": int(cm[0][0]),
                "false_positive": int(cm[0][1]),
                "false_negative": int(cm[1][0]),
                "true_positive": int(cm[1][1])
            },

            "cross_validation": {
                "cv_mean_score": cv_mean,
                "cv_std_score": cv_std
            },

            "hyperparameters": {
                "learning_rate": self.config.learning_rate,
                "max_depth": self.config.max_depth,
                "n_estimators": self.config.n_estimators,
                "subsample": self.config.subsample,
                "colsample_bytree": self.config.colsample_bytree
            },

            "artifacts": {
                "pipeline_path": str(self.config.pipeline_path),
                "preprocessor_path": str(self.config.preprocessor_path)
            }
        }

        return report

    def plot_and_log_roc_curve(
        self,
        y_test,
        y_prob,
        roc_auc,
        artifact_dir
    ):

        # ROC Curve points
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)

        # Plot ROC Curve
        plt.figure(figsize=(8, 6))
        plt.plot(
            fpr,
            tpr,
            color="darkorange",
            lw=2,
            label=f"ROC Curve (AUC = {roc_auc:.4f})"
        )

        plt.plot(
            [0, 1],
            [0, 1],
            color="navy",
            lw=2,
            linestyle="--",
            label="Random Classifier"
        )

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        plt.grid(True)


        plt.savefig(artifact_dir, bbox_inches="tight")
        plt.close()

        # MLflow Logging
        mlflow.log_metric("roc_auc_score", roc_auc)
        mlflow.log_artifact(artifact_dir)

        return

    def evaluate_model(self):

        try:

            logger.info("Loading pipeline...")
            pipeline, X_test, y_test, X_train, y_train, feature_names = self.load_model_and_data()

            mlflow.set_tracking_uri(uri=os.environ["MLFLOW_TRACKING_URI"])

            mlflow.set_experiment(f"{self.config.name}_pipeline")

            with mlflow.start_run(run_name=f"""{self.config.name}_{self.config.learning_rate}_
                                  {self.config.max_depth}_{self.config.n_estimators}_{self.config.subsample}_
                                  {self.config.colsample_bytree}_{self.config.sampling_strategy}"""):
                

                logger.info("Predict on test data...")
                y_pred = pipeline.predict(X_test)
                y_prob = pipeline.predict_proba(X_test)[:, 1]

                logger.info("Perform cross validation on train data...")
                cv_scores = cross_val_score(
                        estimator=pipeline,
                        X=X_train,
                        y=y_train,
                        cv=5,
                        scoring="f1"
                    )

                logger.info("calculate metrics...")
                accuracy = accuracy_score(y_test,y_pred)
                recall = recall_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                roc_auc = roc_auc_score(y_test, y_prob)
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()

                logger.info("Log metrics and params to mlflow...")
                mlflow.log_metric("accuracy",accuracy)
                mlflow.log_metric("recall_score",recall)
                mlflow.log_metric("precision_score",precision)
                mlflow.log_metric("f1_score",f1)
                mlflow.log_metric("roc_auc_score",roc_auc)
                mlflow.log_metric("cross_val_score_mean",cv_mean)
                mlflow.log_metric("cross_val_score_std",cv_std)

                mlflow.log_param("model",self.config.name)

                mlflow.log_param("learning_rate",self.config.learning_rate)
                mlflow.log_param("max_depth",self.config.max_depth)
                mlflow.log_param("n_estimators",self.config.n_estimators)
                mlflow.log_param("subsample",self.config.subsample)
                mlflow.log_param("colsample_bytree",self.config.colsample_bytree)
                mlflow.log_param("eval_metric","logloss")
                mlflow.log_param("sampling_strategy",self.config.sampling_strategy)


                logger.info("saving classification report...")
                classific_report = classification_report(y_test,y_pred, output_dict=True)
                report_df = pd.DataFrame(classific_report).T
                report_df.to_csv(self.config.classification_report, index=False)
                mlflow.log_artifact(self.config.classification_report)

                logger.info("saving confusion metrics...")

                self.generating_confusion_matrix_image(
                    y_pred=y_pred,
                    y_test=y_test,
                    artifact_dir=self.config.confusion_metrics
                )

                # Feature Importance Plot

                logger.info("saving feature importance...")

                self.generating_feature_importance_image(
                    pipeline=pipeline,
                    feature_names=feature_names,
                    artifact_dir=self.config.feature_importance
                )

                logger.info("Generating report...")
                report = self.generating_evaluation_report(
                    feature_names=feature_names,
                    accuracy=accuracy,
                    precision=precision,
                    recall=recall,
                    f1=f1,
                    roc_auc=roc_auc,
                    cm=confusion_matrix(y_test, y_pred),
                    cv_mean=cv_mean,
                    cv_std=cv_std
                )

                logger.info("Saving report...")
                with open(self.config.evaluation_report, "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=4)

                logger.info("Generating ROC_AUC plot...")
                self.plot_and_log_roc_curve(
                    y_test=y_test,
                    y_prob=y_prob,
                    roc_auc=roc_auc,
                    artifact_dir=self.config.roc_auc_path
                )


                logger.info("Log model...")
                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    name=f"{self.config.name}_model",
                    serialization_format="pickle"    
                )

                return f"Report and model log successfully."


        except Exception as e:
            logger.info(f"Error : {e}")
            raise CustomException(e)

if __name__ == "__main__":

    ModelEvaluation().evaluate_model()