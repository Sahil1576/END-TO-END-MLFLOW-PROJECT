import pandas as pd
import os
import yaml
from LogHandler.custome_exception import CustomException
from LogHandler.logger import logger
import sys
import pickle
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import json
from sklearn.base import TransformerMixin, BaseEstimator
import numpy as np

class DataTransformationConfig:

    def __init__(self):
        with open("././config/config.yaml", 'r') as f:
            config = yaml.safe_load(f)

        data_transformation = config['data_transformation']

        self.test_size = data_transformation['test_size']
        self.validation_report_path = data_transformation['validation_report_path']
        self.load_data_path = data_transformation['load_data_path']
        self.preprocessor_path = data_transformation['preprocessor_path']
        self.feature_names = data_transformation['feature_names']

        self.X_train_data_path = data_transformation['X_train_data_path']
        self.y_train_data_path = data_transformation['y_train_data_path']

        self.X_test_data_path = data_transformation['X_test_data_path']
        self.y_test_data_path = data_transformation['y_test_data_path']


class FixDatatypes(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        numeric_cols = ["MonthlyCharges", "TotalCharges"]

        for col in numeric_cols:
            if col in X.columns:
                X[col] = (
                    X[col]
                    .replace(r'^\s*$', np.nan, regex=True)
                )

                X[col] = pd.to_numeric(
                    X[col],
                    errors="coerce"
                )

        return X



class DataTransformation:

    def __init__(self):
        self.config = DataTransformationConfig()

        self.numerical_features = ['SeniorCitizen','Tenure','MonthlyCharges','TotalCharges']
        
        self.categorical_feautres = ['Gender','Partner','Dependents','PhoneService','MultipleLines','InternetService',
                                'OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies',
                                'Contract','PaperlessBilling','PaymentMethod']


    def load_data_and_report(
            self,
            data_path,
            report_path
    ) -> pd.DataFrame:
    
        df = pd.read_csv(data_path)

        with open(report_path, 'r') as f:
            report = json.load(f)
    
        return df, report


    def save_processed_data(
            self,
            X_train_processed,
            X_test_processed,
            y_train,
            y_test,
            full_pipeline,
            feature_names
    ) -> str:
        
            with open(self.config.X_train_data_path, "wb") as f:
                pickle.dump(X_train_processed, f)

            with open(self.config.X_test_data_path, "wb") as f:
                pickle.dump(X_test_processed, f)

            with open(self.config.y_train_data_path, "wb") as f:
                pickle.dump(y_train, f)

            with open(self.config.y_test_data_path, "wb") as f:
                pickle.dump(y_test, f)

            with open(self.config.preprocessor_path, "wb") as file:
                pickle.dump(full_pipeline, file)

            with open(self.config.feature_names,"wb") as f:
                pickle.dump(feature_names, f)

            return "File saved successfully."
    

    def prepare_data(self):
        try:

            df, report = self.load_data_and_report(
                data_path=self.config.load_data_path,
                report_path=self.config.validation_report_path
            )

            df['Churn'] = df['Churn'].replace({
                "Yes":1,
                "No":0
            })
            df['Churn'] = df['Churn'].astype(int)

            # =========================
            # Data Validation Checks
            # =========================
            null_percentage = report["null_summary"]["overall_null_percentage"]
            duplicate_rows = report["duplicate_summary"]["duplicate_rows"]

            if null_percentage > 5.0:
                logger.info(f"There are total {report['null_summary']['total_null_values']} null values.")
                logger.info(f"There are columns with null values : {report['null_summary']['columns_with_nulls']}")
                raise CustomException(
                    f"Dataset contains {null_percentage}% null values which exceeds threshold.",
                    sys
                )

            if duplicate_rows > 50:
                logger.info(f"There {report['duplicate_summary']['duplicate_rows']} rows are duplicate.")
                logger.info(f"There {report['duplicate_summary']['duplicate_percentage']}% duplicate data.")
                raise CustomException(f"Dataset contains {duplicate_rows} duplicate rows.")

            # =========================
            # Remove Duplicates
            # =========================
            logger.info("Removing duplicate rows...")
            df = df.drop_duplicates()

            # =========================
            # Numerical Pipeline
            # =========================
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="mean")),
                    ("scaler", StandardScaler())
                ]
            )

            # =========================
            # Categorical Pipeline
            # =========================
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))
                ]
            )

            # =========================
            # Combined Preprocessor
            # =========================
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", num_pipeline, self.numerical_features),
                    ("cat", cat_pipeline, self.categorical_feautres)
                ]
            )

            # =========================
            # Full Pipeline
            # =========================

            full_pipeline = Pipeline(
                steps=[
                    ("fixtype", FixDatatypes()),
                    ("preprocessor", preprocessor)
                ]
            )

            X = df.drop(columns=['Churn'])
            y = df['Churn']            

            # =========================
            # validate train test split
            # =========================

            logger.info("validating train test split on dataset...")

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=self.config.test_size, random_state=42)

            logger.info("fit preprocessor on train and test data...")

            X_train_processed = full_pipeline.fit_transform(X_train)
            X_test_processed = full_pipeline.transform(X_test)

            feature_names = (
                full_pipeline.named_steps["preprocessor"]
                .get_feature_names_out()
            )

            # =========================
            # save processed data
            # =========================

            logger.info("Saving processed data...")

            msg = self.save_processed_data(
                X_train_processed,
                X_test_processed,
                y_train,
                y_test,
                full_pipeline,
                feature_names
            )


            return f"train processed, test processed, preprocessor and feature names saved successfully."

        except Exception as e:
            logger.error(f"Error : {e}")
            raise CustomException(e)


if __name__ == "__main__":

    DataTransformation().prepare_data()