import pandas as pd
import os
import yaml
from LogHandler.custome_exception import CustomException
from LogHandler.logger import logger
import sys
from datetime import datetime
import json


class DataValidationConfig:

    def __init__(self):

        with open("././config/config.yaml","r") as f:
            config = yaml.safe_load(f)

        data_validation = config['data_validation']

        self.load_data_path = data_validation['load_data_path']
        self.validation_report_path = data_validation['validation_report_path']



class DataValidation:

    def __init__(self):
        self.config = DataValidationConfig()

    def load_data(self) -> pd.DataFrame:

        df = pd.read_csv(self.config.load_data_path)

        return df

    def generate_validation_report(self):

        try:
            df = self.load_data()

            total_rows, total_cols = df.shape

            null_counts = df.isnull().sum()
            null_pct = (df.isnull().mean() * 100).round(2)

            duplicate_mask = df.duplicated()
            duplicate_count = int(duplicate_mask.sum())

            columns_info = {}
            for col in df.columns:
                columns_info[col] = {
                    "dtype": str(df[col].dtype),
                    "non_null_count": int(df[col].count()),
                    "null_count": int(null_counts[col]),
                    "null_percentage": float(null_pct[col]),
                    "unique_values": int(df[col].nunique()),
                }

            report = {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "file_info": {
                    "file_name": os.path.basename(self.config.load_data_path),
                    "file_size_kb": round(os.path.getsize(self.config.load_data_path) / 1024, 2),
                },
                "shape": {
                    "total_rows": total_rows,
                    "total_columns": total_cols,
                },
                "columns": list(df.columns),
                "null_summary": {
                    "total_null_values": int(null_counts.sum()),
                    "columns_with_nulls": null_counts[null_counts > 0].index.tolist(),
                    "overall_null_percentage": round(
                        float(null_counts.sum() / (total_rows * total_cols) * 100), 2
                    ) if total_rows and total_cols else 0.0,
                },
                "duplicate_summary": {
                    "duplicate_rows": duplicate_count,
                    "duplicate_percentage": round(duplicate_count / total_rows * 100, 2) if total_rows else 0.0,
                },
                "column_details": columns_info,
                "constant_columns": [c for c in df.columns if df[c].nunique(dropna=False) <= 1],
                "memory_usage_mb": round(df.memory_usage(deep=True).sum() / (1024 ** 2), 3),
            }

            # os.makedirs(self.config.validation_report_path, exist_ok=True)
            with open(self.config.validation_report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=4)

        except Exception as e:
            logger.error(f"Error : {e}")
            raise CustomException(e, sys)

    def main(self):

        try:
            logger.info("Generating validation report...")
            self.generate_validation_report()

            return "Report generated and data validation successful."

        except Exception as e:
            logger.error(f"Error : {e}")
            raise CustomException(e, sys)

if __name__ == "__main__":

    DataValidation().main()