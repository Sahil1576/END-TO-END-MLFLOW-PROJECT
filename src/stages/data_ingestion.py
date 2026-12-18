import pandas as pd
import os
import yaml
from LogHandler.custome_exception import CustomException
from LogHandler.logger import logger
import sys
from database.db_connection import get_predictions

class DataIngestionConfig:

    def __init__(self):
        with open("././config/config.yaml","r") as f:
            config = yaml.safe_load(f)

        data_ingestion = config['data_ingestion']

        self.data_path = data_ingestion['data_path']
        self.save_data_path = data_ingestion['save_data_path']

class DataIngestion:

    def __init__(self):
        self.config = DataIngestionConfig()

    def read_csv(self):

        try:
            if os.path.getsize(self.config.data_path) == 0:
                logger.info("File is Empty.")
                raise CustomException("CSV file is Empty.")

            if not self.config.data_path.lower().endswith(".csv"):
                logger.info("Invalid file. Please give CSV file.")
                raise CustomException("Invalid file.")
            
            logger.info("Reading file...")
            # df = pd.read_csv(self.config.data_path)
            csv_df = pd.read_csv(self.config.data_path)
            sql_data = get_predictions(limit=2000)
            sql_df = pd.DataFrame(sql_data)

            df = pd.concat([csv_df, sql_df])

            logger.info("saving file in artifacts...")
            
            df.to_csv(self.config.save_data_path, index=False)

            return "File saved successfully."

        except FileNotFoundError as e:
            logger.exception("File not found!")
            raise CustomException(f"Error : {e}", sys)


if __name__ == "__main__":

    DataIngestion().read_csv()