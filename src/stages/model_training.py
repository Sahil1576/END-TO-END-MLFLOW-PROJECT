
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import yaml
import pickle
from xgboost import XGBClassifier
from LogHandler.logger import logger
from LogHandler.custome_exception import CustomException

class ModelTrainerConfig:

    def __init__(self):
        with open("././config/config.yaml", "r") as f:
            config = yaml.safe_load(f)

        model_trainer = config['model_training']

        self.X_train_data_path = model_trainer['X_train_data_path']
        self.y_train_data_path = model_trainer['y_train_data_path']

        self.pipeline_path = model_trainer['pipeline_path']
        self.preprocessor_path = model_trainer['preprocessor_path']

        model = config['model']

        self.learning_rate = model['learning_rate']
        self.max_depth = model['max_depth']
        self.n_estimators = model['n_estimators']
        self.subsample = model['subsample']
        self.colsample_bytree = model['colsample_bytree']
        self.eval_metric = model['eval_metric']
        self.random_state = model['random_state']

        self.sampling_strategy = model['sampling_strategy']


class ModelTrainer:

    def __init__(self):
        self.config = ModelTrainerConfig()

    def load_data(self):
        
        with open(self.config.X_train_data_path, "rb") as f:
            X_train_processed = pickle.load(f)

        with open(self.config.y_train_data_path, "rb") as f:
            y_train = pickle.load(f)


        return X_train_processed, y_train

    def train_model(self):

        try:

            logger.info("Load processed dataset...")
            X_train_processed, y_train = self.load_data()

            logger.info("Creating pipeline...")

            model = XGBClassifier(
                learning_rate=self.config.learning_rate,
                max_depth=self.config.max_depth,
                n_estimators=self.config.n_estimators,
                subsample=self.config.subsample,
                colsample_bytree=self.config.colsample_bytree,
                eval_metric=self.config.eval_metric,
                random_state=self.config.random_state
            )

            pipeline = Pipeline(steps=[
                ("smote", SMOTE(
                    sampling_strategy=self.config.sampling_strategy,
                    random_state=42
                )),
                ("model", model)
            ])

            logger.info("Fit data on pipeline...")

            pipeline.fit(X_train_processed, y_train)


            logger.info("Saving pipeline...")
            with open(self.config.pipeline_path, "wb") as f:
                pickle.dump(pipeline, f)

            return "Pipeline saved successfully."

        except Exception as e:
            logger.error(f"Error : {e}")
            raise CustomException(e)

if __name__ == "__main__":

    ModelTrainer().train_model()