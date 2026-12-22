from .stages.data_ingestion import DataIngestion
from .stages.data_validation import DataValidation
from .stages.data_transformation import DataTransformation
from .stages.model_training import ModelTrainer
from .stages.model_evaluation import ModelEvaluation
from .stages.model_register import ModelRegistry
from LogHandler.logger import logger
from LogHandler.custome_exception import CustomException


class PipelineRunner:

    def __init__(
            self,
            data_ingestion,
            data_validation,
            data_transformation,
            model_trainer,
            model_evaluation,
            model_registry
    ):
        
        self.ingestion = data_ingestion
        self.validation = data_validation
        self.transformation = data_transformation
        self.trainer = model_trainer
        self.evaluation = model_evaluation
        self.registry = model_registry

    def run(self):

        try:
            logger.info("====================Starting Data Ingestion====================")
            self.ingestion.read_csv()

            logger.info("====================Starting Data Validation====================")
            self.validation.generate_validation_report()

            logger.info("====================Starting Data Transformation====================")
            self.transformation.prepare_data()

            logger.info("====================Starting Model Training====================")
            self.trainer.train_model()

            logger.info("====================Starting Model Evaluation====================")
            self.evaluation.evaluate_model()

            logger.info("====================Starting Model Registry====================")
            self.registry.register()

            logger.info("Pipeline Completed Successfully.")

        except Exception as e:
            logger.error(f"Pipeline Failed : {e}")
            raise CustomException(e)

if __name__ == "__main__":
    
    PipelineRunner(
        DataIngestion(),
        DataValidation(),
        DataTransformation(),
        ModelTrainer(),
        ModelEvaluation(),
        ModelRegistry()
    ).run()