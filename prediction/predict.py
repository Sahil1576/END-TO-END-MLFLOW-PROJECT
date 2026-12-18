from LogHandler.custome_exception import CustomException
import yaml
import pickle
import pandas as pd
from database.db_connection import insert_prediction

with open("././config/config.yaml", 'r') as f:
    config = yaml.safe_load(f)

pipeline_path = config['model_registry']['pipeline_path']

preprocessor_path = config['model_evaluation']['preprocessor_path']

with open(pipeline_path, "rb") as f:
    pipeline = pickle.load(f)

with open(preprocessor_path, "rb") as f:
    preprocessor = pickle.load(f)


def prediction(
    Gender : str,
    SeniorCitizen : int,
    Partner : str,
    Dependents : str,
    Tenure : int,
    PhoneService : str,
    MultipleLines : str,
    InternetService : str,
    OnlineSecurity : str,
    OnlineBackup : str,
    DeviceProtection : str,
    TechSupport : str,
    StreamingTV : str,
    StreamingMovies : str,
    Contract : str,
    PaperlessBilling : str,
    PaymentMethod : str,
    MonthlyCharges : float,
    TotalCharges : float
) -> dict:

    try:

        data = {
            "Gender": Gender,                
            "SeniorCitizen": SeniorCitizen,
            "Partner": Partner,
            "Dependents": Dependents,
            "Tenure": Tenure,
            "PhoneService": PhoneService,
            "MultipleLines": MultipleLines,
            "InternetService": InternetService,
            "OnlineSecurity": OnlineSecurity,
            "OnlineBackup": OnlineBackup,
            "DeviceProtection": DeviceProtection,
            "TechSupport": TechSupport,
            "StreamingTV": StreamingTV,
            "StreamingMovies": StreamingMovies,
            "Contract": Contract,
            "PaperlessBilling": PaperlessBilling,
            "PaymentMethod": PaymentMethod,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges
        }

        df = pd.DataFrame([data])

        processed_df = preprocessor.transform(df)

        pred = int(pipeline.predict(processed_df)[0])
        proba = float(pipeline.predict_proba(processed_df)[0][1])

        insert_prediction(
            data=data,
            churn="Yes" if pred == 1 else "No",
            probability=proba
        )

        return {
            "churn": "Yes" if pred == 1 else "No",
            "prediction": pred,
            "probability": proba,
        }

    except Exception as e:
        raise CustomException(e)

if __name__ == "__main__":

    result = prediction(
        Gender="Male",
        SeniorCitizen=0,
        Partner="Yes",
        Dependents="Yes",
        Tenure=36,
        PhoneService="No",
        MultipleLines="No",
        InternetService="Fiber optic",
        OnlineSecurity="No",
        OnlineBackup="No",
        DeviceProtection="No",
        TechSupport="No",
        StreamingTV="Yes",
        StreamingMovies="Yes",
        Contract="Monthly",
        PaperlessBilling="Yes",
        PaymentMethod="Bank transfer (automatic)",
        MonthlyCharges=150.65,
        TotalCharges=1026.0
    )

    print(f"Prediction : {result['churn']} \nProbability : {result['probability']}")