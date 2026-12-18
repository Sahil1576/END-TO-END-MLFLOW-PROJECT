from typing import Literal
from pydantic import BaseModel, Field

YesNo = Literal["Yes", "No"]


class PredictionRequest(BaseModel):
    Gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    Tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: YesNo
    InternetService: Literal["Fiber optic", "DSL", "No"]         
    OnlineSecurity: YesNo
    OnlineBackup: YesNo
    DeviceProtection: YesNo
    TechSupport: YesNo
    StreamingTV: YesNo
    StreamingMovies: YesNo
    Contract: Literal["Monthly", "One year", "Two year"]           
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Manual",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]                                                            
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "Gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "Tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Monthly",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Manual",
                "MonthlyCharges": 85.5,
                "TotalCharges": 1026.0,
            }
        }
    }


class PredictionResponse(BaseModel):
    churn: Literal["Yes", "No"]
    prediction: Literal[0, 1]
    probability: float