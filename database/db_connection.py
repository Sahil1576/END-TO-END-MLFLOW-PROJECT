import os
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
from LogHandler.custome_exception import CustomException
import pandas as pd

load_dotenv()

def get_connection():
    try:
        conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            port=os.getenv("DB_PORT", "5432"),
            dbname=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
        )
        return conn
    except Exception as e:
        raise CustomException(e)


def insert_prediction(data: dict, churn: int, probability: float):
    query = """
    INSERT INTO predictions (
        gender, senior_citizen, partner, dependents, tenure,
        phone_service, multiple_lines, internet_service, online_security,
        online_backup, device_protection, tech_support, streaming_tv,
        streaming_movies, contract, paperless_billing, payment_method,
        monthly_charges, total_charges, churn, probability
    )
    VALUES (
        %(gender)s, %(senior_citizen)s, %(partner)s, %(dependents)s, %(tenure)s,
        %(phone_service)s, %(multiple_lines)s, %(internet_service)s, %(online_security)s,
        %(online_backup)s, %(device_protection)s, %(tech_support)s, %(streaming_tv)s,
        %(streaming_movies)s, %(contract)s, %(paperless_billing)s, %(payment_method)s,
        %(monthly_charges)s, %(total_charges)s, %(churn)s, %(probability)s
    )
    RETURNING id;
    """

    values = {
        "gender": data["Gender"],
        "senior_citizen": data["SeniorCitizen"],
        "partner": data["Partner"],
        "dependents": data["Dependents"],
        "tenure": data["Tenure"],
        "phone_service": data["PhoneService"],
        "multiple_lines": data["MultipleLines"],
        "internet_service": data["InternetService"],
        "online_security": data["OnlineSecurity"],
        "online_backup": data["OnlineBackup"],
        "device_protection": data["DeviceProtection"],
        "tech_support": data["TechSupport"],
        "streaming_tv": data["StreamingTV"],
        "streaming_movies": data["StreamingMovies"],
        "contract": data["Contract"],
        "paperless_billing": data["PaperlessBilling"],
        "payment_method": data["PaymentMethod"],
        "monthly_charges": data["MonthlyCharges"],
        "total_charges": data["TotalCharges"],
        "churn": churn,
        "probability": probability,
    }

    conn = get_connection()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(query, values)
            return cur.fetchone()[0]
    except Exception as e:
        raise CustomException(e)
    finally:
        conn.close()


def get_predictions(limit=10) -> list[dict]:
    query = """
    SELECT
        gender            AS "Gender",
        senior_citizen    AS "SeniorCitizen",
        partner           AS "Partner",
        dependents        AS "Dependents",
        tenure            AS "Tenure",
        phone_service     AS "PhoneService",
        multiple_lines    AS "MultipleLines",
        internet_service  AS "InternetService",
        online_security   AS "OnlineSecurity",
        online_backup     AS "OnlineBackup",
        device_protection AS "DeviceProtection",
        tech_support      AS "TechSupport",
        streaming_tv      AS "StreamingTV",
        streaming_movies  AS "StreamingMovies",
        contract          AS "Contract",
        paperless_billing AS "PaperlessBilling",
        payment_method    AS "PaymentMethod",
        monthly_charges   AS "MonthlyCharges",
        total_charges     AS "TotalCharges",
        churn             AS "Churn"
    FROM predictions
    ORDER BY created_at DESC
    LIMIT %s;
    """
    conn = get_connection()
    try:
        with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, (limit,))
            return [dict(row) for row in cur.fetchall()]
    except Exception as e:
        raise CustomException(e)
    finally:
        conn.close()


if __name__ == "__main__":

    data = {
        "Gender": "Male",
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
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.50,
        "TotalCharges": 1026.00
    }

    churn = 1
    probability = 0.82
    insert_prediction(data=data, churn=churn, probability=probability)

    print(pd.DataFrame(get_predictions(limit=2000)))