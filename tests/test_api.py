import io

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

FRAUD_SAMPLE = {
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "nameOrig": "C1305486145",
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "nameDest": "C553264065",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}

LEGIT_SAMPLE = {
    "step": 1,
    "type": "PAYMENT",
    "amount": 9839.64,
    "nameOrig": "C1231006815",
    "oldbalanceOrg": 170136.0,
    "newbalanceOrig": 160296.36,
    "nameDest": "M1979787155",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_home_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "PayGuard" in response.text


def test_predict_fraud_sample():
    response = client.post("/predict", json=FRAUD_SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["fraud_probability"] > 0.9
    assert body["risk_level"] == "High"
    assert len(body["top_reasons"]) == 3


def test_predict_legit_sample():
    response = client.post("/predict", json=LEGIT_SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["fraud_probability"] < 0.5
    assert body["risk_level"] == "Low"


def test_predict_invalid_input():
    bad = dict(FRAUD_SAMPLE, amount=-5)
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_csv():
    csv_data = (
        "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest\n"
        "1,TRANSFER,181.0,C1305486145,181.0,0.0,C553264065,0.0,0.0\n"
        "1,PAYMENT,9839.64,C1231006815,170136.0,160296.36,M1979787155,0.0,0.0\n"
    )
    response = client.post(
        "/predict/csv",
        files={"file": ("test.csv", io.BytesIO(csv_data.encode()), "text/csv")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_rows"] == 2
    assert set(body.keys()) >= {"flagged_count", "flagged_amount", "flagged_rows"}


def test_predict_csv_missing_columns():
    csv_data = "step,type,amount\n1,TRANSFER,100\n"
    response = client.post(
        "/predict/csv",
        files={"file": ("bad.csv", io.BytesIO(csv_data.encode()), "text/csv")},
    )
    assert response.status_code == 422
