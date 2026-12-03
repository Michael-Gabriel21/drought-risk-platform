from unittest.mock import patch
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.database import Base, get_db

# Isolated in-memory SQLite database so tests never pollute real data
TEST_DATABASE_URL = "sqlite:///:memory:"
engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base.metadata.create_all(bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["scaler_loaded"] is True


def test_regions_endpoint():
    response = client.get("/regions")
    assert response.status_code == 200
    regions = response.json()
    assert "kano" in regions
    assert "lagos" in regions


def test_manual_prediction_valid():
    payload = {
        "precipitation": 0.0,
        "temperature": 37.5,
        "ndvi": 0.16,
        "soil_moisture": 0.04,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["risk_class"] in [0, 1, 2]
    assert 0 <= body["confidence_percent"] <= 100
    assert "advisory" in body


def test_manual_prediction_rejects_invalid_input():
    # Negative precipitation and NDVI > 1.0 should trigger FastAPI validation (422)
    payload = {
        "precipitation": -15.0,
        "temperature": 30.0,
        "ndvi": 1.8,
        "soil_moisture": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


@patch("app.main.fetch_live_climate")
def test_live_prediction_and_db_logging(mock_weather):
    mock_weather.return_value = {
        "precipitation": 0.0,
        "temperature": 26.0,
        "soil_moisture": 0.046,
    }

    response = client.get("/predict/live?region=kano")
    assert response.status_code == 200
    body = response.json()
    assert body["location"] == "Kano (Sudan Savanna)"
    assert body["risk_class"] in [0, 1, 2]

    # Verify the prediction was persisted to the database
    history_res = client.get("/predictions?limit=5")
    assert history_res.status_code == 200
    history = history_res.json()
    assert len(history) >= 1
    assert history[0]["location"] == "Kano (Sudan Savanna)"