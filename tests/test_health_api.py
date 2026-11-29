
from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["application"] == "Enterprise Knowledge Agent"
    assert data["status"] == "running"
    assert data["documentation"] == "/docs"


def test_health_endpoint():
    response = client.get("/health/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["message"] == (
        "Enterprise Knowledge Agent API is running."
    )


def test_swagger_documentation_endpoint():
    response = client.get("/docs")

    assert response.status_code == 200


def test_openapi_schema_endpoint():
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert schema["info"]["title"] == "Enterprise Knowledge Agent"
    assert "/health/" in schema["paths"]
