"""FastAPI TestClient tests for src/api/main.py."""

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    """Verify GET /health returns status ok and scenario count."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["scenarios_count"] >= 10


def test_get_scenarios_and_cors() -> None:
    """Verify GET /scenarios returns available scenarios, supports filters, and includes CORS headers."""
    resp = client.get("/scenarios", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") in ("*", "http://localhost:5173")
    data = resp.json()
    assert len(data) >= 10

    resp_c = client.get("/scenarios?road_class=C")
    assert resp_c.status_code == 200
    data_c = resp_c.json()
    assert len(data_c) > 0
    assert all(row["road_class"] == "C" for row in data_c)


def test_get_playback_5s_at_100hz_and_404() -> None:
    """Verify GET /playback/{scenario_id} returns 500 samples (5s @ 100 Hz) and 404 for missing."""
    resp = client.get("/playback/scenario_0000")
    assert resp.status_code == 200
    body = resp.json()
    assert body["sample_rate_hz"] == 100
    expected_keys = [
        "time_s",
        "raw_body_acc",
        "processed_body_acc",
        "fused_body_acc",
        "raw_suspension_travel",
        "processed_suspension_travel",
        "fused_suspension_travel",
        "fused_body_disp",
        "fused_wheel_disp",
        "fused_road_elevation",
        "fused_road_std",
        "true_road_elevation",
        "twin_body_acc",
        "dropout_mask",
        "anomaly_mask",
    ]
    for k in expected_keys:
        assert k in body
        assert len(body[k]) == 500
    assert all(isinstance(v, bool) for v in body["dropout_mask"])
    assert all(isinstance(v, bool) for v in body["anomaly_mask"])

    resp_404 = client.get("/playback/does_not_exist")
    assert resp_404.status_code == 404


def test_post_predict() -> None:
    """Verify POST /predict returns aw prediction, conformal interval, and supported flag."""
    payload = {
        "road_class": "C",
        "speed_kmh": 60.0,
        "sprung_mass_kg": 300.0,
        "damping_setting": "medium",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["ci_lower"] <= body["aw_pred"] <= body["ci_upper"]
    assert isinstance(body["supported"], bool)
    assert isinstance(body["comfort_class"], str)


def test_post_recommend() -> None:
    """Verify POST /recommend returns 3 damping options and picks lowest-UCB setting."""
    payload = {
        "road_class": "B",
        "speed_kmh": 50.0,
        "sprung_mass_kg": 320.0,
    }
    resp = client.post("/recommend", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["options"]) == 3
    assert body["recommended_damping"] in {"soft", "medium", "firm"}
    assert isinstance(body["supported"], bool)
    best_opt = min(body["options"], key=lambda o: o["ci_upper"])
    assert body["recommended_damping"] == best_opt["damping_setting"]


def test_get_validation() -> None:
    """Verify GET /validation returns CV/stress, Phase 6 OOD/coverage, and ablation tables."""
    resp = client.get("/validation")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["metrics_summary"]) == 6
    assert len(body["phase6_summary"]) == 2
    assert len(body["ablation_summary"]) == 4
    assert body["recommender_count"] == 50
