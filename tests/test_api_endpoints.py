from fastapi.testclient import TestClient

from app.api.static_recommend.choose_path import PathChooser
from app.api.main import app, get_recommend_graph, get_path_chooser
from tests.fake_graph import FakeGraphReader


def make_client(reader, path=None):
    """`path`: what the LLM that picks the home path answers; by default nothing it can use."""
    app.dependency_overrides[get_recommend_graph] = lambda: reader
    chooser = PathChooser(lambda messages, schema: path or {})
    app.dependency_overrides[get_path_chooser] = lambda: chooser
    return TestClient(app)


def test_api_endpoints_respond_with_the_fake_graph():
    reader = FakeGraphReader()
    client = make_client(reader)
    try:
        recommend = client.post("/recommend", json={"player_id": "u1", "limit": 5, "lang": "en"})
        assert recommend.status_code == 200
        assert len(recommend.json()["recommendations"]) == 5

        popular = client.post("/recommend", json={"player_id": None, "limit": 3, "lang": "en"})
        assert [item["appid"] for item in popular.json()["recommendations"]] == ["10", "30", "20"]

        players = client.get("/players/sample", params={"limit": 3})
        assert [player["player_id"] for player in players.json()["players"]] == ["p1", "p2", "p3"]

        reviews = client.get("/games/10/reviews", params={"limit": 1})
        assert reviews.json()["reviews"][0]["votes_up"] == 10
    finally:
        app.dependency_overrides.clear()
