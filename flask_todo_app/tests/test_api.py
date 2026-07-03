def test_list_tasks_empty(client):
    response = client.get("/api/tasks")
    assert response.status_code == 200
    assert response.get_json() == []


def test_create_task(client):
    response = client.post("/api/tasks", json={"title": "Ship feature", "priority": "high"})
    assert response.status_code == 201
    body = response.get_json()
    assert body["title"] == "Ship feature"
    assert body["done"] is False


def test_create_task_missing_title_returns_400(client):
    response = client.post("/api/tasks", json={"description": "no title"})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_create_task_invalid_priority_returns_400(client):
    response = client.post("/api/tasks", json={"title": "x", "priority": "urgent"})
    assert response.status_code == 400


def test_get_task(client):
    created = client.post("/api/tasks", json={"title": "Read book"}).get_json()
    response = client.get(f"/api/tasks/{created['id']}")
    assert response.status_code == 200
    assert response.get_json()["title"] == "Read book"


def test_get_missing_task_returns_404(client):
    response = client.get("/api/tasks/999")
    assert response.status_code == 404


def test_update_task(client):
    created = client.post("/api/tasks", json={"title": "Draft"}).get_json()
    response = client.put(f"/api/tasks/{created['id']}", json={"done": True})
    assert response.status_code == 200
    assert response.get_json()["done"] is True


def test_delete_task(client):
    created = client.post("/api/tasks", json={"title": "Temp"}).get_json()
    response = client.delete(f"/api/tasks/{created['id']}")
    assert response.status_code == 204

    response = client.get(f"/api/tasks/{created['id']}")
    assert response.status_code == 404
