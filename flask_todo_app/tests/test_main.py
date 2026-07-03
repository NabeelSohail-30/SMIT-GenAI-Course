def test_index_empty(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"No tasks in" in response.data


def test_add_task_via_form(client):
    response = client.post(
        "/tasks", data={"title": "Write tests", "priority": "high"}, follow_redirects=True
    )
    assert response.status_code == 200
    assert b"Write tests" in response.data


def test_add_task_without_title_flashes_error(client):
    response = client.post("/tasks", data={"title": ""}, follow_redirects=True)
    assert b"Title is required" in response.data


def test_toggle_and_filter(client):
    client.post("/tasks", data={"title": "Buy milk"})
    task_id = 1

    client.post(f"/tasks/{task_id}/toggle")
    response = client.get("/?filter=done")
    assert b"Buy milk" in response.data

    response = client.get("/?filter=active")
    assert b"Buy milk" not in response.data


def test_delete_task(client):
    client.post("/tasks", data={"title": "Temporary"})
    response = client.post("/tasks/1/delete", follow_redirects=True)
    assert b'<span class="title">Temporary</span>' not in response.data


def test_edit_nonexistent_task_404s(client):
    response = client.get("/tasks/999/edit")
    assert response.status_code == 404
    assert b"404" in response.data
