from flask import Blueprint, jsonify, request

from app.models import Task, db

api_bp = Blueprint("api", __name__)

VALID_PRIORITIES = {"low", "normal", "high"}


@api_bp.errorhandler(404)
def api_not_found(error):
    return jsonify({"error": "not found"}), 404


@api_bp.route("/tasks", methods=["GET"])
def list_tasks():
    done_param = request.args.get("done")
    query = Task.query
    if done_param is not None:
        query = query.filter_by(done=done_param.lower() == "true")
    tasks = query.order_by(Task.created_at.desc()).all()
    return jsonify([t.to_dict() for t in tasks])


@api_bp.route("/tasks/<int:task_id>", methods=["GET"])
def get_task(task_id):
    task = db.session.get(Task, task_id)
    if task is None:
        return jsonify({"error": f"task {task_id} not found"}), 404
    return jsonify(task.to_dict())


@api_bp.route("/tasks", methods=["POST"])
def create_task():
    data = request.get_json(silent=True)
    if not data or not data.get("title", "").strip():
        return jsonify({"error": "title is required"}), 400

    priority = data.get("priority", "normal")
    if priority not in VALID_PRIORITIES:
        return jsonify({"error": f"priority must be one of {sorted(VALID_PRIORITIES)}"}), 400

    task = Task(
        title=data["title"].strip(),
        description=data.get("description", ""),
        priority=priority,
    )
    db.session.add(task)
    db.session.commit()
    return jsonify(task.to_dict()), 201


@api_bp.route("/tasks/<int:task_id>", methods=["PUT"])
def update_task(task_id):
    task = db.session.get(Task, task_id)
    if task is None:
        return jsonify({"error": f"task {task_id} not found"}), 404

    data = request.get_json(silent=True) or {}
    if "title" in data:
        if not data["title"].strip():
            return jsonify({"error": "title cannot be empty"}), 400
        task.title = data["title"].strip()
    if "description" in data:
        task.description = data["description"]
    if "priority" in data:
        if data["priority"] not in VALID_PRIORITIES:
            return jsonify({"error": f"priority must be one of {sorted(VALID_PRIORITIES)}"}), 400
        task.priority = data["priority"]
    if "done" in data:
        task.done = bool(data["done"])

    db.session.commit()
    return jsonify(task.to_dict())


@api_bp.route("/tasks/<int:task_id>", methods=["DELETE"])
def delete_task(task_id):
    task = db.session.get(Task, task_id)
    if task is None:
        return jsonify({"error": f"task {task_id} not found"}), 404

    db.session.delete(task)
    db.session.commit()
    return "", 204
