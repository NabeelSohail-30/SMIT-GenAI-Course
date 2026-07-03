from flask import Blueprint, flash, redirect, render_template, request, session, url_for

from app.models import Task, db

main_bp = Blueprint("main", __name__)

VALID_FILTERS = {"all", "active", "done"}


@main_bp.route("/")
def index():
    # ?filter=active|done|all overrides the session; otherwise we remember
    # the visitor's last choice in the session cookie.
    requested_filter = request.args.get("filter")
    if requested_filter in VALID_FILTERS:
        session["filter"] = requested_filter
    current_filter = session.get("filter", "all")

    query = Task.query.order_by(Task.created_at.desc())
    if current_filter == "active":
        query = query.filter_by(done=False)
    elif current_filter == "done":
        query = query.filter_by(done=True)

    tasks = query.all()
    return render_template("index.html", tasks=tasks, current_filter=current_filter)


@main_bp.route("/tasks", methods=["POST"])
def add_task():
    title = request.form.get("title", "").strip()
    priority = request.form.get("priority", "normal")

    if not title:
        flash("Title is required.", "error")
        return redirect(url_for("main.index"))

    task = Task(title=title, description=request.form.get("description", ""), priority=priority)
    db.session.add(task)
    db.session.commit()
    flash(f'Task "{title}" added.', "success")
    return redirect(url_for("main.index"))


@main_bp.route("/tasks/<int:task_id>/edit", methods=["GET", "POST"])
def edit_task(task_id):
    task = Task.query.get_or_404(task_id)

    if request.method == "POST":
        title = request.form.get("title", "").strip()
        if not title:
            flash("Title is required.", "error")
            return render_template("edit.html", task=task)

        task.title = title
        task.description = request.form.get("description", "")
        task.priority = request.form.get("priority", "normal")
        db.session.commit()
        flash("Task updated.", "success")
        return redirect(url_for("main.index"))

    return render_template("edit.html", task=task)


@main_bp.route("/tasks/<int:task_id>/toggle", methods=["POST"])
def toggle_task(task_id):
    task = Task.query.get_or_404(task_id)
    task.done = not task.done
    db.session.commit()
    return redirect(url_for("main.index"))


@main_bp.route("/tasks/<int:task_id>/delete", methods=["POST"])
def delete_task(task_id):
    task = Task.query.get_or_404(task_id)
    db.session.delete(task)
    db.session.commit()
    flash(f'Task "{task.title}" deleted.', "success")
    return redirect(url_for("main.index"))
