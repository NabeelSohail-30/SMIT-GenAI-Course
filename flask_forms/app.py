from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
)

app = Flask(__name__)
app.secret_key = "lecture-secret-key"

# In-memory storage
subscribers = []
tasks = []


# -----------------------------
# Home Page
# -----------------------------
@app.route("/")
def index():
    return render_template(
        "index.html",
        subscribers=subscribers,
        tasks=tasks,
    )


# -----------------------------
# Subscribe Form
# -----------------------------
@app.route("/subscribe", methods=["GET", "POST"])
def subscribe():

    if request.method == "POST":

        email = request.form.get("email", "").strip()

        if not email:
            flash("Email is required.", "error")
            return redirect(url_for("subscribe"))

        subscribers.append(email)

        flash(f"{email} subscribed successfully!", "success")
        return redirect(url_for("index"))

    return render_template("subscribe.html")


# -----------------------------
# Add Task (POST-Redirect-GET)
# -----------------------------
@app.route("/tasks", methods=["POST"])
def add_task():

    title = request.form.get("title", "").strip()

    if not title:
        flash("Task title cannot be empty.", "error")
        return redirect(url_for("index"))

    tasks.append(title)

    flash("Task added successfully.", "success")

    return redirect(url_for("index"))


# -----------------------------
# Validation Example
# -----------------------------
def validate_signup(data):

    errors = []

    if not data.get("username", "").strip():
        errors.append("Username is required.")

    if "@" not in data.get("email", ""):
        errors.append("Enter a valid email.")

    age = data.get("age", "").strip()

    if age and not age.isdigit():
        errors.append("Age must be numeric.")

    return errors


@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        form = request.form.to_dict()

        errors = validate_signup(form)

        if errors:
            return render_template(
                "signup.html",
                errors=errors,
                data=form,
            )

        flash("Account created successfully!", "success")

        return redirect(url_for("index"))

    return render_template(
        "signup.html",
        errors=[],
        data={},
    )


if __name__ == "__main__":
    app.run(debug=True)