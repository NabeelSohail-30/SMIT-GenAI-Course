from flask import Flask, request, render_template

app = Flask(__name__)

@app.route("/")
def home():
    return "Home page"

@app.route("/about")
def about():
    return "About page"

@app.route("/contact")
def contact():
    return "Contact page"

@app.route("/users/<int:user_id>")
def show_user(user_id: int):
    # user_id arrives as a real Python int, not a string
    return f"User #{user_id} (type={type(user_id).__name__})"

@app.route("/posts/<string:slug>")
def show_post(slug: str):
    return f"Post slug: {slug}"

@app.route("/files/<path:subpath>")
def show_file(subpath: str):
    # 'path' captures slashes too — useful for nested resources
    return f"File path: {subpath}"

@app.route("/search")
def search():
    query = request.args.get("q", "")               # default "" if missing
    limit = request.args.get("li", default=10, type=int)
    return {"query": query, "limit": limit}


# METHODS

@app.route("/ping", methods=["GET", "POST"])
def ping():
    # request.method tells you which verb was used to reach this function
    return {"method": request.method, "message": "pong"}



@app.route("/signup", methods=["POST"])
def signup():
    username = request.form.get("username", "")
    email = request.form.get("email", "")
    
    if not username or not email:
        return {"error": "username and email are required"}, 400
    return {"created": True, "username": username, "email": email}, 201


@app.route("/api/echo", methods=["POST"])
def echo():
    data = request.get_json(silent=True)   # silent=True -> None instead of an exception on bad JSON
    if data is None:
        return {"error": "expected a JSON body"}, 400
    return {"you_sent": data.get('name')}


# TEMPLATES

@app.route("/index")
def index():
    return render_template("index.html")

@app.route("/index2")
def index2():
    return render_template("index2.html", title="Welcome", user="Nabeel")

@app.route("/tasks")
def tasks():
    tasks = [
        {"title": "Write notebook", "done": True},
        {"title": "Record demo", "done": False},
    ]
    return render_template("tasks.html", tasks=tasks)

@app.route("/tables", methods=["GET", "POST"])
def tables():
    table = []

    if request.method == "POST":
        num = int(request.form["number"])
        for i in range(1, 11):
            table.append(f"{num} × {i} = {num * i}")

    return render_template("tables.html", table=table)


if __name__ == "__main__":
    app.run(debug=True)