import os
import re
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from flask_session import Session
from google import genai

from prompts import PROMPTS

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")

# Server-side session storage, still session-only, no database
app.config["SESSION_TYPE"] = "filesystem"
app.config["SESSION_FILE_DIR"] = str(BASE_DIR / ".flask_session")
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_USE_SIGNER"] = True
app.config["SESSION_COOKIE_NAME"] = "mindcoach_session"
app.config["SESSION_COOKIE_HTTPONLY"] = True

Session(app)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

MAX_SESSION_MESSAGES = 30
TRANSCRIPT_TAIL_MESSAGES = 12


def safe_text(value) -> str:
    return (value or "").strip()


def get_profile():
    return session.get("profile")


def get_messages():
    return session.get("messages", [])


def save_messages(messages):
    session["messages"] = messages[-MAX_SESSION_MESSAGES:]


def initial_greeting(profile: dict) -> str:
    name = profile.get("name") or "there"
    concern = profile.get("main_concern") or "what's been on your mind"
    goal = profile.get("goal") or "feeling better"
    return (
        f"Hi {name}. I am glad you’re here. "
        f"I’ll keep this focused on {concern.lower()} and help you work toward {goal.lower()}. "
        "What would you like to talk through first today?"
    )


def build_system_instruction(profile: dict) -> str:
    base = PROMPTS["mind_coach"]
    profile_block = f"""
USER PROFILE
Name: {profile.get("name", "")}
Age: {profile.get("age", "")}
Occupation: {profile.get("occupation", "")}
Main concern: {profile.get("main_concern", "")}
Current feeling: {profile.get("feeling", "")}
Goal: {profile.get("goal", "")}
Stress coping style: {profile.get("stress_method", "")}
Extra notes: {profile.get("notes", "")}
""".strip()

    return f"{base}\n\n{profile_block}"


def build_input_prompt(user_message: str) -> str:
    messages = get_messages()[-TRANSCRIPT_TAIL_MESSAGES:]

    transcript_lines = [
        "Conversation transcript:",
    ]

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            transcript_lines.append(f"User: {content}")
        else:
            transcript_lines.append(f"Assistant: {content}")

    transcript_lines.append(f"User: {user_message}")
    transcript_lines.append("Assistant:")

    return "\n".join(transcript_lines)


def contains_crisis_language(text: str) -> bool:
    t = text.lower()

    patterns = [
        r"\bsuicid(e|al)\b",
        r"\bkill myself\b",
        r"\bend my life\b",
        r"\bself-harm\b",
        r"\bhurt myself\b",
        r"\bno reason to live\b",
        r"\bwant to die\b",
        r"\bcut myself\b",
        r"\bhurt someone\b",
        r"\bkill someone\b",
    ]

    return any(re.search(p, t) for p in patterns)


def crisis_response() -> str:
    return (
        "I’m really sorry you’re dealing with this. I can’t help with self-harm or violence. "
        "Please contact your local emergency services now if you might act on these thoughts, "
        "and reach out to a trusted person nearby so you are not alone. "
        "If you are in immediate danger, go to the nearest emergency room or call emergency help right now."
    )


@app.route("/")
def index():
    profile = get_profile()
    messages = get_messages()
    return render_template("index.html", profile=profile, messages=messages)


@app.route("/setup", methods=["POST"])
def setup():
    profile = {
        "name": safe_text(request.form.get("name")),
        "age": safe_text(request.form.get("age")),
        "occupation": safe_text(request.form.get("occupation")),
        "main_concern": safe_text(request.form.get("main_concern")),
        "feeling": safe_text(request.form.get("feeling")),
        "goal": safe_text(request.form.get("goal")),
        "stress_method": safe_text(request.form.get("stress_method")),
        "notes": safe_text(request.form.get("notes")),
    }

    if not profile["name"]:
        profile["name"] = "Friend"

    session["profile"] = profile
    session["messages"] = [
        {"role": "assistant", "content": initial_greeting(profile)}
    ]

    return redirect(url_for("index"))


@app.route("/chat", methods=["POST"])
def chat():
    profile = get_profile()
    if not profile:
        return jsonify({"error": "Profile not set"}), 400

    if not request.is_json:
        return jsonify({"error": "Expected JSON"}), 400

    user_message = safe_text(request.json.get("message"))
    if not user_message:
        return jsonify({"error": "Message is empty"}), 400

    messages = get_messages()

    # Save user message first
    messages.append({"role": "user", "content": user_message})

    if contains_crisis_language(user_message):
        assistant_text = crisis_response()
        messages.append({"role": "assistant", "content": assistant_text})
        save_messages(messages)
        session.modified = True
        return jsonify({"reply": assistant_text})

    if client is None:
        assistant_text = (
            "Gemini API key is missing on the server. "
            "Set GEMINI_API_KEY in your .env file and restart the app."
        )
        messages.append({"role": "assistant", "content": assistant_text})
        save_messages(messages)
        session.modified = True
        return jsonify({"reply": assistant_text}), 500

    system_instruction = build_system_instruction(profile)
    prompt = build_input_prompt(user_message)

    try:
        interaction = client.interactions.create(
            model=GEMINI_MODEL,
            system_instruction=system_instruction,
            input=prompt,
            generation_config={
                "temperature": 0.7,
            },
        )
        assistant_text = (interaction.output_text or "").strip()

        if not assistant_text:
            assistant_text = (
                "I’m here with you. Tell me a little more about what is going on, "
                "and we’ll break it down together."
            )

    except Exception as e:
        assistant_text = (
            "Something went wrong while contacting Gemini. "
            "Check your API key, model name, and internet connection."
        )
        print("Gemini error:", e)

    messages.append({"role": "assistant", "content": assistant_text})
    save_messages(messages)
    session.modified = True

    return jsonify({"reply": assistant_text})


@app.route("/reset", methods=["POST"])
def reset():
    session.clear()
    return redirect(url_for("index"))


if __name__ == "__main__":
    session_dir = BASE_DIR / ".flask_session"
    session_dir.mkdir(exist_ok=True)

    app.run(debug=True)