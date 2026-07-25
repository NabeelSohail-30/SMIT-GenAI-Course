"""
17 - Multi-turn conversation: watching the message history grow.

WHAT THIS DEMONSTRATES
    That "conversation" is not a model feature - it is a Python list your code
    appends to and resends in full on every single call.

    Before each request the script prints the ENTIRE payload being sent, plus a
    running token count and cost estimate. Watch the list grow from 2 entries
    to 8, and watch the per-turn input tokens climb while the user's messages
    stay the same size. That climb is the quadratic cost from lectures/10.

    Then it runs the same conversation WITHOUT history, to prove the model
    remembers nothing on its own.

PAIRS WITH
    lectures/18_multi_turn_conversations_and_state.txt
    lectures/10_cost_and_pricing_models.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 17_multi_turn_conversation_demo.py
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIError

MODEL = "gpt-4o-mini"  # VERIFY BEFORE CLASS

SYSTEM_PROMPT = "You are a friendly study assistant. Keep every answer under 40 words."

# Turns 2-4 deliberately depend on earlier turns, so a stateless run visibly
# breaks: "my name", "that language", "it".
TURNS = [
    "Hi! My name is Ayesha and I'm learning Python.",
    "What's a good first project in that language?",
    "How long would it take me?",
    "What's my name, and what am I learning?",
]


def send(client, messages):
    return client.chat.completions.create(
        model=MODEL, messages=messages, temperature=0.7, max_tokens=120,
    )


def run_with_history(client):
    print("=" * 74)
    print("A. WITH HISTORY - the normal way. Watch the payload grow.")
    print("=" * 74)

    # THIS LIST IS THE ENTIRE "MEMORY" MECHANISM. Nothing else is involved.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    total_input = 0

    for turn_no, user_text in enumerate(TURNS, 1):
        messages.append({"role": "user", "content": user_text})

        print(f"\n{'-' * 74}")
        print(f"TURN {turn_no}  |  sending {len(messages)} messages")
        print("-" * 74)
        for i, msg in enumerate(messages, 1):
            body = msg["content"].replace("\n", " ")
            if len(body) > 52:
                body = body[:49] + "..."
            print(f"   {i}. {msg['role']:<9} | {body}")

        try:
            response = send(client, messages)
        except APIError as exc:
            print(f"   ERROR: {exc}")
            return None

        answer = response.choices[0].message.content.strip()
        total_input += response.usage.prompt_tokens

        print(f"\n   >> reply: {answer}")
        print(f"   >> input tokens this turn: {response.usage.prompt_tokens}"
              f"   (cumulative: {total_input})")

        # Append the model's own reply too, or turn N+1 has no idea what it
        # just said. Forgetting this half is a very common bug.
        messages.append({"role": "assistant", "content": answer})

    return total_input


def run_without_history(client):
    print("\n\n" + "=" * 74)
    print("B. WITHOUT HISTORY - send only the newest message each time")
    print("=" * 74)
    print("  Same questions, but each call gets ONLY the current message.\n")

    for turn_no, user_text in enumerate(TURNS, 1):
        # One message. No system prompt, no prior turns. A blank slate.
        messages = [{"role": "user", "content": user_text}]
        try:
            answer = send(client, messages).choices[0].message.content.strip()
        except APIError as exc:
            print(f"   ERROR: {exc}")
            return
        print(f"  TURN {turn_no} user: {user_text}")
        print(f"          model: {answer}\n")


def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("ERROR: OPENAI_API_KEY not found. Copy .env.example to .env "
                 "and add your key. See lectures/07_getting_api_keys.txt")

    client = OpenAI(api_key=api_key)

    total_input = run_with_history(client)
    run_without_history(client)

    print("=" * 74)
    print("THE POINT")
    print("=" * 74)
    print("  In part A the model answered turn 4 correctly - it knew the name")
    print("  and the topic. Not because it remembered, but because turn 1 was")
    print("  still sitting in the payload we resent.")
    print()
    print("  In part B, with the exact same model and the exact same account,")
    print("  turns 2-4 fall apart. 'That language', 'how long', 'my name' -")
    print("  the model has no idea what any of them refer to.")
    print()
    print("  Every API call is independent. The model is stateless")
    print("  (lectures/05). Conversation is a list in YOUR code.")
    if total_input:
        user_typed = sum(len(t.split()) for t in TURNS)
        print()
        print(f"  COST: we sent {total_input} input tokens across 4 turns, for a")
        print(f"  conversation in which the user typed about {user_typed} words.")
        print("  Per-turn input grew linearly, so the CUMULATIVE cost grows")
        print("  quadratically. Double the turns, roughly quadruple the bill.")
        print()
        print("  Left unbounded, this eventually hits the context window")
        print("  (lectures/03). Real apps must trim: sliding window,")
        print("  summarisation, or a token budget - and always pin the system")
        print("  prompt so it is never the thing that gets dropped.")


if __name__ == "__main__":
    main()
