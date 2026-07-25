"""
07 - Streaming a response from OpenAI, token by token.

WHAT THIS DEMONSTRATES
    The difference between waiting for a whole response and receiving it in
    pieces as it is generated. The script runs the SAME prompt both ways and
    times each, so you can see that streaming does not reduce total time - it
    only reduces the time until something appears.

PAIRS WITH
    lectures/09_streaming_responses.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 07_streaming_openai.py
"""

import os
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI, APIError

MODEL = "gpt-4o-mini"  # VERIFY BEFORE CLASS

# Deliberately asks for a longish answer - streaming is invisible on short ones.
PROMPT = ("Explain in about 150 words why virtual environments matter in "
          "Python projects, for a beginner.")


def run_without_streaming(client):
    print("=" * 70)
    print("1. WITHOUT STREAMING - watch the silence")
    print("=" * 70)
    started = time.time()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=300,
    )

    # Nothing was printable until this line. The whole answer arrived at once.
    elapsed = time.time() - started
    print(response.choices[0].message.content)
    print(f"\n  >> nothing on screen for {elapsed:.1f}s, then everything at once")
    return elapsed


def run_with_streaming(client):
    print("\n" + "=" * 70)
    print("2. WITH STREAMING - watch it type")
    print("=" * 70)
    started = time.time()
    first_token_at = None

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=300,
        stream=True,          # <-- the entire change to the request
    )

    # If you need the complete text afterwards (to log it, or to append to a
    # conversation history - see script 17), you MUST accumulate it yourself.
    # Forgetting this is a classic bug: the user saw the answer but your
    # history holds an empty string.
    collected = []

    for chunk in stream:
        # Not every chunk carries text. Some are metadata about the stream
        # starting or finishing, so always check before using the value.
        delta = chunk.choices[0].delta.content
        if delta:
            if first_token_at is None:
                first_token_at = time.time() - started
            collected.append(delta)
            # end="" and flush=True are what make it appear live rather than
            # sitting in Python's output buffer until the loop ends.
            print(delta, end="", flush=True)

    elapsed = time.time() - started
    full_text = "".join(collected)
    print(f"\n\n  >> first text appeared after {first_token_at:.2f}s")
    print(f"  >> finished after {elapsed:.1f}s")
    print(f"  >> accumulated {len(full_text)} characters into a variable")
    return elapsed, first_token_at


def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("ERROR: OPENAI_API_KEY not found. Copy .env.example to .env "
                 "and add your key. See lectures/07_getting_api_keys.txt")

    client = OpenAI(api_key=api_key)

    try:
        plain_time = run_without_streaming(client)
        stream_time, first_token = run_with_streaming(client)
    except APIError as exc:
        sys.exit(f"ERROR: The API returned an error: {exc}")
    except Exception as exc:
        sys.exit(f"ERROR: Request failed: {exc}")

    print("\n" + "=" * 70)
    print("THE POINT")
    print("=" * 70)
    print(f"  total time, no streaming : {plain_time:.1f}s")
    print(f"  total time, streaming    : {stream_time:.1f}s")
    print(f"  time to FIRST TEXT       : {first_token:.2f}s  <-- this is the win")
    print()
    print("  Streaming made nothing faster. The last token arrived at roughly")
    print("  the same moment either way. What changed is that the user stopped")
    print("  staring at a blank screen. That is perceived latency, and it is")
    print("  what people actually mean when they call an app 'fast'.")


if __name__ == "__main__":
    main()
