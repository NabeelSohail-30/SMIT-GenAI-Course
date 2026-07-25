"""
08 - Streaming a response from Anthropic (Claude), token by token.

WHAT THIS DEMONSTRATES
    The same streaming concept as script 07, in a different SDK. Read the two
    files side by side: identical idea, different API surface. OpenAI uses a
    `stream=True` flag and you iterate the result; Anthropic gives you a
    context manager with a `text_stream` helper.

    Another concrete illustration of lectures/08: concepts transfer, code
    does not.

PAIRS WITH
    lectures/09_streaming_responses.txt
    lectures/08_comparing_providers.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 08_streaming_anthropic.py
"""

import os
import sys
import time

import anthropic
from dotenv import load_dotenv

MODEL = "claude-haiku-4-5-20251001"  # VERIFY BEFORE CLASS

PROMPT = ("Explain in about 150 words why virtual environments matter in "
          "Python projects, for a beginner.")


def main():
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("ERROR: ANTHROPIC_API_KEY not found. Copy .env.example to "
                 ".env and add your key. See lectures/07_getting_api_keys.txt")

    client = anthropic.Anthropic(api_key=api_key)

    print("=" * 70)
    print(f"STREAMING FROM ANTHROPIC  |  model: {MODEL}")
    print("=" * 70)
    print(f"Prompt: {PROMPT}\n")
    print("-" * 70)

    started = time.time()
    first_token_at = None
    collected = []

    try:
        # Anthropic's streaming interface is a context manager rather than a
        # flag on the normal call. Using `with` matters: it guarantees the
        # HTTP connection is closed even if your loop raises partway through.
        with client.messages.stream(
            model=MODEL,
            max_tokens=300,          # still required, exactly as in script 02
            messages=[{"role": "user", "content": PROMPT}],
        ) as stream:
            # `text_stream` yields just the text pieces. The lower-level
            # `stream` object also emits typed events (message_start,
            # content_block_delta, message_stop...) if you need them.
            for text_piece in stream.text_stream:
                if first_token_at is None:
                    first_token_at = time.time() - started
                collected.append(text_piece)
                print(text_piece, end="", flush=True)

            # Available only after the stream is exhausted - which is exactly
            # the "usage arrives last" caveat from lectures/09.
            final_message = stream.get_final_message()

    except anthropic.AuthenticationError:
        sys.exit("\nERROR: Your ANTHROPIC_API_KEY was rejected.")
    except anthropic.RateLimitError:
        sys.exit("\nERROR: Rate limited or out of credit.")
    except anthropic.APIError as exc:
        # Note: a stream can fail HALFWAY, after the user has already seen
        # part of the answer. That "partially succeeded" state has no clean
        # equivalent in normal request/response code - see lectures/09.
        sys.exit(f"\nERROR: Stream failed partway through: {exc}")

    elapsed = time.time() - started
    full_text = "".join(collected)

    print("\n" + "-" * 70)
    print("\nTIMING")
    print("-" * 70)
    print(f"  time to first text : {first_token_at:.2f}s   <-- what users feel")
    print(f"  total time         : {elapsed:.1f}s")
    print(f"  characters buffered: {len(full_text)}")

    print("\nUSAGE (only available once the stream finished)")
    print("-" * 70)
    print(f"  input tokens : {final_message.usage.input_tokens}")
    print(f"  output tokens: {final_message.usage.output_tokens}")

    print("\nCOMPARE WITH SCRIPT 07")
    print("-" * 70)
    print("  OpenAI    : pass stream=True, then `for chunk in stream:` and dig")
    print("              the text out of chunk.choices[0].delta.content")
    print("  Anthropic : `with client.messages.stream(...) as stream:` then")
    print("              `for text in stream.text_stream:` - text directly")
    print()
    print("  Same concept. Different code. Do not copy one into the other.")


if __name__ == "__main__":
    main()
