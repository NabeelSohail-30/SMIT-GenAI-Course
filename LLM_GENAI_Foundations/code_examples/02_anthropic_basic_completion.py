"""
02 - Basic completion with the Anthropic (Claude) API.

WHAT THIS DEMONSTRATES
    The same request as script 01, sent to a different provider. Read the two
    files side by side: the CONCEPTS are identical, the CODE is not. Three
    differences are called out in comments below - system prompt placement,
    a required max_tokens, and content blocks instead of a plain string.

PAIRS WITH
    lectures/08_comparing_providers.txt
    lectures/11_system_vs_user_prompts.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env        # then paste your key into it
    python 02_anthropic_basic_completion.py
"""

import os
import sys

import anthropic
from dotenv import load_dotenv

# VERIFY BEFORE CLASS: check the current model list at
# https://docs.anthropic.com/en/docs/about-claude/models
# This is the small/cheap tier, which is plenty for these demos. Swap to a
# larger model (e.g. "claude-sonnet-5") if you want to show a quality contrast.
MODEL = "claude-haiku-4-5-20251001"

# Identical to script 01 on purpose - see script 06 for the side-by-side.
SYSTEM_PROMPT = "You are a concise programming instructor for absolute beginners."
USER_PROMPT = "Explain what an API key is in exactly two sentences."


def main():
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("ERROR: ANTHROPIC_API_KEY not found.\n"
                 "Copy .env.example to .env and paste your key into it. "
                 "See lectures/07_getting_api_keys.txt")

    client = anthropic.Anthropic(api_key=api_key)

    print("=" * 70)
    print(f"ANTHROPIC  |  model: {MODEL}")
    print("=" * 70)
    print(f"System: {SYSTEM_PROMPT}")
    print(f"User:   {USER_PROMPT}\n")

    try:
        response = client.messages.create(
            model=MODEL,
            # DIFFERENCE 1: the system prompt is a SEPARATE top-level parameter,
            # NOT an entry in the messages list. Appending a {"role": "system"}
            # message here would be rejected.
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": USER_PROMPT},
            ],
            # DIFFERENCE 2: max_tokens is REQUIRED here. Omit it and the request
            # fails. On OpenAI and Gemini the equivalent is optional.
            max_tokens=200,
            temperature=0.7,
        )
    except anthropic.AuthenticationError:
        sys.exit("ERROR: Your ANTHROPIC_API_KEY was rejected. Check for typos "
                 "or a revoked key at https://console.anthropic.com/settings/keys")
    except anthropic.RateLimitError:
        sys.exit("ERROR: Rate limited or out of credit. Check your balance at "
                 "https://console.anthropic.com/settings/billing")
    except anthropic.APIConnectionError:
        sys.exit("ERROR: Could not reach the API. Check your internet connection.")
    except anthropic.APIError as exc:
        sys.exit(f"ERROR: The API returned an error: {exc}")

    # DIFFERENCE 3: content is a LIST OF BLOCKS, each with a type, not a plain
    # string. Here there is one block of type "text". This looks like needless
    # indirection until script 15, where a single response contains both a text
    # block AND a tool_use block - then the design makes sense.
    print("RESPONSE")
    print("-" * 70)
    for block in response.content:
        if block.type == "text":
            print(block.text)

    # Note the field names differ from OpenAI's: input_tokens / output_tokens
    # rather than prompt_tokens / completion_tokens, and there is no total.
    # Any cost-tracking code you write is provider-specific (lectures/10).
    print("\nUSAGE")
    print("-" * 70)
    print(f"  input tokens : {response.usage.input_tokens}")
    print(f"  output tokens: {response.usage.output_tokens}")
    # "end_turn" = finished naturally. "max_tokens" = truncated by your cap.
    print(f"  stop reason  : {response.stop_reason}")


if __name__ == "__main__":
    main()
