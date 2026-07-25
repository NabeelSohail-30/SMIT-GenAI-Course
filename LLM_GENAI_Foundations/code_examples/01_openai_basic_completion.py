"""
01 - Basic completion with the OpenAI API.

WHAT THIS DEMONSTRATES
    The smallest useful LLM call: send a system prompt and a user prompt, get
    text back. Also prints the token usage so you can see what you were billed
    for. This is the reference "shape" that scripts 02 and 03 are deliberately
    compared against.

PAIRS WITH
    lectures/01_what_is_an_llm.txt
    lectures/07_getting_api_keys.txt
    lectures/11_system_vs_user_prompts.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env        # then paste your key into it
    python 01_openai_basic_completion.py
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIError, APIConnectionError, AuthenticationError, RateLimitError

# VERIFY BEFORE CLASS: model names change and get deprecated. Check the current
# list at https://platform.openai.com/docs/models and update if this 404s.
MODEL = "gpt-4o-mini"

# Scripts 01, 02 and 03 all send this identical prompt on purpose, so you can
# compare the three providers' answers and response shapes side by side.
SYSTEM_PROMPT = "You are a concise programming instructor for absolute beginners."
USER_PROMPT = "Explain what an API key is in exactly two sentences."


def main():
    load_dotenv()  # reads .env into the environment; does nothing if absent
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        # Fail with a readable message rather than a confusing SDK error later.
        sys.exit("ERROR: OPENAI_API_KEY not found.\n"
                 "Copy .env.example to .env and paste your key into it. "
                 "See lectures/07_getting_api_keys.txt")

    client = OpenAI(api_key=api_key)

    print("=" * 70)
    print(f"OPENAI  |  model: {MODEL}")
    print("=" * 70)
    print(f"System: {SYSTEM_PROMPT}")
    print(f"User:   {USER_PROMPT}\n")

    try:
        response = client.chat.completions.create(
            model=MODEL,
            # OpenAI puts the system prompt INSIDE the messages list, as the
            # first entry. Anthropic does not - see script 02. This is the
            # single most common porting mistake between the two SDKs.
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT},
            ],
            temperature=0.7,   # see lectures/04 - 0.7 is a good general default
            max_tokens=200,    # optional here; a safety cap on cost and length
        )
    except AuthenticationError:
        sys.exit("ERROR: Your OPENAI_API_KEY was rejected. Check for typos or "
                 "a revoked key at https://platform.openai.com/api-keys")
    except RateLimitError:
        sys.exit("ERROR: Rate limited or out of credit. Check your balance at "
                 "https://platform.openai.com/settings/organization/billing")
    except APIConnectionError:
        sys.exit("ERROR: Could not reach the API. Check your internet connection.")
    except APIError as exc:
        sys.exit(f"ERROR: The API returned an error: {exc}")

    # The text is nested: response -> choices[0] -> message -> content.
    # That nesting exists because the API can return several alternatives.
    print("RESPONSE")
    print("-" * 70)
    print(response.choices[0].message.content)

    # Always log usage in real applications - see lectures/10.
    usage = response.usage
    print("\nUSAGE")
    print("-" * 70)
    print(f"  input tokens : {usage.prompt_tokens}")
    print(f"  output tokens: {usage.completion_tokens}")
    print(f"  total        : {usage.total_tokens}")
    # 'stop' = the model finished naturally. 'length' = it was cut off by
    # max_tokens, which means you got a truncated answer. Always check this.
    print(f"  finish reason: {response.choices[0].finish_reason}")


if __name__ == "__main__":
    main()
