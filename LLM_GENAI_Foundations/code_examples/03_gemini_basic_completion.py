"""
03 - Basic completion with the Google Gemini API.

WHAT THIS DEMONSTRATES
    The same request as scripts 01 and 02, sent to Google's API. Gemini has a
    genuinely usable free tier, so this is the script to start with if you do
    not have a payment card. Note the third distinct way of passing a system
    prompt.

    IMPORTANT: this uses the CURRENT SDK, `google-genai`, imported as
    `from google import genai`. The older `google-generativeai` package
    (imported as `google.generativeai`) is deprecated. Do not mix them.

PAIRS WITH
    lectures/08_comparing_providers.txt
    lectures/07_getting_api_keys.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env        # then paste your key into it
    python 03_gemini_basic_completion.py
"""

import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# VERIFY BEFORE CLASS: check the current model list at
# https://ai.google.dev/gemini-api/docs/models
MODEL = "gemini-2.5-flash"

# Identical to scripts 01 and 02 on purpose - see script 06.
SYSTEM_PROMPT = "You are a concise programming instructor for absolute beginners."
USER_PROMPT = "Explain what an API key is in exactly two sentences."


def main():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        sys.exit("ERROR: GOOGLE_API_KEY not found.\n"
                 "Copy .env.example to .env and paste your key into it. "
                 "Get a free key at https://aistudio.google.com/apikey")

    client = genai.Client(api_key=api_key)

    print("=" * 70)
    print(f"GOOGLE GEMINI  |  model: {MODEL}")
    print("=" * 70)
    print(f"System: {SYSTEM_PROMPT}")
    print(f"User:   {USER_PROMPT}\n")

    try:
        response = client.models.generate_content(
            model=MODEL,
            # The user prompt goes in `contents`, not in a `messages` list.
            contents=USER_PROMPT,
            # THIRD WAY of passing a system prompt: neither a message role
            # (OpenAI) nor a top-level parameter (Anthropic), but a field on a
            # config object. Same concept, third syntax - which is exactly the
            # point lectures/08 makes.
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.7,
                max_output_tokens=200,
            ),
        )
    except genai_errors.ClientError as exc:
        # 400-level: bad key, bad request, or free-tier rate limit (429).
        sys.exit(f"ERROR: Request rejected by the API: {exc}\n"
                 "If this is a 429, you hit the free-tier rate limit - wait a "
                 "moment and run it again. If it is a 400/403, check your key.")
    except genai_errors.ServerError as exc:
        sys.exit(f"ERROR: Google's servers returned an error: {exc}")
    except Exception as exc:  # network failures etc. surface as plain exceptions
        sys.exit(f"ERROR: Request failed: {exc}")

    # Convenience accessor. Underneath, the real structure is
    # response.candidates[0].content.parts[...] - script 06 prints it in full.
    print("RESPONSE")
    print("-" * 70)
    print(response.text)

    # Third set of field names for the same information (lectures/10).
    usage = response.usage_metadata
    print("\nUSAGE")
    print("-" * 70)
    print(f"  input tokens : {usage.prompt_token_count}")
    print(f"  output tokens: {usage.candidates_token_count}")
    print(f"  total        : {usage.total_token_count}")
    print(f"  finish reason: {response.candidates[0].finish_reason}")


if __name__ == "__main__":
    main()
