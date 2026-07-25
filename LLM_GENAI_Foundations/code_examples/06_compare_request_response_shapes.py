"""
06 - The same prompt to three providers, with their response shapes side by side.

WHAT THIS DEMONSTRATES
    THE THING THAT TRIPS EVERYONE UP: the three provider SDKs are NOT
    interchangeable. Same concept, three different request shapes and three
    different response shapes. Code copied from one will not run against
    another.

    The script prints, for each provider: where the system prompt goes, how you
    dig the text out of the response, and what the usage fields are called.

    Any provider whose key is missing from .env is skipped with a note, so this
    still runs usefully with only one or two keys configured.

PAIRS WITH
    lectures/08_comparing_providers.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env        # fill in whichever keys you have
    python 06_compare_request_response_shapes.py
"""

import os
import sys

from dotenv import load_dotenv

# VERIFY BEFORE CLASS - see scripts 01-03 for the docs links.
OPENAI_MODEL = "gpt-4o-mini"
ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
GEMINI_MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = "You are a concise programming instructor for absolute beginners."
USER_PROMPT = "Explain what an API key is in exactly two sentences."


def show(provider, system_placement, text_path, text, usage_fields, usage):
    """Print one provider's result in the same layout as the others."""
    print("\n" + "=" * 74)
    print(f"  {provider}")
    print("=" * 74)
    print(f"  system prompt goes in : {system_placement}")
    print(f"  text is found at      : {text_path}")
    print(f"  usage fields called   : {usage_fields}")
    print(f"  reported usage        : {usage}")
    print("  ---- response text " + "-" * 53)
    for line in text.strip().splitlines():
        print(f"  {line}")


def run_openai():
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    r = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": USER_PROMPT}],
        temperature=0, max_tokens=200,
    )
    show("OPENAI", "the messages list, as role='system'",
         "response.choices[0].message.content", r.choices[0].message.content,
         "prompt_tokens / completion_tokens",
         f"in={r.usage.prompt_tokens} out={r.usage.completion_tokens}")


def run_anthropic():
    import anthropic
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    r = client.messages.create(
        model=ANTHROPIC_MODEL,
        system=SYSTEM_PROMPT,                       # separate top-level param
        messages=[{"role": "user", "content": USER_PROMPT}],
        temperature=0, max_tokens=200,              # max_tokens is REQUIRED
    )
    text = "".join(b.text for b in r.content if b.type == "text")
    show("ANTHROPIC", "a separate top-level `system=` parameter",
         "response.content[0].text  (a LIST of typed blocks)", text,
         "input_tokens / output_tokens",
         f"in={r.usage.input_tokens} out={r.usage.output_tokens}")


def run_gemini():
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    r = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=USER_PROMPT,                       # not a messages list
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,       # a field on a config object
            temperature=0, max_output_tokens=200),
    )
    u = r.usage_metadata
    show("GOOGLE GEMINI", "a `system_instruction` field on the config object",
         "response.text  (shortcut for candidates[0].content.parts[0].text)",
         r.text, "prompt_token_count / candidates_token_count",
         f"in={u.prompt_token_count} out={u.candidates_token_count}")


def main():
    load_dotenv()
    providers = [
        ("OPENAI_API_KEY", "OpenAI", run_openai),
        ("ANTHROPIC_API_KEY", "Anthropic", run_anthropic),
        ("GOOGLE_API_KEY", "Gemini", run_gemini),
    ]

    print("Sending the SAME prompt to every provider whose key is configured.")
    print(f"  system: {SYSTEM_PROMPT}")
    print(f"  user:   {USER_PROMPT}")

    ran = 0
    for env_var, name, fn in providers:
        if not os.getenv(env_var):
            print(f"\n[skipped] {name}: {env_var} not set in .env")
            continue
        try:
            fn()
            ran += 1
        except Exception as exc:
            # One provider failing must not stop the comparison.
            print(f"\n[failed]  {name}: {type(exc).__name__}: {exc}")

    if ran == 0:
        sys.exit("\nNo providers ran. Add at least one key to .env - see "
                 "lectures/07_getting_api_keys.txt")

    print("\n" + "=" * 74)
    print("  THE POINT")
    print("=" * 74)
    print("  Three providers. Same task, near-identical answers - and three")
    print("  completely different ways to send the system prompt, three ways to")
    print("  reach the text, and three sets of usage field names.")
    print()
    print("  The CONCEPTS transfer perfectly. The CODE does not. This is why")
    print("  lectures/08 tells you to put every model call behind ONE function")
    print("  in your own codebase, so switching provider is a config change")
    print("  and not a refactor.")


if __name__ == "__main__":
    main()
