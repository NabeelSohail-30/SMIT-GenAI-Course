"""
14 - Getting JSON out of a model, and handling it when that fails.

WHAT THIS DEMONSTRATES
    "Level 1" structured output from lectures/14: asking the model for JSON in
    the prompt, then parsing it with json.loads. This is the fragile approach,
    and the script is built around that fragility:

      - it strips markdown code fences before parsing, because models add them
      - it wraps json.loads in try/except, because sometimes it is not valid
      - it validates the SHAPE after parsing, because valid JSON can still be
        the wrong JSON

    Script 15 shows the more reliable alternative.

PAIRS WITH
    lectures/14_structured_output_and_function_calling.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 14_json_structured_output.py
"""

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIError

MODEL = "gpt-4o-mini"  # VERIFY BEFORE CLASS

EMAIL = """
Hi, I ordered a wireless keyboard last Tuesday, order number ORD-88412.
It arrived today but the space bar sticks badly. I'd like a replacement,
not a refund. My name is Ayesha Khan and you can reach me on 0300-1234567.
This is quite urgent as I need it for work.
"""

# Every instruction here is defensive, and each one addresses a specific
# failure mode from lectures/14. Even with all of them, this can still fail.
PROMPT = f"""Extract the following fields from the customer email below.

Respond with ONLY a JSON object. No markdown, no code fences, no explanation,
no text before or after.

Required keys:
  customer_name   (string)
  order_number    (string)
  issue           (string, max 12 words)
  request_type    (one of: "replacement", "refund", "repair", "other")
  urgency         (one of: "low", "medium", "high")
  contact         (string, or null if not given)

Email:
<email>
{EMAIL.strip()}
</email>"""

# What we expect back. Validating against this is the step students skip.
REQUIRED_KEYS = {"customer_name", "order_number", "issue", "request_type",
                 "urgency", "contact"}
VALID_REQUEST_TYPES = {"replacement", "refund", "repair", "other"}
VALID_URGENCY = {"low", "medium", "high"}


def strip_code_fences(text):
    """Models love wrapping JSON in ```json fences. Remove them if present."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]                       # drop the opening ```json
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]                  # drop the closing ```
        text = "\n".join(lines)
    return text.strip()


def validate(data):
    """Return a list of problems. Empty list means the shape is acceptable."""
    problems = []
    if not isinstance(data, dict):
        return [f"expected a JSON object, got {type(data).__name__}"]
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        problems.append(f"missing keys: {sorted(missing)}")
    extra = data.keys() - REQUIRED_KEYS
    if extra:
        problems.append(f"unexpected keys: {sorted(extra)}")
    if data.get("request_type") not in VALID_REQUEST_TYPES:
        problems.append(f"request_type={data.get('request_type')!r} not in {sorted(VALID_REQUEST_TYPES)}")
    if data.get("urgency") not in VALID_URGENCY:
        problems.append(f"urgency={data.get('urgency')!r} not in {sorted(VALID_URGENCY)}")
    return problems


def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("ERROR: OPENAI_API_KEY not found. Copy .env.example to .env "
                 "and add your key. See lectures/07_getting_api_keys.txt")

    client = OpenAI(api_key=api_key)

    print("=" * 72)
    print("INPUT EMAIL")
    print("=" * 72)
    print(EMAIL.strip())

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT}],
            temperature=0,   # ALWAYS 0 for extraction - variation is a bug here
            max_tokens=300,
        )
    except APIError as exc:
        sys.exit(f"ERROR: The API returned an error: {exc}")

    raw = response.choices[0].message.content

    # If the response was cut off, the JSON will be truncated and unparseable.
    # This looks like a model quality problem but is a max_tokens problem.
    if response.choices[0].finish_reason == "length":
        print("\nWARNING: response hit max_tokens and is probably truncated.")

    print("\n" + "=" * 72)
    print("RAW MODEL OUTPUT (exactly what came back)")
    print("=" * 72)
    print(repr(raw))

    cleaned = strip_code_fences(raw)
    if cleaned != raw.strip():
        print("\n  >> Code fences were present and had to be stripped. This is")
        print("     failure mode #2 from lectures/14, happening live.")

    print("\n" + "=" * 72)
    print("PARSING")
    print("=" * 72)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        # THE GRACEFUL FAILURE PATH. In production this is where you log the
        # raw output, retry once, and fall back to a human queue - never crash
        # and never silently return nothing.
        print(f"  FAILED to parse as JSON: {exc}")
        print("\n  In production you would: log the raw text, retry once with a")
        print("  stricter prompt, and route to a human if the retry also fails.")
        print("  You would NOT let this exception reach the user.")
        print("\n  This is exactly why lectures/14 calls prompt-based JSON the")
        print("  fragile option. See script 15 for the reliable one.")
        return

    print("  Parsed successfully.\n")
    for key in sorted(data):
        print(f"    {key:<15} = {data[key]!r}")

    print("\n" + "=" * 72)
    print("VALIDATION - because valid JSON can still be the WRONG JSON")
    print("=" * 72)
    problems = validate(data)
    if problems:
        for problem in problems:
            print(f"  PROBLEM: {problem}")
        print("\n  The JSON parsed but does not match the contract. Schema")
        print("  drift is failure mode #4 from lectures/14 - and it is the")
        print("  quiet one, because your parser did not complain.")
    else:
        print("  All required keys present, all enum values valid.")
        print("\n  Now it is safe to use, e.g.:")
        print(f"    ticket = create_ticket(order={data['order_number']!r}, "
              f"urgency={data['urgency']!r})")

    print("\n  Note: validation confirms the SHAPE, never the TRUTH. The model")
    print("  could have invented a plausible order number (lectures/17). If it")
    print("  matters, check it against your database.")


if __name__ == "__main__":
    main()
