"""
09 - The visible effect of temperature (and a look at top_p).

WHAT THIS DEMONSTRATES
    The same prompt sent at several temperature values, three times each, with
    the outputs printed side by side. At temperature 0 the three runs are
    near-identical; as temperature rises they diverge and eventually get odd.

    Then the same prompt at two top_p values, to show it is a different knob
    for a related job.

PAIRS WITH
    lectures/04_temperature_and_top_p.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 09_temperature_top_p_demo.py

    Costs a handful of small requests (12 by default). Cheap, but not free.
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIError

MODEL = "gpt-4o-mini"  # VERIFY BEFORE CLASS

# A short creative task makes the variation obvious. A factual question would
# give the same answer at every temperature and demonstrate nothing.
PROMPT = "Invent a name for a mobile app that reminds people to drink water. Reply with the name only."

TEMPERATURES = [0.0, 0.7, 1.3]
RUNS_PER_SETTING = 3


def ask(client, **params):
    """One short completion. Returns the text, or an error marker."""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=20,
            **params,
        )
        return response.choices[0].message.content.strip().replace("\n", " ")
    except APIError as exc:
        return f"<API error: {exc}>"


def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("ERROR: OPENAI_API_KEY not found. Copy .env.example to .env "
                 "and add your key. See lectures/07_getting_api_keys.txt")

    client = OpenAI(api_key=api_key)

    print("=" * 70)
    print("TEMPERATURE - same prompt, three runs at each setting")
    print("=" * 70)
    print(f"Prompt: {PROMPT}\n")

    for temp in TEMPERATURES:
        label = {0.0: "focused / repeatable",
                 0.7: "the usual default",
                 1.3: "adventurous - expect oddities"}[temp]
        print(f"  temperature = {temp}   ({label})")
        for i in range(1, RUNS_PER_SETTING + 1):
            print(f"    run {i}: {ask(client, temperature=temp)}")
        print()

    print("=" * 70)
    print("TOP_P - the other knob (change ONE of the two, never both)")
    print("=" * 70)
    print("  top_p trims the candidate list to the most likely slice, instead")
    print("  of reweighting the whole list the way temperature does.\n")

    for top_p in [0.1, 1.0]:
        note = "only the top few candidates survive" if top_p == 0.1 else "no filtering (default)"
        print(f"  top_p = {top_p}   ({note})")
        for i in range(1, RUNS_PER_SETTING + 1):
            # Note we are NOT passing temperature here - that is the point.
            print(f"    run {i}: {ask(client, top_p=top_p)}")
        print()

    print("=" * 70)
    print("WHAT TO TAKE AWAY")
    print("=" * 70)
    print("  temperature 0   -> the three runs should be identical or nearly")
    print("                     so. Use this for extraction, classification,")
    print("                     JSON output and code - anywhere a second")
    print("                     different answer would be a BUG.")
    print("  temperature 0.7 -> three different but sensible names. The right")
    print("                     default for conversation and general use.")
    print("  temperature 1.3 -> genuinely varied, occasionally strange. Useful")
    print("                     when you want ten options and a human picks.")
    print()
    print("  Caveat: even at 0, providers are not bit-for-bit reproducible.")
    print("  Never write a test that asserts an exact model output string.")


if __name__ == "__main__":
    main()
