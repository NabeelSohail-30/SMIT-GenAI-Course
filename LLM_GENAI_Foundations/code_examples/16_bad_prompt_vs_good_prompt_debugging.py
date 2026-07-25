"""
16 - Debugging a prompt across four iterations.

WHAT THIS DEMONSTRATES
    The exact four iterations from lectures/16, run live against a model, with
    each output printed in sequence. The point is the PROCESS - what defect was
    observed at each stage, and what single change was made in response.

    Teach it as an unfolding investigation: show iteration 1's output, ask the
    class what is wrong with it, and only then reveal iteration 2.

PAIRS WITH
    lectures/16_iterative_prompt_debugging.txt
    lectures/15_common_prompt_failure_patterns.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 16_bad_prompt_vs_good_prompt_debugging.py
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIError

MODEL = "gpt-4o-mini"  # VERIFY BEFORE CLASS

REVIEW = ("Book arrived 3 days late and the cover was bent at the corner. "
          "Story itself was great though, my daughter finished it in two days. "
          "Would order again but please pack better.")

# Each iteration is (title, defect observed in the PREVIOUS output, prompt).
ITERATIONS = [
    (
        "ITERATION 1 - the naive first attempt",
        "n/a - this is the starting point",
        f"Summarise this review.\n\n{REVIEW}",
    ),
    (
        "ITERATION 2 - add purpose and audience",
        "Output was LONGER than the review and was undifferentiated prose. "
        "Lectures/15 failure 1: vague instructions. I never said who it is "
        "for or what decision it supports.",
        f"Summarise this customer review for our book-buying team, who need to "
        f"spot quality and fulfilment problems quickly. Keep it under 30 "
        f"words.\n\n{REVIEW}",
    ),
    (
        "ITERATION 3 - impose a structure",
        "Much better, but across a test set the structure varied review to "
        "review, and there was no severity signal - a bent corner and 40 "
        "missing pages both read as 'damaged'. Still failure 1, one layer "
        "down: format vagueness.",
        f"""Summarise this customer review for our book-buying team.
Output exactly these four lines and nothing else:
Sentiment: [Positive / Mixed / Negative]
Severity: [Low / Medium / High]
Issues: [comma-separated, or 'None']
Note: [one sentence, max 15 words]

Review: {REVIEW}""",
    ),
    (
        "ITERATION 4 - calibrate the scale, suppress the chatter",
        "Structure was right, but (a) the model appended 'Let me know if "
        "you'd like more!' which breaks any parser, and (b) Severity was "
        "uncalibrated - I gave three labels and defined none of them, so the "
        "model was guessing my thresholds.",
        f"""You convert customer book reviews into internal quality notes for the
buying team.

Output ONLY the four lines below. No preamble, no closing remarks, no markdown.

Sentiment: [Positive / Mixed / Negative]
Severity: [Low / Medium / High]
Issues: [comma-separated, or 'None']
Note: [one sentence, max 15 words]

Severity scale, by example:
  Low    - cosmetic or minor: slightly bent corner, small delivery delay,
           scuffed dust jacket.
  Medium - affects the customer's use but the order is usable: several days
           late, visible damage, wrong edition sent.
  High   - order unusable or customer lost: missing pages, wrong book, never
           arrived, customer says they will not return.

Review:
<review>
{REVIEW}
</review>

Remember: four lines only, and use the severity scale above.""",
    ),
]


def ask(client, prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,   # debug at 0 - study the prompt, not the sampling
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    except APIError as exc:
        return f"<API error: {exc}>"


def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("ERROR: OPENAI_API_KEY not found. Copy .env.example to .env "
                 "and add your key. See lectures/07_getting_api_keys.txt")

    client = OpenAI(api_key=api_key)

    print("=" * 72)
    print("THE REVIEW BEING PROCESSED")
    print("=" * 72)
    print(f"  {REVIEW}")

    for title, defect, prompt in ITERATIONS:
        print("\n\n" + "=" * 72)
        print(title)
        print("=" * 72)
        print("  DEFECT THAT MOTIVATED THIS CHANGE:")
        for line in _wrap(defect, 66):
            print(f"    {line}")

        print("\n  PROMPT SENT:")
        for line in prompt.splitlines():
            print(f"    | {line}")

        print("\n  OUTPUT:")
        for line in ask(client, prompt).splitlines():
            print(f"    {line}")

    print("\n\n" + "=" * 72)
    print("THE SHAPE OF THE PROGRESSION")
    print("=" * 72)
    print("  1 -> 2   fixed PURPOSE   (who is this for, what decision?)")
    print("  2 -> 3   fixed FORMAT    (what exact structure is needed?)")
    print("  3 -> 4   fixed SEMANTICS (what do the fields actually MEAN?)")
    print()
    print("  Purpose, then format, then meaning. Each layer exposes the")
    print("  problems in the next, so working in that order is efficient.")
    print()
    print("  Notice what was NEVER the fix: changing model, raising")
    print("  temperature, or adding 'please, this is important'. Every change")
    print("  was a specific response to a specific observed defect.")
    print()
    print("  Notice too that iteration 3 INTRODUCED a problem (trailing")
    print("  chatter) that iteration 2 did not have. Iterations are not always")
    print("  improvements - which is why you keep a test set and re-run it all.")


def _wrap(text, width):
    """Tiny word-wrapper so long defect notes stay readable in the console."""
    words, line, out = text.split(), "", []
    for word in words:
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return out


if __name__ == "__main__":
    main()
