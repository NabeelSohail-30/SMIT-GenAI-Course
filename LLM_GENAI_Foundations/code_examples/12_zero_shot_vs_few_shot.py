"""
12 - Zero-shot vs few-shot prompting on the same task.

WHAT THIS DEMONSTRATES
    The same classification task run two ways, three times each. Zero-shot
    produces answers that are individually reasonable but structurally
    inconsistent. Few-shot - two worked examples, no extra instructions -
    produces the same shape every time.

    Run it a few times. The zero-shot column keeps changing; the few-shot
    column does not. That consistency is the whole value.

PAIRS WITH
    lectures/12_zero_shot_vs_few_shot.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 12_zero_shot_vs_few_shot.py
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIError

MODEL = "gpt-4o-mini"  # VERIFY BEFORE CLASS
RUNS = 3

# A real complaint from a food delivery app - messy, informal, multiple issues.
COMPLAINT = ("ordered biryani at 8pm still nothing its 9:30 rider not picking "
             "phone this is third time")

# --- Zero-shot: describe the task, provide no examples ----------------------
ZERO_SHOT = f"Summarise this customer complaint for our support team:\n\n{COMPLAINT}"

# --- Few-shot: same task, but SHOW two completed examples first -------------
# Notice we add almost no instructions. The examples communicate the field
# names, the field order, the urgency scale, the terse register, and the "no
# greetings or commentary" rule - all implicitly.
FEW_SHOT = f"""Summarise customer complaints for our support team in the exact format shown.

Complaint: food arrived cold and the naan was missing
Summary:
Category: Order Quality
Urgency: Medium
Issue: Cold food delivered; one item (naan) missing from order.
Action: Refund missing item, quality flag to restaurant.

Complaint: been charged twice for one order check your app
Summary:
Category: Billing
Urgency: High
Issue: Duplicate charge reported for a single order.
Action: Verify transactions, reverse duplicate charge.

Complaint: {COMPLAINT}
Summary:"""


def ask(client, prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            # Deliberately NOT 0. At temperature 0 both approaches look stable
            # and the lesson is invisible. 0.7 is a realistic default and shows
            # that few-shot holds its structure even when sampling is loose.
            temperature=0.7,
            max_tokens=200,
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
    print("THE COMPLAINT BEING PROCESSED")
    print("=" * 72)
    print(f"  {COMPLAINT}\n")

    print("=" * 72)
    print(f"A. ZERO-SHOT  -  {RUNS} runs, no examples given")
    print("=" * 72)
    for i in range(1, RUNS + 1):
        print(f"\n  --- run {i} " + "-" * 56)
        for line in ask(client, ZERO_SHOT).splitlines():
            print(f"  {line}")

    print("\n\n" + "=" * 72)
    print(f"B. FEW-SHOT  -  {RUNS} runs, two worked examples given")
    print("=" * 72)
    for i in range(1, RUNS + 1):
        print(f"\n  --- run {i} " + "-" * 56)
        for line in ask(client, FEW_SHOT).splitlines():
            print(f"  {line}")

    print("\n\n" + "=" * 72)
    print("WHAT TO LOOK FOR")
    print("=" * 72)
    print("  Compare the three ZERO-SHOT runs to each other. Expect different")
    print("  lengths, different structures - a paragraph here, bullets there.")
    print("  Every one is a fair response to 'summarise this'. None of them is")
    print("  parseable by a downstream system.")
    print()
    print("  Now compare the three FEW-SHOT runs. Same four fields, same order,")
    print("  same terseness, every time - and we never wrote a single rule")
    print("  about format. The two examples did all of that work.")
    print()
    print("  Showing is a stronger signal than telling, because examples make")
    print("  the desired output the most plausible continuation (lectures/01).")
    print()
    print("  Cost note: those examples are resent on EVERY request forever")
    print("  (lectures/10). Worth it when consistency matters; wasteful for a")
    print("  one-off. And for strictly machine-readable output, script 14 and")
    print("  15 show stronger tools than few-shot.")


if __name__ == "__main__":
    main()
