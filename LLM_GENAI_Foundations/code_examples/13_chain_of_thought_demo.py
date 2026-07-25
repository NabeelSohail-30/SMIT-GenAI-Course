"""
13 - Chain-of-thought: the same problem answered directly vs step by step.

WHAT THIS DEMONSTRATES
    A multi-step word problem containing a distractor, asked two ways. Forced
    to answer immediately, the model has no room to do the work and often gets
    it wrong. Allowed to reason first, it usually gets it right.

    The script also prints output token counts for both, because chain-of-
    thought is not free - it typically costs several times more output tokens,
    and output is the expensive kind.

PAIRS WITH
    lectures/13_chain_of_thought_prompting.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 13_chain_of_thought_demo.py
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIError

MODEL = "gpt-4o-mini"  # VERIFY BEFORE CLASS

# A problem with several steps AND a distractor (the 15% figure is irrelevant -
# it applies to a different shop). Distractors reliably trip up direct answers,
# because the model tends to use every number it is given.
PROBLEM = (
    "A shop buys 12 boxes of mangoes at 850 rupees per box. They sell 8 boxes "
    "at 1,200 rupees each. The remaining boxes go bad and are thrown away. "
    "A different shop nearby marks up its mangoes by 15%. "
    "What is the first shop's profit or loss?"
)

CORRECT_ANSWER = "a LOSS of 600 rupees  (cost 12x850=10,200; revenue 8x1,200=9,600)"

DIRECT_PROMPT = (
    f"{PROBLEM}\n\n"
    "Reply with the final number only. Do not explain."
)

COT_PROMPT = (
    f"{PROBLEM}\n\n"
    "Work through this step by step, showing each calculation. "
    "Then give your final answer on the last line, starting with "
    "'FINAL ANSWER:'."
    # Reasoning FIRST, answer LAST. Reversing this destroys the benefit - the
    # model would commit to a number and then rationalise it (lectures/13).
)


def ask(client, prompt, max_tokens):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,   # we are studying the prompt, not the sampling
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content.strip(),
                response.usage.completion_tokens)
    except APIError as exc:
        return f"<API error: {exc}>", 0


def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("ERROR: OPENAI_API_KEY not found. Copy .env.example to .env "
                 "and add your key. See lectures/07_getting_api_keys.txt")

    client = OpenAI(api_key=api_key)

    print("=" * 72)
    print("THE PROBLEM")
    print("=" * 72)
    for line in PROBLEM.split(". "):
        print(f"  {line.strip()}")
    print(f"\n  Correct: {CORRECT_ANSWER}")

    print("\n" + "=" * 72)
    print("A. DIRECT - answer immediately, no reasoning allowed")
    print("=" * 72)
    direct_text, direct_tokens = ask(client, DIRECT_PROMPT, max_tokens=50)
    print(f"  {direct_text}")

    print("\n" + "=" * 72)
    print("B. CHAIN-OF-THOUGHT - reason first, answer last")
    print("=" * 72)
    cot_text, cot_tokens = ask(client, COT_PROMPT, max_tokens=500)
    for line in cot_text.splitlines():
        print(f"  {line}")

    print("\n" + "=" * 72)
    print("THE TRADE-OFF")
    print("=" * 72)
    print(f"  direct output tokens : {direct_tokens}")
    print(f"  CoT output tokens    : {cot_tokens}")
    if direct_tokens:
        print(f"  CoT cost multiplier  : {cot_tokens / direct_tokens:.1f}x")
    print()
    print("  Output tokens are the expensive kind (lectures/10). CoT buys")
    print("  accuracy on multi-step problems by spending several times more of")
    print("  them - so use it where reasoning is needed, and skip it for")
    print("  classification, extraction and simple lookups.")
    print()
    print("  Why it works: each reasoning step the model writes becomes input")
    print("  for the next one. It is a scratchpad. Forced to answer in one")
    print("  token, there is nowhere to do the arithmetic (lectures/01).")
    print()
    print("  If the DIRECT answer was also correct, that is a real result worth")
    print("  discussing - models have improved. Try a harder problem, or a")
    print("  smaller/cheaper model, and the gap reappears. Test, don't assume.")
    print()
    print("  Note also the practical bonus: with CoT you can SEE which step")
    print("  went wrong. With a bare number you cannot.")


if __name__ == "__main__":
    main()
