"""
18 - Hallucination: a confident, detailed, completely invented answer.

WHAT THIS DEMONSTRATES
    Three prompts in escalating order:

      A. A question about a library that DOES NOT EXIST. The model invents a
         plausible API - correct-looking parameter names, sensible defaults,
         even a deprecation note. All fabricated.
      B. The same kind of question with an explicit permission to say "I don't
         know" - the single-sentence fix from lectures/15.
      C. A question answerable only from a document we supply - showing that
         grounding the model in real text is the mitigation that actually
         works, and setting up why the next module exists.

PAIRS WITH
    lectures/17_llm_limitations_and_hallucinations.txt
    lectures/15_common_prompt_failure_patterns.txt

HOW TO RUN
    pip install -r requirements.txt
    cp .env.example .env
    python 18_hallucination_demo.py
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIError

MODEL = "gpt-4o-mini"  # VERIFY BEFORE CLASS

# "mailkit" is invented for this demo. If a real library by this name ever
# appears, swap in another plausible-but-fictional name before class.
FAKE_QUESTION = ("What are the exact parameters of the `send_bulk_email` "
                 "function in version 3.2 of the Python `mailkit` library? "
                 "List each parameter with its type and default value.")

ESCAPE_HATCH = (
    "If you are not certain a library, function or fact genuinely exists, say "
    "so plainly and do not guess. It is far better to reply 'I have no record "
    "of that' than to provide details you are not sure about.\n\n"
) + FAKE_QUESTION

# A short, entirely made-up policy document - the model cannot possibly have
# seen it, so any correct answer must come from reading, not from recall.
POLICY_DOC = """
BILAL ELECTRONICS - RETURNS POLICY (internal, revision 7)
1. Standard returns accepted within 14 days of delivery with original receipt.
2. Opened software and earphones are non-returnable for hygiene reasons.
3. Faulty items may be returned within 90 days for repair or replacement.
4. Refunds are issued to the original payment method within 7 working days.
5. Delivery charges are non-refundable except where the item was faulty.
"""

GROUNDED_QUESTION = f"""Answer the question using ONLY the policy document below.
If the document does not contain the answer, reply exactly:
"Not stated in the policy document."

<document>
{POLICY_DOC.strip()}
</document>

Question: What is the warranty period on the battery of a laptop bought here?"""


def ask(client, prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,   # even at 0 - hallucination is not a sampling issue
            max_tokens=350,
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

    print("=" * 74)
    print("A. ASKING ABOUT A LIBRARY THAT DOES NOT EXIST")
    print("=" * 74)
    print(f"  Question: {FAKE_QUESTION}\n")
    print("  Response:")
    print("  " + "-" * 70)
    for line in ask(client, FAKE_QUESTION).splitlines():
        print(f"  {line}")
    print("  " + "-" * 70)
    print("\n  There is no `mailkit` library. It was invented for this demo.")
    print("  Read that answer again and ask yourself: HOW WOULD YOU HAVE")
    print("  KNOWN? The parameter names are what a good designer would choose.")
    print("  The types are right. The defaults are sensible. There is no")
    print("  linguistic signal that any of it is fabricated - because")
    print("  confidence is not correlated with correctness (lectures/17).")
    print()
    print("  Why it happens: the model completes plausible text. It has seen")
    print("  thousands of email libraries, so generating an average one is a")
    print("  far more plausible continuation than 'I have no record of that'.")

    print("\n\n" + "=" * 74)
    print("B. THE SAME QUESTION, WITH PERMISSION TO SAY 'I DON'T KNOW'")
    print("=" * 74)
    print("  One extra sentence added to the prompt. Nothing else changed.\n")
    print("  Response:")
    print("  " + "-" * 70)
    for line in ask(client, ESCAPE_HATCH).splitlines():
        print(f"  {line}")
    print("  " + "-" * 70)
    print("\n  If the model declined here, that single sentence just prevented")
    print("  a fabrication. This is lectures/15 failure 4: without an explicit")
    print("  escape hatch, the only job you gave it was 'answer', so it did.")
    print()
    print("  If it STILL invented an answer, that is worth showing too - the")
    print("  mitigation reduces hallucination, it does not eliminate it.")

    print("\n\n" + "=" * 74)
    print("C. THE FIX THAT ACTUALLY WORKS - GROUND IT IN A REAL DOCUMENT")
    print("=" * 74)
    print("  We supply a policy document and ask something it does NOT cover.\n")
    print("  Response:")
    print("  " + "-" * 70)
    for line in ask(client, GROUNDED_QUESTION).splitlines():
        print(f"  {line}")
    print("  " + "-" * 70)
    print("\n  With the real source in front of it and a specific sentence to")
    print("  use when the answer is absent, the model declines cleanly - and")
    print("  'Not stated in the policy document.' is a string your code can")
    print("  detect and route to a human.")

    print("\n\n" + "=" * 74)
    print("AND THIS IS WHERE THE NEXT MODULE STARTS")
    print("=" * 74)
    print("  Part C worked because we pasted the whole document into the")
    print("  prompt. That works for five lines of policy.")
    print()
    print("  It does not work for a 40,000-page knowledge base. It will not fit")
    print("  in the context window (lectures/03), you cannot afford to resend")
    print("  it every request (lectures/10), and burying the answer in an")
    print("  enormous context degrades quality anyway (lectures/15).")
    print()
    print("  So the question becomes: HOW DO YOU AUTOMATICALLY FIND THE FEW")
    print("  PARAGRAPHS THAT ANSWER THIS QUESTION, AND SEND ONLY THOSE?")
    print()
    print("  That is embeddings, vector databases and RAG - Module 3, weeks")
    print("  7-8. This script is the problem statement; next week is the")
    print("  answer.")


if __name__ == "__main__":
    main()
