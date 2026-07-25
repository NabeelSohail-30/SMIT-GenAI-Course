"""
11 - Overflowing the context window: the pre-flight check and the real error.

WHAT THIS DEMONSTRATES
    Part 1 (always runs, free, offline): build an input that is far too large,
    count it locally, and refuse to send it. This is the pre-flight check every
    production application should have.

    Part 2 (opt-in, costs money): actually send an oversized request so you can
    read the real API error text. Guarded behind an environment variable so
    nobody triggers it by accident - set RUN_REAL_OVERFLOW=1 in .env to enable.

    Part 3 (always runs, free): the sliding-window trim that fixes it.

PAIRS WITH
    lectures/03_context_window.txt
    lectures/02_tokens_and_tokenization.txt

HOW TO RUN
    pip install -r requirements.txt
    python 11_context_window_overflow_demo.py            # free, local only
    # to also see the real API error (costs a fraction of a cent):
    #   set RUN_REAL_OVERFLOW=1 in your .env, then run again
"""

import os
import sys

from dotenv import load_dotenv

MODEL = "gpt-4o-mini"
ENCODING_NAME = "o200k_base"

# VERIFY BEFORE CLASS: context windows change with every model release. Look up
# the real figure at https://platform.openai.com/docs/models before teaching.
CONTEXT_WINDOW = 128_000
RESERVE_FOR_OUTPUT = 2_000   # always leave the model room to actually answer

PARAGRAPH = ("The quick brown fox jumps over the lazy dog while the customer "
             "support team reviews yesterday's delivery reports in detail. ")


def main():
    load_dotenv()
    try:
        import tiktoken
    except ImportError:
        sys.exit("ERROR: tiktoken is not installed. Run: pip install -r requirements.txt")

    encoding = tiktoken.get_encoding(ENCODING_NAME)
    budget = CONTEXT_WINDOW - RESERVE_FOR_OUTPUT

    # Build something comfortably over the limit.
    huge_text = PARAGRAPH * 12_000
    token_count = len(encoding.encode(huge_text))

    print("=" * 72)
    print("PART 1 - THE PRE-FLIGHT CHECK (free, no request sent)")
    print("=" * 72)
    print(f"  model                    : {MODEL}")
    print(f"  context window           : {CONTEXT_WINDOW:>9,} tokens")
    print(f"  reserved for the reply   : {RESERVE_FOR_OUTPUT:>9,} tokens")
    print(f"  usable for input         : {budget:>9,} tokens")
    print(f"  our input is             : {token_count:>9,} tokens")
    print(f"  characters               : {len(huge_text):>9,}")
    print()
    if token_count > budget:
        print(f"  >> REFUSED. Over budget by {token_count - budget:,} tokens.")
        print("     Counting locally costs nothing. Discovering this from a 400")
        print("     error costs a round trip and, in production, a failed user")
        print("     request. Check BEFORE you send.")

    print("\n" + "=" * 72)
    print("PART 2 - THE REAL API ERROR (opt-in, costs money)")
    print("=" * 72)

    if os.getenv("RUN_REAL_OVERFLOW") != "1":
        print("  Skipped. To see the actual error text the API returns, set")
        print("    RUN_REAL_OVERFLOW=1")
        print("  in your .env file and run this script again. It sends one")
        print("  deliberately oversized request - a fraction of a cent.")
    elif not os.getenv("OPENAI_API_KEY"):
        print("  Skipped: OPENAI_API_KEY not set in .env.")
    else:
        from openai import OpenAI, BadRequestError, APIError
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        print(f"  Sending {token_count:,} tokens to a {CONTEXT_WINDOW:,}-token model...\n")
        try:
            client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": huge_text}],
                max_tokens=50,
            )
            print("  No error?! The model's real context window is larger than")
            print(f"  the {CONTEXT_WINDOW:,} assumed above - update CONTEXT_WINDOW.")
        except BadRequestError as exc:
            print("  The API rejected it. Here is the real message:\n")
            print(f"    {exc}\n")
            print("  Read it carefully - it names the model's true limit and")
            print("  your actual token count. This is the GOOD failure mode:")
            print("  loud, immediate, and catchable in a try/except.")
        except APIError as exc:
            print(f"  A different API error occurred: {exc}")

    print("\n" + "=" * 72)
    print("PART 3 - THE FIX: TRIM TO FIT (free)")
    print("=" * 72)

    # Truncate by TOKENS, not characters. Slicing a string by character count
    # is a guess; slicing the token list is exact.
    all_tokens = encoding.encode(huge_text)
    kept = all_tokens[-budget:]          # keep the END - usually the recent part
    trimmed_text = encoding.decode(kept)

    print(f"  original : {len(all_tokens):>9,} tokens")
    print(f"  kept     : {len(kept):>9,} tokens (the most recent portion)")
    print(f"  dropped  : {len(all_tokens) - len(kept):>9,} tokens")
    print(f"  now fits : {len(kept) <= budget}")
    print(f"  trimmed text ends with: ...{trimmed_text[-60:].strip()}")
    print()
    print("  This is a sliding window. For a CONVERSATION (lectures/18) the")
    print("  same idea applies with two extra rules:")
    print("    - never drop the system prompt, or the persona vanishes mid-chat")
    print("    - drop whole messages, not half a message")
    print()
    print("  And note what silent trimming costs you: the model now genuinely")
    print("  cannot see the dropped text. 'The model forgot what I told it'")
    print("  usually means exactly this happened somewhere in your stack.")


if __name__ == "__main__":
    main()
