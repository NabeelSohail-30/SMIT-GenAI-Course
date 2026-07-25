"""
10 - Counting tokens with tiktoken, and estimating what a request costs.

WHAT THIS DEMONSTRATES
    That tokens are not words. The script counts tokens in several strings,
    shows exactly how a sentence is split into subword pieces, and then does a
    cost estimate so the abstraction connects to money.

    Runs entirely OFFLINE after the first run - tiktoken downloads its encoding
    file once and caches it. No API key needed, no request sent, no cost.

PAIRS WITH
    lectures/02_tokens_and_tokenization.txt
    lectures/10_cost_and_pricing_models.txt

HOW TO RUN
    pip install -r requirements.txt
    python 10_token_counting_demo.py
"""

import sys

# NOTE: tiktoken is OpenAI's tokenizer. Anthropic and Google tokenize
# differently, so treat these counts as a good ESTIMATE for other providers,
# never as exact. For precision, use that provider's own counting endpoint.
ENCODING_NAME = "o200k_base"  # used by the GPT-4o family; VERIFY BEFORE CLASS

SAMPLES = [
    "The cat sat on the mat.",
    "Tokenization isn't intuitive at first.",
    "Muhammad Nabeel is a developer from Karachi, Pakistan.",
    "supercalifragilisticexpialidocious",
    '{"order_id": 4471, "status": "shipped"}',
    "def calculate_total(items): return sum(i.price for i in items)",
]

# ILLUSTRATIVE PRICES ONLY - not real rates. VERIFY BEFORE CLASS at
# https://openai.com/api/pricing/ and redo this calculation with today's
# numbers. The method is the lesson; the figures will be wrong by next term.
PRICE_PER_1M_INPUT = 0.15
PRICE_PER_1M_OUTPUT = 0.60


def main():
    try:
        import tiktoken
    except ImportError:
        sys.exit("ERROR: tiktoken is not installed.\n"
                 "Run: pip install -r requirements.txt")

    try:
        encoding = tiktoken.get_encoding(ENCODING_NAME)
    except Exception as exc:
        sys.exit(f"ERROR: Could not load the '{ENCODING_NAME}' encoding: {exc}\n"
                 "The first run needs internet to download it; later runs are "
                 "offline.")

    print("=" * 74)
    print("WORDS vs TOKENS")
    print("=" * 74)
    print(f"{'words':>6} {'tokens':>7} {'chars':>6}   text")
    print("-" * 74)
    for text in SAMPLES:
        tokens = encoding.encode(text)
        snippet = text if len(text) <= 44 else text[:41] + "..."
        print(f"{len(text.split()):>6} {len(tokens):>7} {len(text):>6}   {snippet}")

    print("\n" + "=" * 74)
    print("HOW ONE SENTENCE IS ACTUALLY SPLIT")
    print("=" * 74)
    sentence = "Tokenization isn't intuitive at first."
    ids = encoding.encode(sentence)
    print(f"  input : {sentence}")
    print(f"  tokens: {len(ids)}  (the sentence has {len(sentence.split())} words)\n")
    # decode_single_token_bytes shows each piece exactly, including leading
    # spaces - which are part of the token, and which surprises everyone.
    for token_id in ids:
        piece = encoding.decode_single_token_bytes(token_id).decode("utf-8", "replace")
        print(f"    {token_id:>7}  ->  '{piece}'")

    print("\n  Note: several pieces begin with a SPACE. ' the' and 'the' are")
    print("  different tokens. Note also that punctuation is its own token and")
    print("  that 'Tokenization' was split into more than one piece.")

    print("\n" + "=" * 74)
    print("WHY THIS COSTS MONEY - an estimate")
    print("=" * 74)

    system_prompt = ("You are a customer support assistant for an electronics "
                     "shop in Karachi. Answer only questions about our "
                     "products, orders and store policies. Keep answers under "
                     "60 words. If you do not know, say you will check with a "
                     "colleague.")
    user_message = "Do you have the Samsung A54 in stock and what is the price?"

    sys_tokens = len(encoding.encode(system_prompt))
    usr_tokens = len(encoding.encode(user_message))
    out_tokens = 80  # assumed average reply length

    input_cost = (sys_tokens + usr_tokens) / 1_000_000 * PRICE_PER_1M_INPUT
    output_cost = out_tokens / 1_000_000 * PRICE_PER_1M_OUTPUT
    per_request = input_cost + output_cost

    print(f"  system prompt        : {sys_tokens:>6} tokens")
    print(f"  user message         : {usr_tokens:>6} tokens")
    print(f"  assumed reply        : {out_tokens:>6} tokens")
    print(f"  cost per request     : ${per_request:.6f}")
    print(f"  at 10,000 requests   : ${per_request * 10_000:.2f}")
    print(f"  at 1,000,000 requests: ${per_request * 1_000_000:.2f}")
    print()
    print(f"  Of that, the SYSTEM PROMPT alone accounts for "
          f"{sys_tokens / (sys_tokens + usr_tokens) * 100:.0f}% of input tokens")
    print("  - and you resend it on every single request, forever. Shortening")
    print("  it is a real cost optimisation, not just tidiness (lectures/10).")
    print()
    print("  >> The prices above are ILLUSTRATIVE. Look up today's real rates")
    print("     and redo this calculation in class.")


if __name__ == "__main__":
    main()
