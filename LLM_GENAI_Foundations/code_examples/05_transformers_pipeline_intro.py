"""
05 - Your first look at the Hugging Face `transformers` library.

WHAT THIS DEMONSTRATES
    The `pipeline` abstraction, which is the friendliest entry point into the
    library. One function call gives you a working model for a named task -
    it downloads the weights, sets up the tokenizer, runs the model, and
    converts the raw numeric output back into something readable.

    We use sentiment-analysis here rather than text generation because the
    model is small (~270 MB), fast on CPU, and the output is easy to read.

    Note the model used here is an ENCODER-only model (BERT family) - built to
    READ and classify rather than to WRITE. See lectures/06 for why that
    distinction matters; encoder models come back as embedding models in the
    next module.

    This is inference, not training - see lectures/05.

PAIRS WITH
    lectures/06_intro_to_transformers.txt
    lectures/05_inference_vs_training.txt

HOW TO RUN
    pip install -r requirements.txt
    python 05_transformers_pipeline_intro.py

    FIRST RUN downloads ~270 MB to ~/.cache/huggingface. Run this one before
    script 04 if you want the lighter download first.
"""

import sys

# Naming the model explicitly is a good habit. If you omit it, `pipeline`
# silently picks a default that can change between library versions - which
# makes results irreproducible for no benefit.
MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"

SAMPLE_TEXTS = [
    "The delivery was fast and the product works perfectly.",
    "Waited three weeks and the box arrived damaged.",
    "It's fine I suppose. Does the job.",
    "I was ready to give up on this shop, but their support team fixed "
    "everything in ten minutes.",
]


def main():
    try:
        from transformers import pipeline
    except ImportError:
        sys.exit("ERROR: transformers is not installed.\n"
                 "Run: pip install -r requirements.txt")

    print("=" * 70)
    print("TRANSFORMERS PIPELINE  |  task: sentiment-analysis")
    print(f"                       |  model: {MODEL_ID}")
    print("=" * 70)
    print("Loading model (first run downloads ~270 MB)...\n")

    try:
        # This one line does four things: fetch the weights, fetch the matching
        # tokenizer, wire them together, and wrap the whole thing in a callable
        # that takes strings and returns labels.
        classifier = pipeline("sentiment-analysis", model=MODEL_ID)
    except Exception as exc:
        sys.exit(f"ERROR: Could not load the model: {exc}\n"
                 "Common causes: no internet on first run, or not enough disk "
                 "space in ~/.cache/huggingface")

    try:
        # Passing a list runs them as a batch, which is faster than looping.
        results = classifier(SAMPLE_TEXTS)
    except Exception as exc:
        sys.exit(f"ERROR: Classification failed: {exc}")

    print("RESULTS")
    print("-" * 70)
    for text, result in zip(SAMPLE_TEXTS, results):
        # 'score' is the model's confidence, 0 to 1. Note it is confidence in
        # its own label, NOT a measure of correctness - look at the last
        # example, which is genuinely mixed but gets forced into one bucket.
        snippet = text if len(text) <= 58 else text[:55] + "..."
        print(f"  {result['label']:<9} {result['score']:.3f}  |  {snippet}")

    print("\nWHAT JUST HAPPENED")
    print("-" * 70)
    print("  1. Your text was tokenized - split into subword pieces and turned")
    print("     into numbers (lectures/02).")
    print("  2. Those numbers went through the model's layers (lectures/06).")
    print("  3. The output numbers were mapped back to the labels POSITIVE and")
    print("     NEGATIVE with a confidence score.")
    print("  The pipeline hid all three steps. That is its whole purpose.")
    print("\n  Note the limitation: this model only knows two labels. The mixed")
    print("  review had to be forced into one of them. A general LLM (scripts")
    print("  01-03) could have replied 'mixed' - it is not restricted to a")
    print("  fixed label set. That flexibility is what you pay a provider for.")


if __name__ == "__main__":
    main()
