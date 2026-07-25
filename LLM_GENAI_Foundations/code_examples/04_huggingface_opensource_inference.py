"""
04 - Running an open-source model locally with Hugging Face transformers.

WHAT THIS DEMONSTRATES
    The contrast with scripts 01-03. There, the model lived on someone else's
    server and you sent it text over HTTPS. Here, the model's weights are
    downloaded to YOUR machine and the generation loop runs on YOUR CPU.

    No API key. No per-token cost. No network call at generation time. Also:
    noticeably slower, and a much smaller model than the hosted ones.

    This is still INFERENCE, not training - see lectures/05. You are downloading
    weights someone else already trained and running them. Nothing is learned.

PAIRS WITH
    lectures/05_inference_vs_training.txt
    lectures/08_comparing_providers.txt

HOW TO RUN
    pip install -r requirements.txt
    python 04_huggingface_opensource_inference.py

    FIRST RUN downloads roughly 1 GB of model weights to ~/.cache/huggingface
    and can take several minutes on a slow connection. Later runs load from
    that cache and start in seconds. Warn the class before running this live.
"""

import sys
import time

# VERIFY BEFORE CLASS: Qwen2.5-0.5B-Instruct is ~1 GB and runs on a CPU-only
# laptop with ~4 GB of free RAM. It is deliberately tiny - expect answers that
# are noticeably weaker than the hosted models in scripts 01-03. That gap IS
# part of the lesson. Smaller alternative: "HuggingFaceTB/SmolLM2-360M-Instruct".
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = "You are a concise programming instructor for absolute beginners."
USER_PROMPT = "Explain what an API key is in exactly two sentences."


def main():
    try:
        from transformers import pipeline
    except ImportError:
        sys.exit("ERROR: transformers is not installed.\n"
                 "Run: pip install -r requirements.txt")

    print("=" * 70)
    print(f"LOCAL OPEN-SOURCE MODEL  |  {MODEL_ID}")
    print("=" * 70)
    print("Loading model (first run downloads ~1 GB - please wait)...\n")

    try:
        # `pipeline` bundles tokenizer + model + generation loop into one call.
        # device_map="cpu" keeps this predictable on student laptops; drop it
        # if you have a GPU and want the speed.
        generator = pipeline(
            "text-generation",
            model=MODEL_ID,
            device_map="cpu",
        )
    except Exception as exc:
        sys.exit(f"ERROR: Could not load the model: {exc}\n"
                 "Common causes: no internet on first run, not enough free RAM, "
                 "or not enough disk space in ~/.cache/huggingface")

    # Instruct models expect a chat-style message list, same shape as the
    # hosted APIs. The pipeline applies the model's own chat template for us.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT},
    ]

    print(f"System: {SYSTEM_PROMPT}")
    print(f"User:   {USER_PROMPT}\n")
    print("Generating on CPU (this is the slow part)...\n")

    started = time.time()
    try:
        output = generator(
            messages,
            max_new_tokens=120,   # the local equivalent of max_tokens
            do_sample=True,       # False would make this greedy / deterministic
            temperature=0.7,      # same concept as lectures/04
        )
    except Exception as exc:
        sys.exit(f"ERROR: Generation failed: {exc}")
    elapsed = time.time() - started

    # The pipeline returns the full conversation; the model's reply is the
    # last message in it.
    reply = output[0]["generated_text"][-1]["content"]

    print("RESPONSE")
    print("-" * 70)
    print(reply.strip())

    print("\nNOTES")
    print("-" * 70)
    print(f"  generation time : {elapsed:.1f} seconds on CPU")
    print("  cost            : 0.00 - the weights are on your disk")
    print("  api key needed  : none")
    print("  Compare the ANSWER QUALITY against script 01. A 0.5B-parameter")
    print("  model is roughly a thousand times smaller than a hosted flagship,")
    print("  and it shows. That trade-off - control and cost vs capability -")
    print("  is the real decision when choosing open-source over an API.")


if __name__ == "__main__":
    main()
