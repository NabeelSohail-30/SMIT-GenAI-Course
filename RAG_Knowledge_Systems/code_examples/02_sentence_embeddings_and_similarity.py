"""
02 - Generating real embeddings locally, and measuring semantic similarity.

WHAT THIS DEMONSTRATES
    That a model can score two sentences as similar even when they share no
    words at all - which word counting (script 01) could never do.

    Everything runs LOCALLY on the CPU. No API key, no account, no cost.

    FIRST RUN downloads the model (~90 MB) to ~/.cache/huggingface and needs
    internet. Every run after that is fully offline.
    >> INSTRUCTOR: run this once before class so the download is already
       cached and the class is not watching a progress bar.

PAIRS WITH
    lectures/01_vectors_embeddings_and_vector_databases.txt  (Part 2)

HOW TO RUN
    pip install -r requirements.txt
    python 02_sentence_embeddings_and_similarity.py
"""

import sys

# all-MiniLM-L6-v2: 384 dimensions, ~90 MB, fast on CPU, English-focused.
# The standard starting point. For better quality at several times the cost,
# try "all-mpnet-base-v2" (768-D). For Urdu or other non-English text you need
# a multilingual model such as "paraphrase-multilingual-MiniLM-L12-v2" -
# the default below will do poorly on Urdu.
MODEL_NAME = "all-MiniLM-L6-v2"


def rule(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def load_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("ERROR: sentence-transformers is not installed.\n"
                 "Run: pip install -r requirements.txt")

    print(f"Loading '{MODEL_NAME}' ...")
    print("(first run downloads ~90 MB and needs internet; later runs are offline)")
    try:
        return SentenceTransformer(MODEL_NAME)
    except Exception as exc:
        sys.exit(f"ERROR: could not load the model: {exc}\n"
                 "Check your internet connection for the first run.")


# ---------------------------------------------------------------------------
# PART A - what does an embedding actually look like?
# ---------------------------------------------------------------------------

def inspect_one_embedding(model, np):
    rule("PART A - what an embedding actually is")

    sentence = "How do I get a refund?"

    # encode() does the whole pipeline in one call:
    #   tokenize -> transformer -> one vector per token -> mean pooling
    #   -> ONE vector for the whole sentence.
    vector = model.encode(sentence)

    print(f"\n  input text : \"{sentence}\"")
    print(f"  output type: {type(vector).__name__}")
    print(f"  dimensions : {vector.shape[0]}   <- every sentence becomes exactly this many numbers")
    print(f"  magnitude  : {np.linalg.norm(vector):.4f}")
    print(f"\n  first 8 of the {vector.shape[0]} numbers:")
    print("   ", np.array2string(vector[:8], precision=4, floatmode="fixed"))

    # The length of the INPUT does not change the length of the OUTPUT.
    short = model.encode("Hi.")
    long = model.encode("Hi. " * 60)
    print(f"\n  \"Hi.\" (1 word)      -> {short.shape[0]} dimensions")
    print(f"  a 60x longer text  -> {long.shape[0]} dimensions")
    print("  Fixed-length output regardless of input length. That is what makes")
    print("  every embedding comparable to every other one.")

    print("""
  Nobody can read those numbers, and no single dimension has a name. They
  were not designed - they emerged from training. Their ONLY purpose is that
  the distance between two of them is meaningful.""")


# ---------------------------------------------------------------------------
# PART B - the headline result: meaning beats spelling.
# ---------------------------------------------------------------------------

def word_overlap(a, b):
    """Crude keyword-matching baseline, to stand in for a SQL LIKE query.

    Returns the fraction of shared words (Jaccard similarity). This is roughly
    what a traditional database can do, and we want students to see it fail.
    """
    wa = set(a.lower().strip(".?!").replace("?", "").split())
    wb = set(b.lower().strip(".?!").replace("?", "").split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def compare_pairs(model, np):
    rule("PART B - semantic similarity vs keyword matching")

    pairs = [
        # (sentence A, sentence B, what we expect)
        ("How do I get a refund?",
         "Can I get my money back?",
         "same meaning, no shared keywords"),

        ("The cat sits on the mat.",
         "A feline is resting on the rug.",
         "same meaning, almost no shared words"),

        ("I need to reset my password.",
         "How can I recover my account login?",
         "same intent, different words"),

        ("Karachi is the largest city in Pakistan.",
         "Pakistan's biggest city is Karachi.",
         "same fact, reordered"),

        ("The weather is nice today.",
         "I need to reset my password.",
         "completely unrelated"),

        ("Python is a programming language.",
         "Pythons are large snakes.",
         "shares the KEYWORD, different meaning"),
    ]

    sentences_a = [p[0] for p in pairs]
    sentences_b = [p[1] for p in pairs]

    # normalize_embeddings=True gives unit-length vectors, so cosine similarity
    # is just the dot product (see script 01's normalisation demo).
    emb_a = model.encode(sentences_a, normalize_embeddings=True)
    emb_b = model.encode(sentences_b, normalize_embeddings=True)

    print(f"\n  {'keyword':>8} {'semantic':>9}   sentence pair")
    print("  " + "-" * 68)
    for i, (a, b, note) in enumerate(pairs):
        # Both vectors are unit length, so np.dot IS the cosine similarity.
        semantic = float(np.dot(emb_a[i], emb_b[i]))
        keyword = word_overlap(a, b)
        print(f"  {keyword:>8.2f} {semantic:>9.4f}   {note}")
        print(f"  {'':>8} {'':>9}     A: \"{a}\"")
        print(f"  {'':>8} {'':>9}     B: \"{b}\"")
        print()

    print("""  THE POINT: look at the refund pair. Keyword overlap is near zero -
  a SQL LIKE query finds nothing. Semantic similarity is high, because the
  model was trained on meaning rather than spelling.

  Then look at the Python pair: HIGH keyword overlap, but the model correctly
  scores it lower than the pairs that actually mean the same thing.

  That difference is the entire reason RAG works.""")


# ---------------------------------------------------------------------------
# PART C - a similarity matrix over a mixed set of sentences.
# ---------------------------------------------------------------------------

# Three clear topics. Script 03 plots these same sentences, so keep the two
# lists in sync if you edit them.
SENTENCES = [
    # --- food ---
    "Biryani is my favourite dish.",
    "This restaurant serves excellent karahi.",
    "I am cooking dinner for my family tonight.",
    # --- sport ---
    "Pakistan won the cricket match yesterday.",
    "He scored a century in the final over.",
    "The football team is training for the tournament.",
    # --- programming ---
    "Python is great for data science.",
    "I need to fix this bug in my code.",
    "The API returns a JSON response.",
]

TOPICS = ["food"] * 3 + ["sport"] * 3 + ["programming"] * 3


def similarity_matrix(model, np):
    rule("PART C - similarity matrix (no topic labels were given to the model)")

    emb = model.encode(SENTENCES, normalize_embeddings=True)

    # All pairs at once. Because rows are unit length, this matrix product
    # gives every pairwise cosine similarity in a single operation - exactly
    # what a vector database does internally, just at a larger scale.
    sim = emb @ emb.T

    print("\n  Sentences:")
    for i, (s, t) in enumerate(zip(SENTENCES, TOPICS)):
        print(f"    [{i}] ({t:<11}) {s}")

    print("\n  Cosine similarity matrix:\n")
    print("        " + "".join(f"{i:>7}" for i in range(len(SENTENCES))))
    print("      " + "-" * (7 * len(SENTENCES) + 1))
    for i in range(len(SENTENCES)):
        row = "".join(f"{sim[i][j]:>7.2f}" for j in range(len(SENTENCES)))
        print(f"  [{i}] |{row}")

    print("""
  How to read it:
    - The diagonal is 1.00 - every sentence is identical to itself.
    - The matrix is symmetric: sim(a,b) == sim(b,a).
    - Look at the 3x3 blocks along the diagonal. Sentences 0-2 (food) score
      higher with each other than with 3-5 (sport) or 6-8 (programming).

  The model was never told these topics exist. The clustering came purely
  from meaning. Script 03 draws this as a picture.""")

    # Show the average within-topic vs across-topic score, so the clustering
    # is a number and not just a vibe.
    within, across = [], []
    for i in range(len(SENTENCES)):
        for j in range(i + 1, len(SENTENCES)):
            (within if TOPICS[i] == TOPICS[j] else across).append(float(sim[i][j]))

    print(f"\n  average similarity, SAME topic     : {sum(within)/len(within):.4f}")
    print(f"  average similarity, DIFFERENT topic: {sum(across)/len(across):.4f}")
    print("  A clear gap - and that gap is what makes retrieval possible.")


# ---------------------------------------------------------------------------
# PART D - the failure mode students must know about before they ship.
# ---------------------------------------------------------------------------

def failure_modes(model, np):
    rule("PART D - what embeddings DO NOT capture (read this before you ship)")

    traps = [
        ("I loved this product, it works perfectly.",
         "I hated this product, it broke immediately.",
         "OPPOSITE sentiment - but same topic, so the score is HIGH"),

        ("The meeting is on Monday.",
         "The meeting is on Friday.",
         "different FACT - the model barely notices"),

        ("Ali paid Ahmed 500 rupees.",
         "Ahmed paid Ali 500 rupees.",
         "reversed roles - nearly identical score"),

        ("It is very hot outside.",
         "It is very cold outside.",
         "antonyms score HIGH, not negative"),
    ]

    a = model.encode([t[0] for t in traps], normalize_embeddings=True)
    b = model.encode([t[1] for t in traps], normalize_embeddings=True)

    print()
    for i, (sa, sb, note) in enumerate(traps):
        print(f"  score {float(np.dot(a[i], b[i])):.4f}   {note}")
        print(f"                A: \"{sa}\"")
        print(f"                B: \"{sb}\"\n")

    print("""  Embeddings measure "is this ABOUT the same thing", not "does this SAY
  the same thing". Negation, numbers, dates, and who-did-what-to-whom are
  weak spots for every model in this family.

  Two direct consequences for RAG:
    1. Retrieval can hand the LLM a passage that is on-topic but says the
       opposite of what the user needs. The generation step has to catch it.
    2. Do not use raw cosine similarity for sentiment, fact-checking or
       contradiction detection. Different problem, different tool.""")


def main():
    try:
        import numpy as np
    except ImportError:
        sys.exit("ERROR: numpy is not installed.\n"
                 "Run: pip install -r requirements.txt")

    model = load_model()

    inspect_one_embedding(model, np)
    compare_pairs(model, np)
    similarity_matrix(model, np)
    failure_modes(model, np)

    print("\n" + "=" * 74)
    print("TRY IT YOURSELF")
    print("=" * 74)
    print("""  Edit SENTENCES near the top of this file and re-run. Good experiments:
    - add two sentences on a brand new topic and watch them form their own
      block in the matrix
    - add an Urdu or Roman Urdu sentence and see how badly this English-only
      model handles it (then switch MODEL_NAME to a multilingual model)
    - write two sentences you think are related and see whether the model
      agrees with you

  NEXT: 03_visualize_embeddings_pca.py  -  the same sentences, as a picture.""")
    print("=" * 74 + "\n")


if __name__ == "__main__":
    main()
