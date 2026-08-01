"""
01 - Vectors, magnitude, dot product, Euclidean distance and cosine similarity.

WHAT THIS DEMONSTRATES
    The maths from Part 1 of the lecture, computed by machine so students can
    check the arithmetic they just did on paper. It reproduces all three worked
    examples, and ends by showing that cosine similarity on normalised vectors
    is exactly the dot product.

    Runs entirely OFFLINE. Only needs NumPy - no model downloads, no key, no
    network. This is the script to run when a student's environment is still
    broken.

PAIRS WITH
    lectures/01_vectors_embeddings_and_vector_databases.txt  (Part 1)

HOW TO RUN
    pip install numpy
    python 01_vectors_and_cosine_similarity.py
"""

import sys

try:
    import numpy as np
except ImportError:
    sys.exit("ERROR: numpy is not installed.\n"
             "Run: pip install -r requirements.txt")


# ---------------------------------------------------------------------------
# The three measures, written out longhand.
#
# NumPy has built-ins for all of these (np.linalg.norm, np.dot), and in real
# code you would use them. We spell them out once so the formula on the
# whiteboard and the code on screen are visibly the same thing.
# ---------------------------------------------------------------------------

def magnitude(v):
    """Length of the arrow:  |v| = sqrt(v1^2 + v2^2 + ... + vn^2)

    This is just Pythagoras extended to any number of dimensions.
    """
    return np.sqrt(np.sum(v ** 2))


def dot_product(a, b):
    """a . b = a1*b1 + a2*b2 + ... + an*bn

    Multiply element by element, then add it all up. One number out.
    """
    return np.sum(a * b)


def euclidean_distance(a, b):
    """Straight-line ("ruler") distance between the tips of two arrows.

    SMALLER means more similar. 0 means identical.
    """
    return np.sqrt(np.sum((a - b) ** 2))


def cosine_similarity(a, b):
    """cos_sim(a, b) = (a . b) / (|a| * |b|)

    Divides the magnitudes away, so ONLY the angle survives.
    LARGER means more similar:  1 = same direction, 0 = perpendicular,
    -1 = opposite.
    """
    denominator = magnitude(a) * magnitude(b)
    if denominator == 0:
        # A zero vector has no direction, so the angle is undefined.
        # Real libraries return 0 here rather than crashing; we do the same.
        return 0.0
    return dot_product(a, b) / denominator


def angle_degrees(a, b):
    """The actual angle between two vectors, for intuition.

    np.clip guards against tiny floating point overshoot like 1.0000000002,
    which would make arccos return NaN.
    """
    return np.degrees(np.arccos(np.clip(cosine_similarity(a, b), -1.0, 1.0)))


def rule(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


# ---------------------------------------------------------------------------
# WORKED EXAMPLE 1 - the four 2-D vectors from the lecture.
# ---------------------------------------------------------------------------

def worked_example_1():
    rule("WORKED EXAMPLE 1 - four 2-D vectors (check your paper working)")

    A = np.array([3.0, 4.0])
    B = np.array([6.0, 8.0])    # exactly A doubled -> same direction
    C = np.array([-4.0, 3.0])   # perpendicular to A
    D = np.array([-3.0, -4.0])  # exactly opposite to A

    print("\n  A = [ 3,  4]      B = [ 6,  8]")
    print("  C = [-4,  3]      D = [-3, -4]\n")

    for name, v in [("A", A), ("B", B), ("C", C), ("D", D)]:
        print(f"  |{name}| = {magnitude(v):.4f}")

    print(f"\n  {'pair':<8} {'dot':>8} {'cosine':>9} {'angle':>8} {'euclid':>9}")
    print("  " + "-" * 46)
    for label, x, y in [("A vs B", A, B), ("A vs C", A, C), ("A vs D", A, D)]:
        print(f"  {label:<8} {dot_product(x, y):>8.2f} "
              f"{cosine_similarity(x, y):>9.4f} "
              f"{angle_degrees(x, y):>7.1f}° "
              f"{euclidean_distance(x, y):>9.4f}")

    print("""
  READ THIS CAREFULLY - the two measures DISAGREE about A and B:

    cosine says   1.0  -> identical direction, so identical "meaning"
    euclidean says 5.0 -> five units apart, so NOT identical

  B is literally A doubled. For text, that is the same topic said at twice
  the length. Cosine is the answer we want; Euclidean got fooled by size.""")


# ---------------------------------------------------------------------------
# WORKED EXAMPLE 2 - why Euclidean distance fails on documents.
# ---------------------------------------------------------------------------

def worked_example_2():
    rule("WORKED EXAMPLE 2 - why Euclidean fails on text")

    # Toy word-count vectors over the vocabulary (cricket, biryani).
    S = np.array([1.0, 1.0])    # short note, mentions each once
    L = np.array([50.0, 50.0])  # long article, mentions each fifty times
    M = np.array([1.0, 0.0])    # short note about cricket only

    print("""
  Vocabulary = (cricket, biryani), values are word counts.

    S = [ 1,  1]   short note mentioning both
    L = [50, 50]   long article mentioning both (same 50/50 mix as S)
    M = [ 1,  0]   short note about cricket only
""")

    print(f"  euclidean(S, L) = {euclidean_distance(S, L):>7.2f}   <- looks far away")
    print(f"  euclidean(S, M) = {euclidean_distance(S, M):>7.2f}   <- looks very close")
    print(f"\n  cosine(S, L)    = {cosine_similarity(S, L):>7.4f}   <- same topic mix")
    print(f"  cosine(S, M)    = {cosine_similarity(S, M):>7.4f}   <- only partly related")

    print("""
  Euclidean's verdict: S is much closer to M than to L.
  Cosine's verdict:    S and L are the SAME BLEND of topics, just louder.

  Cosine is right. Document length is not topic. This one example is the
  whole reason cosine similarity is the default for text.""")


# ---------------------------------------------------------------------------
# WORKED EXAMPLE 3 - a 3-D bag of words. Note the formulas do not change
# at all when you add a dimension.
# ---------------------------------------------------------------------------

def worked_example_3():
    rule("WORKED EXAMPLE 3 - 3-D bag of words (the formula does not change)")

    vocab = ("cricket", "match", "biryani")
    docs = {
        "D1": (np.array([2.0, 1.0, 0.0]), "cricket cricket match"),
        "D2": (np.array([1.0, 3.0, 0.0]), "cricket match match match"),
        "D3": (np.array([0.0, 0.0, 2.0]), "biryani biryani"),
        "D4": (np.array([3.0, 2.0, 0.0]), "cricket cricket cricket match match"),
    }

    print(f"\n  Vocabulary = {vocab}\n")
    for name, (vec, text) in docs.items():
        print(f"  {name} = {vec.astype(int).tolist()}   \"{text}\"")

    print(f"\n  {'pair':<10} {'dot':>6} {'cosine':>9}   interpretation")
    print("  " + "-" * 60)
    comparisons = [
        ("D1 vs D4", "D1", "D4", "nearly the same document"),
        ("D1 vs D2", "D1", "D2", "related, different weighting"),
        ("D1 vs D3", "D1", "D3", "nothing in common"),
    ]
    for label, a, b, note in comparisons:
        va, vb = docs[a][0], docs[b][0]
        print(f"  {label:<10} {dot_product(va, vb):>6.1f} "
              f"{cosine_similarity(va, vb):>9.4f}   {note}")

    print("""
  This IS how search engines worked before neural networks: count words,
  build vectors, compare with cosine.

  And here is its fatal limitation, which is why Part 2 exists:
  "refund" and "money back" share ZERO dimensions in a word-count vector,
  so cosine would score them 0.00. Counting words cannot see synonyms.
  Embeddings can - that is script 02.""")


# ---------------------------------------------------------------------------
# NORMALISATION - the trick every production vector store uses.
# ---------------------------------------------------------------------------

def normalisation_demo():
    rule("NORMALISATION - why cosine similarity becomes the dot product")

    def normalise(v):
        """Scale a vector so its magnitude is exactly 1, keeping direction."""
        return v / magnitude(v)

    A = np.array([3.0, 4.0])
    E = np.array([1.0, 7.0])

    A_n, E_n = normalise(A), normalise(E)

    print(f"\n  A            = [{A[0]:.4f}, {A[1]:.4f}]   "
          f"|A|      = {magnitude(A):.4f}")
    print(f"  A normalised = [{A_n[0]:.4f}, {A_n[1]:.4f}]   "
          f"|A_norm| = {magnitude(A_n):.4f}   <- exactly 1")

    print(f"\n  cosine(A, E)                    = {cosine_similarity(A, E):.10f}")
    print(f"  dot product of RAW vectors      = {dot_product(A, E):.10f}   <- unrelated number")
    print(f"  dot product of NORMALISED ones  = {dot_product(A_n, E_n):.10f}   <- identical to cosine")

    print("""
  When both vectors are unit length, the |a| * |b| divisor is 1, so the
  division vanishes and cosine similarity IS the dot product - the single
  fastest operation a CPU has.

  That is not a maths curiosity. It is why we normalise embeddings before
  putting them into FAISS in script 04, and why we then use an INNER PRODUCT
  index there and still call the result "cosine similarity".""")


# ---------------------------------------------------------------------------
# The same maths, unchanged, at 384 dimensions.
# ---------------------------------------------------------------------------

def high_dimensional_demo():
    rule("HIGH DIMENSIONS - the formula is identical, you just cannot draw it")

    # A fixed seed so the class sees the same numbers the instructor does.
    rng = np.random.default_rng(seed=42)

    trials = 500
    print(f"\n  Average over {trials} pairs of RANDOM vectors at each dimension.")
    print("  (We average the ABSOLUTE cosine, because random values scatter")
    print("   evenly either side of zero and would otherwise cancel out.)\n")

    print(f"  {'dims':>6} {'avg |cosine|':>14} {'avg angle':>11}")
    print("  " + "-" * 34)
    for dims in (2, 3, 10, 100, 384, 1536):
        # Two random directions in `dims`-dimensional space, many times over.
        sims = [abs(cosine_similarity(rng.normal(size=dims),
                                      rng.normal(size=dims)))
                for _ in range(trials)]
        avg = sum(sims) / trials
        print(f"  {dims:>5}-D {avg:>14.4f} "
              f"{np.degrees(np.arccos(avg)):>10.1f}°")

    print("""
  Notice the trend: as the dimension count grows, two randomly chosen vectors
  get closer and closer to a similarity of 0.0 - a 90-degree angle.

  In 2-D, two random arrows often point roughly the same way by luck. In
  384-D there is so much room that random things are almost never aligned.

  This is GOOD NEWS. It means that when two real embeddings do score high,
  that similarity is a genuine signal rather than a coincidence. High
  dimensionality gives meaning room to spread out.""")


def main():
    print("=" * 74)
    print("VECTORS AND COSINE SIMILARITY - the maths behind every embedding")
    print("=" * 74)

    worked_example_1()
    worked_example_2()
    worked_example_3()
    normalisation_demo()
    high_dimensional_demo()

    print("\n" + "=" * 74)
    print("NEXT: 02_sentence_embeddings_and_similarity.py")
    print("      Same cosine similarity function - but the vectors now come")
    print("      from a real model instead of from counting words.")
    print("=" * 74 + "\n")


if __name__ == "__main__":
    main()
