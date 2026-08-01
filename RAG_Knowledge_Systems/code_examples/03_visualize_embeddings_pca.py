"""
03 - Seeing the meaning space: projecting 384-D embeddings down to 2-D.

WHAT THIS DEMONSTRATES
    We cannot picture 384 dimensions, but we can flatten them onto a page.
    This script embeds 16 sentences across 4 topics and plots them. Sentences
    about the same topic land together - with no labels given to the model and
    no shared keywords required.

    This is the most convincing demo in the lecture. Project the PNG.

    Runs locally. Uses the same cached model as script 02.

    >> IMPORTANT CAVEAT to say out loud in class: a 2-D projection is a
       SHADOW of the real space. Things that look close in the shadow may not
       be close in 384-D. Use the picture for intuition; always compute real
       similarity on the FULL vectors (script 02).

PAIRS WITH
    lectures/01_vectors_embeddings_and_vector_databases.txt  (Part 2)

HOW TO RUN
    pip install -r requirements.txt
    python 03_visualize_embeddings_pca.py

    Writes embeddings_2d.png next to this file, and opens a window if your
    environment has a display.
"""

import os
import sys

MODEL_NAME = "all-MiniLM-L6-v2"
OUTPUT_FILE = "embeddings_2d.png"

# Four topics, four sentences each. Deliberately chosen so that sentences in
# the same group share almost NO words - the grouping in the plot therefore
# cannot be explained by keyword overlap.
DATA = [
    # (sentence, topic, short label for the plot)
    ("Biryani is my favourite dish.",                     "food",        "biryani"),
    ("This restaurant serves excellent karahi.",          "food",        "restaurant"),
    ("I am cooking dinner for my family tonight.",        "food",        "cooking"),
    ("The naan was fresh and still warm.",                "food",        "naan"),

    ("Pakistan won the cricket match yesterday.",         "sport",       "cricket win"),
    ("He scored a century in the final over.",            "sport",       "century"),
    ("The football team is training for the tournament.", "sport",       "football"),
    ("She broke the national swimming record.",           "sport",       "swimming"),

    ("Python is great for data science.",                 "programming", "python"),
    ("I need to fix this bug in my code.",                "programming", "bug"),
    ("The API returns a JSON response.",                  "programming", "api"),
    ("Git makes it easy to roll back a change.",          "programming", "git"),

    ("It has been raining heavily since morning.",        "weather",     "rain"),
    ("Karachi gets very humid in the summer.",            "weather",     "humid"),
    ("There is a storm expected tomorrow night.",         "weather",     "storm"),
    ("The temperature dropped below ten degrees.",        "weather",     "cold"),
]

# A distinct colour per topic. Kept explicit rather than automatic so the
# instructor can point at the legend and say which is which.
TOPIC_COLOURS = {
    "food":        "#d95f02",  # orange
    "sport":       "#1b9e77",  # green
    "programming": "#7570b3",  # purple
    "weather":     "#e7298a",  # pink
}


def main():
    # --- imports, each with a friendly failure message ---------------------
    try:
        import numpy as np
    except ImportError:
        sys.exit("ERROR: numpy is not installed.\nRun: pip install -r requirements.txt")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("ERROR: sentence-transformers is not installed.\n"
                 "Run: pip install -r requirements.txt")

    try:
        from sklearn.decomposition import PCA
    except ImportError:
        sys.exit("ERROR: scikit-learn is not installed.\n"
                 "Run: pip install -r requirements.txt")

    try:
        import matplotlib
        # Fall back to the non-interactive backend on headless machines
        # (servers, WSL without an X server, some Docker images) so that
        # saving the PNG still works.
        if not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("ERROR: matplotlib is not installed.\n"
                 "Run: pip install -r requirements.txt")

    sentences = [row[0] for row in DATA]
    topics = [row[1] for row in DATA]
    labels = [row[2] for row in DATA]

    # --- step 1: embed ------------------------------------------------------
    print(f"Loading '{MODEL_NAME}' (cached after the first run) ...")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Embedding {len(sentences)} sentences ...")
    embeddings = model.encode(sentences, normalize_embeddings=True)
    print(f"  embeddings shape: {embeddings.shape}"
          f"   <- {embeddings.shape[0]} sentences, {embeddings.shape[1]} dimensions each")

    # --- step 2: project 384-D down to 2-D ----------------------------------
    # PCA finds the two directions along which the data varies MOST, and
    # flattens everything onto that plane. It is fast, deterministic (same
    # picture every run) and it preserves the broad structure of the space.
    print("Projecting 384-D -> 2-D with PCA ...")
    pca = PCA(n_components=2)
    points = pca.fit_transform(embeddings)

    explained = pca.explained_variance_ratio_.sum()
    print(f"  these 2 dimensions capture {explained:.1%} of the total variation")
    print(f"  ...which means roughly {1 - explained:.1%} of the information was")
    print("     thrown away to fit it on a page. That is the cost of the picture.")

    # --- step 3: plot -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 8))

    for topic, colour in TOPIC_COLOURS.items():
        idx = [i for i, t in enumerate(topics) if t == topic]
        ax.scatter(points[idx, 0], points[idx, 1],
                   c=colour, s=170, alpha=0.85,
                   edgecolors="white", linewidths=1.5,
                   label=topic, zorder=3)

    # Label each point so the class can read what clustered with what.
    # Real embeddings cluster tightly, so labels WILL overlap. Two cheap
    # mitigations: alternate above/below the marker, and outline the text in
    # white so it stays readable when it does collide.
    import matplotlib.patheffects as path_effects
    for i, label in enumerate(labels):
        below = i % 2 == 0
        text = ax.annotate(label,
                           (points[i, 0], points[i, 1]),
                           xytext=(0, -19 if below else 12),
                           textcoords="offset points",
                           ha="center", fontsize=9, color="#222222", zorder=5)
        text.set_path_effects([
            path_effects.withStroke(linewidth=3, foreground="white")])

    ax.set_title(
        "Sentence embeddings projected to 2-D\n"
        "The model was never told these topics exist - the grouping is pure meaning",
        fontsize=13, pad=15)
    ax.set_xlabel(f"PCA component 1  ({pca.explained_variance_ratio_[0]:.1%} of variance)")
    ax.set_ylabel(f"PCA component 2  ({pca.explained_variance_ratio_[1]:.1%} of variance)")
    ax.legend(title="topic", loc="best", framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.4, zorder=0)
    ax.axhline(0, color="#999999", linewidth=0.8, zorder=1)
    ax.axvline(0, color="#999999", linewidth=0.8, zorder=1)
    fig.tight_layout()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUTPUT_FILE)
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to: {out_path}")

    print("""
WHAT TO POINT AT ON THE PROJECTOR
  1. Four clean groups, one per topic. No labels were given to the model.
  2. "biryani" and "naan" sit together despite sharing zero words. Keyword
     search could never connect them.
  3. Which groups sit near each other? Sport and weather often drift closer
     than programming does to anything - both are about the physical world
     outside. Ask the class why before you explain.
  4. Any outlier? A sentence that landed in the wrong neighbourhood is worth
     discussing: what did the model latch onto?

REMEMBER THE CAVEAT
  This is a shadow of a 384-dimensional object. Two points touching on the
  page are not necessarily close in the real space. Use the picture to build
  intuition; use script 02's numbers to make decisions.

  Also worth mentioning: t-SNE and UMAP are the other tools you will see for
  this. They produce tighter, prettier clusters, but they are slow, random
  from run to run, and the distances BETWEEN their clusters are meaningless.
  PCA is the honest default.
""")

    # Only meaningful on a machine with a display; harmless otherwise.
    try:
        plt.show()
    except Exception:
        pass

    print("NEXT: 04_faiss_similarity_search.py  -  now we SEARCH this space.\n")


if __name__ == "__main__":
    main()
