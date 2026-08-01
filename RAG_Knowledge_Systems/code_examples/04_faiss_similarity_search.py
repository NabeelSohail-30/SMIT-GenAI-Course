"""
04 - A vector database in miniature: insert, index, query with FAISS.

WHAT THIS DEMONSTRATES
    The three core operations every vector database performs, using the
    simplest possible tool. We build a small knowledge base of support
    articles, index them, and answer questions that share no keywords with
    the correct answer.

    FAISS is a LIBRARY, not a server - it runs inside this Python process.
    No Docker, no account, no key. That is exactly why we use it today: it
    keeps the focus on the concept rather than on setup.

    This is the appetizer. Next lecture we build a full RAG pipeline.

PAIRS WITH
    lectures/01_vectors_embeddings_and_vector_databases.txt  (Part 3)

HOW TO RUN
    pip install -r requirements.txt
    python 04_faiss_similarity_search.py
"""

import sys

MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3

# Our "database". In a real system these would be chunks of your PDFs, docs
# or web pages. Note that each entry carries METADATA (a category and an id)
# alongside the text - that is what lets you cite a source later.
KNOWLEDGE_BASE = [
    {"id": "KB-01", "category": "billing",
     "text": "Customers may request a full refund within 14 days of purchase."},
    {"id": "KB-02", "category": "billing",
     "text": "Invoices are issued on the first working day of each month."},
    {"id": "KB-03", "category": "billing",
     "text": "We accept Visa, Mastercard, and local bank transfer."},
    {"id": "KB-04", "category": "account",
     "text": "To change your password, open Settings and choose Security."},
    {"id": "KB-05", "category": "account",
     "text": "If you cannot sign in, use the 'Forgot my details' link on the login page."},
    {"id": "KB-06", "category": "account",
     "text": "You can permanently close your account from the Privacy tab."},
    {"id": "KB-07", "category": "shipping",
     "text": "Standard delivery inside Pakistan takes three to five working days."},
    {"id": "KB-08", "category": "shipping",
     "text": "Parcels can be tracked using the code sent in your dispatch email."},
    {"id": "KB-09", "category": "shipping",
     "text": "We currently ship to the UAE, Saudi Arabia and the United Kingdom."},
    {"id": "KB-10", "category": "technical",
     "text": "The mobile application requires Android 9 or later."},
    {"id": "KB-11", "category": "technical",
     "text": "Our servers are scheduled for maintenance every Sunday at 2am."},
    {"id": "KB-12", "category": "technical",
     "text": "Export your data as CSV from the Reports screen."},
]

# Every query below is phrased the way a real user would phrase it - which is
# to say, using almost none of the words that appear in the correct article.
QUERIES = [
    "I want my money back",
    "I forgot how to log in",
    "how long until my parcel arrives",
    "which phones is this app compatible with",
    "what is the capital of France",   # deliberately unanswerable
]


def rule(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def main():
    # --- imports ------------------------------------------------------------
    try:
        import numpy as np
    except ImportError:
        sys.exit("ERROR: numpy is not installed.\nRun: pip install -r requirements.txt")

    try:
        import faiss
    except ImportError:
        sys.exit("ERROR: faiss is not installed.\n"
                 "Run: pip install faiss-cpu\n"
                 "(the package is called 'faiss-cpu', but you import 'faiss')")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("ERROR: sentence-transformers is not installed.\n"
                 "Run: pip install -r requirements.txt")

    print(f"Loading '{MODEL_NAME}' (cached after the first run) ...")
    model = SentenceTransformer(MODEL_NAME)

    # =======================================================================
    # OPERATION 1 - INSERT
    # =======================================================================
    rule("OPERATION 1 of 3 - INSERT (embed the documents, add them to the index)")

    texts = [doc["text"] for doc in KNOWLEDGE_BASE]

    # normalize_embeddings=True makes every vector unit length. Combined with
    # the inner-product index below, that gives us exact cosine similarity -
    # see the normalisation section of script 01.
    embeddings = model.encode(texts, normalize_embeddings=True)

    # FAISS is a C++ library. It requires float32, and a contiguous array.
    # sentence-transformers already returns float32, but being explicit here
    # saves a confusing crash when students swap in another embedding source.
    embeddings = np.ascontiguousarray(embeddings, dtype="float32")

    dimension = embeddings.shape[1]

    # IndexFlatIP = "Flat" (store every vector, compare against all of them,
    # exact results) + "IP" (inner product as the score).
    #
    # Because our vectors are normalised, inner product == cosine similarity.
    # That is the standard production trick: the fast operation and the
    # meaningful metric become the same thing.
    #
    # The alternative you will see is IndexFlatL2, which uses squared
    # Euclidean DISTANCE - where lower is better, the opposite direction.
    # Mixing the two up is the most common FAISS bug.
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    print(f"\n  documents embedded : {len(texts)}")
    print(f"  vector dimension   : {dimension}")
    print(f"  vectors in index   : {index.ntotal}")

    print("""
  NOTE what FAISS does NOT store: the text. A FAISS index holds vectors and
  nothing else. It returns POSITIONS (0, 1, 2 ...) and it is your job to keep
  a parallel list mapping each position back to the original document.

  Full vector databases (Chroma, Qdrant, Pinecone) do this bookkeeping for
  you - they store the text and metadata alongside each vector. That is most
  of what you are paying for.""")

    # =======================================================================
    # OPERATION 2 - INDEX
    # =======================================================================
    rule("OPERATION 2 of 3 - INDEX (organise the vectors so search is fast)")

    print(f"""
  We used IndexFlatIP, which is EXACT search: every query is compared against
  all {index.ntotal} vectors. For 12 documents that is instant, and for a few
  hundred thousand it is still fine.

  It does not scale. At 10 million documents, every single query would mean
  10 million x {dimension} multiply-and-add operations. That is where
  APPROXIMATE nearest neighbour (ANN) indexes come in: they check a few
  thousand well-chosen candidates instead of all 10 million, and return the
  right answer ~95-99% of the time.

    exact search = walk into every shop in Karachi
    ANN search   = go to the electronics market, then check that street

  FAISS offers IndexIVFFlat, IndexHNSWFlat and others for this. We are not
  opening them today - just know the trade-off exists and that it is what
  makes similarity search viable at scale.""")

    # =======================================================================
    # OPERATION 3 - QUERY
    # =======================================================================
    rule(f"OPERATION 3 of 3 - QUERY (nearest neighbour search, top {TOP_K})")

    # The query MUST be embedded by the SAME model as the documents.
    # Different model = different vector space = meaningless results.
    query_vectors = model.encode(QUERIES, normalize_embeddings=True)
    query_vectors = np.ascontiguousarray(query_vectors, dtype="float32")

    # search() returns two arrays, one row per query:
    #   scores  - the similarity of each hit (higher is better for IndexFlatIP)
    #   indices - the POSITION of each hit in the order we inserted them
    scores, indices = index.search(query_vectors, TOP_K)

    for q, row_scores, row_indices in zip(QUERIES, scores, indices):
        print(f"\n  QUERY: \"{q}\"")
        print("  " + "-" * 66)
        for rank, (score, idx) in enumerate(zip(row_scores, row_indices), start=1):
            doc = KNOWLEDGE_BASE[idx]  # position -> original document
            print(f"    {rank}. score {score:.4f}  [{doc['id']} | {doc['category']}]")
            print(f"       {doc['text']}")

    print("""
  THREE THINGS TO NOTICE
  ----------------------
  1. "I want my money back" retrieved the REFUND article - and the two share
     not a single word. This is the thing keyword search cannot do, and it is
     the reason this whole module exists.

  2. Scores fall off down the list. Rank 1 is usually well ahead of rank 3.
     That gap is your signal that the top hit is genuinely relevant.

  3. THE TRAP: look at the last query. "What is the capital of France" has no
     answer in our knowledge base - and FAISS returned three results anyway,
     with respectable-looking scores. A vector search NEVER says "not found".
     It always returns the k least-bad matches available.

     If you feed those confidently to an LLM and say "answer using this
     context", you get a confident, wrong answer. Handling this is a core
     part of next week's lecture.""")

    # -----------------------------------------------------------------------
    # A quick look at what a "no good answer" query looks like numerically.
    # -----------------------------------------------------------------------
    rule("BONUS - can we DETECT the unanswerable query?")

    print("\n  Top-1 score for each query:\n")
    for q, row_scores in zip(QUERIES, scores):
        top = row_scores[0]
        verdict = "looks relevant" if top >= 0.35 else "probably nothing useful"
        print(f"    {top:.4f}  {verdict:<24} \"{q}\"")

    print("""
  The unanswerable query scores noticeably lower than the rest. So a
  threshold can help - but be careful:

    - The right threshold depends on your model AND your data. Measure it on
      your own corpus; never copy a number from a tutorial (including 0.35
      above, which was picked to make this demo readable).
    - A threshold that is too high throws away good answers. Too low and
      nonsense gets through.
    - The more robust approach is to retrieve anyway, and instruct the LLM to
      reply "I don't know" when the context does not contain the answer.

  We will do exactly that next week.""")

    print("\n" + "=" * 74)
    print("THE BRIDGE TO NEXT LECTURE")
    print("=" * 74)
    print("""  You have just built the retrieval half of a RAG system:

      documents -> embed -> index -> [user question] -> embed -> top-k

  One arrow is missing:

      -> paste those k results into a prompt -> ask the LLM -> grounded answer

  That arrow is RAG, and you will write it yourself next session - no
  LangChain, no framework, nothing hidden.

  Today we used FAISS in-memory for a quick demo. Next lecture we go deep
  into vector databases and build the full pipeline. This was the appetizer.
""")
    print("=" * 74 + "\n")


if __name__ == "__main__":
    main()
