#!/usr/bin/env python3
"""CS-30: VectorDB.search() returns each stored round once, at its best score.

Why
---
2026-12-08: search() runs three similarity searches (the combined user+assistant embedding, the user-only one and
the assistant-only one), takes the top k of each and merges them. The merge never removed duplicates, and a round
that matches on its combined text usually matches on one of its halves too, so the same past round was pasted into
the prompt two or three times. That spent the vector-database token budget on repeats and crowded out other relevant
rounds; the pre-CS-30 golden_response baselines had 8 such repeats in one model's capture alone.

What it proves
--------------
* A round found through more than one column is returned exactly once.
* The copy kept is the best-scoring one (its column header and score are those of the best match).
* The results are still sorted best first, and rounds found by only one column are not lost.
* An empty database still returns [].

No model is loaded: the embedder is a stand-in that returns fixed vectors, and token counting is stubbed.
Runs in the llama env (VectorDB imports llama_cpp helpers):  python check_vector_search_dedupe.py
"""
import os
import sys
from threading import Lock

import numpy as np
import pandas as pd

# testlib finds the library under test and this machine's paths (tests/README.md).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from testlib import settings  # noqa: E402
settings.use_src()

from amadeo_utils.ai.llm.vector_database.VectorDB import VectorDB  # noqa: E402

failures = []


def check(ok, label, detail=""):
    """Prints one PASS/FAIL line and records a failure."""
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"\n        {detail}" if not ok and detail else ""))
    if not ok:
        failures.append(label)


class FakeEmbedder:
    """Stands in for the embedding llama_cpp.Llama: every query embeds to the same unit vector along x."""

    def embed(self, text):
        return [1.0, 0.0, 0.0]


def unit(x, y):
    """A 3-d float32 vector at the given x/y direction, so its cosine similarity to the query is easy to reason about."""
    v = np.array([x, y, 0.0], dtype=np.float32)
    return v / np.linalg.norm(v)


def make_db(rows):
    """
    Builds a VectorDB around a hand-made DataFrame, bypassing __init__ (which would load models).

    :param rows: list of (user_text, combined_vec, user_vec, assistant_vec)
    :return: a VectorDB whose search() runs for real over those rows
    """
    db = VectorDB.__new__(VectorDB)
    db.debug = False
    db.embedding_gpu_lock = Lock()
    db.generating_gpu_lock = Lock()
    db.llm_embedder = FakeEmbedder()
    db._expected_embedding_dim = 3
    db.find_token_count = lambda role, prompt: 1   # the stock version needs a loaded generator
    db.df = pd.DataFrame([{
        "user_text": user, "assistant_text": f"answer to {user}",
        "user_token_count": 3, "assistant_token_count": 4,
        "embedding": combined, "user_embedding": u, "assistant_embedding": a,
    } for user, combined, u, a in rows])
    return db


# Round A matches well in every column (the duplicate case); B only in its combined text; C only in its assistant text;
# D matches nothing well. With k=2, A is in the top 2 of all three columns.
db = make_db([
    ("A", unit(1, 0.10), unit(1, 0.05), unit(1, 0.20)),   # user column is A's best match
    ("B", unit(1, 0.30), unit(0.1, 1),  unit(0.1, 1)),
    ("C", unit(0.1, 1),  unit(0.1, 1),  unit(1, 0.25)),
    ("D", unit(0.1, 1),  unit(0.2, 1),  unit(0.1, 1)),
])
results = db.search("anything", ignore_user=False, ignore_assistant=False, k=2)
users = [r[1] for r in results]
scores = [r[5] for r in results]

check(users.count("A") == 1, "a round found through all three columns is returned once", f"got {users}")
check(len(users) == len(set(users)), "no round is returned twice", f"got {users}")
check({"A", "B", "C"} <= set(users), "rounds found by only one column are kept", f"got {users}")
check(scores == sorted(scores, reverse=True), "results are sorted best first", f"scores {scores}")
a = results[users.index("A")]
best_a = float(np.dot(unit(1, 0.05), np.array([1.0, 0.0, 0.0], dtype=np.float32)))
check(a[0] == "user_embedding" and abs(a[5] - best_a) < 1e-6,
      "the copy kept is the best-scoring one (A's user-text match)", f"kept {a[0]} at {a[5]}")

# An empty database short-circuits before embedding anything.
empty = make_db([])
empty.df = pd.DataFrame()
check(empty.search("anything", False, False, k=2) == [], "an empty database returns []")

print(f"\n{len(failures)} failure(s)")
sys.exit(len(failures))
