"""3. Search by similarity.

Turn each text into numbers (TF-IDF), then find the closest one with cosine
similarity. AI search tools use the same idea with much richer numbers.
"""
import math
from collections import Counter

DOCUMENTS = [
    "how to grow tomatoes in a small garden",
    "how to train a puppy to sit",
    "easy tomato soup recipe",
    "how to repair a flat bicycle tyre",
]


def vectorise(text, idf):
    counts = Counter(text.lower().split())
    return {word: n * idf.get(word, 0) for word, n in counts.items()}


def cosine(a, b):
    dot = sum(value * b.get(word, 0) for word, value in a.items())
    size = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / size if size else 0.0


def search(query, documents):
    seen_in = Counter(word for d in documents for word in set(d.lower().split()))
    # Rare words count for more than words that appear everywhere.
    idf = {word: math.log(len(documents) / n) + 1 for word, n in seen_in.items()}
    q = vectorise(query, idf)
    return sorted(((cosine(q, vectorise(d, idf)), d) for d in documents), reverse=True)


if __name__ == "__main__":
    for query in ["train my puppy", "tomato"]:
        print(f"\nSearch: {query}")
        for score, document in search(query, DOCUMENTS):
            print(f"  {score:.2f}  {document}")
    print("\n'tomato' missed 'tomatoes': this method matches exact words, not meaning.")
    print("Learned embeddings were invented to fix that.")
