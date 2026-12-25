"""1. Guess the next word.

Counts which word follows which, then uses those counts to write a sentence.
Large language models are far more capable, but they also work by predicting
what comes next.
"""
import random
from collections import Counter, defaultdict

TEXT = """
the cat sat on the mat . the dog sat on the rug . the cat chased the mouse .
the mouse ran under the mat . the dog chased the cat . the cat ran under the rug .
"""


def train(text):
    words = text.split()
    follows = defaultdict(Counter)
    for current, following in zip(words, words[1:]):
        follows[current][following] += 1
    return follows


def predict(model, word):
    """Return each possible next word with its probability, most likely first."""
    counts = model[word]
    total = sum(counts.values())
    return [(w, n / total) for w, n in counts.most_common()]


def write(model, start, rng, limit=12):
    sentence = [start]
    while sentence[-1] != "." and len(sentence) < limit:
        options = model[sentence[-1]]
        sentence.append(rng.choices(list(options), weights=options.values())[0])
    return " ".join(sentence)


if __name__ == "__main__":
    model = train(TEXT)
    print("After 'the', the model expects:")
    for word, chance in predict(model, "the"):
        print(f"  {word:6} {chance:.0%}")
    print("\nThree sentences it wrote:")
    rng = random.Random(7)
    for _ in range(3):
        print(" ", write(model, "the", rng))
