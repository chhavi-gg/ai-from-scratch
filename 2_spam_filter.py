"""2. Sort messages into spam and normal.

Naive Bayes: learn how common each word is in each group, then ask which group
makes a new message more likely.
"""
import math
from collections import Counter

EXAMPLES = [
    ("win a free prize now", "spam"),
    ("claim your free reward today", "spam"),
    ("urgent your account wins cash", "spam"),
    ("free cash click now", "spam"),
    ("are we meeting today", "normal"),
    ("please send the notes", "normal"),
    ("the class starts at ten", "normal"),
    ("your notes were useful thanks", "normal"),
]


def train(examples):
    words = {"spam": Counter(), "normal": Counter()}
    messages = Counter()
    for text, label in examples:
        words[label].update(text.split())
        messages[label] += 1
    return words, messages


def classify(model, text):
    words, messages = model
    vocabulary = set(words["spam"]) | set(words["normal"])
    scores = {}
    for label in words:
        total = sum(words[label].values())
        # Logs turn many small multiplications into additions.
        score = math.log(messages[label] / sum(messages.values()))
        for word in text.lower().split():
            # +1 stops a word seen in only one group from ruling out the other.
            score += math.log((words[label][word] + 1) / (total + len(vocabulary)))
        scores[label] = score
    return max(scores, key=scores.get)


if __name__ == "__main__":
    model = train(EXAMPLES)
    for message in ["free prize today", "send me the class notes", "are you free today"]:
        print(f"{classify(model, message):6}  {message}")
    print("\nThe last one is a normal question, but the model has only seen 'free' in spam.")
    print("Add 'are you free tomorrow' to EXAMPLES as normal and run it again.")
