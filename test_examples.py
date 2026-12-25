"""Run with: python -m unittest"""
import importlib
import random
import unittest

next_word = importlib.import_module("1_next_word")
spam = importlib.import_module("2_spam_filter")
search = importlib.import_module("3_search")
network = importlib.import_module("4_tiny_network")


class Examples(unittest.TestCase):
    def test_next_word_probabilities_add_up(self):
        model = next_word.train(next_word.TEXT)
        self.assertAlmostEqual(sum(p for _, p in next_word.predict(model, "the")), 1)
        self.assertTrue(next_word.write(model, "the", random.Random(0)).startswith("the "))

    def test_spam_filter(self):
        model = spam.train(spam.EXAMPLES)
        self.assertEqual(spam.classify(model, "free prize today"), "spam")
        self.assertEqual(spam.classify(model, "send me the class notes"), "normal")

    def test_search_puts_best_match_first(self):
        self.assertIn("puppy", search.search("train my puppy", search.DOCUMENTS)[0][1])

    def test_network_learns_xor(self):
        net = network.train()
        for x, target in network.DATA:
            self.assertEqual(round(network.forward(net, x)[1]), target)


if __name__ == "__main__":
    unittest.main()
