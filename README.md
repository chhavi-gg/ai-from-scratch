# AI From Scratch

Four small Python programs that show the ideas behind AI. Each one fits on a couple of screens and uses only what comes with Python, so nothing is hidden inside a library.

![Guess, check, adjust and try again until it is close enough](docs/how.jpg)

**[Try all four in your browser](https://chhavi-gg.github.io/ai-from-scratch/)**. Nothing to install, and nothing you type leaves the page.

![A trained network: two corners answer 1 and two answer 0](docs/page.jpg)

| Before you start | |
| --- | --- |
| **Who it's for** | Anyone who wants to know what happens inside an AI. The browser version needs no code |
| **Know first** | Nothing for the page. Simple Python for the files |
| **Why it matters** | Once you have seen an AI guess, learn and fail, it stops being magic, and you know when not to trust it |
| **At the end** | You can explain in plain words how an AI predicts, learns from examples and searches |
| **Time and cost** | About 1 hour to play, 3 hours to read the code. Free |

| Program | The idea | You see it |
| --- | --- | --- |
| [1_next_word.py](1_next_word.py) | Predict what comes next | Write its own short sentences |
| [2_spam_filter.py](2_spam_filter.py) | Learn from labelled examples | Sort messages, and get one wrong |
| [3_search.py](3_search.py) | Turn text into numbers and compare | Rank documents for a search |
| [4_tiny_network.py](4_tiny_network.py) | Learn by correcting mistakes | Train a neural network, with the maths written out |

## What each one teaches

### 1. Guess the next word

![After "the", cat is most likely at 33 percent](docs/1-next-word.svg)

The program counts which word follows which. To write, it picks a next word by those chances, again and again. Large language models are built very differently inside, but the job is the same: given what came before, what is likely next?

### 2. Sort messages

![The filter gets one message wrong because of the word free](docs/2-spam.svg)

It learns how often each word appears in spam and in normal messages, then weighs a new message word by word. It makes one mistake on purpose, because the reason is easy to see: the examples were too few and one-sided. The same thing happens to large systems.

### 3. Search

![Scores for three documents when searching for train my puppy](docs/3-search.svg)

Each text becomes a list of numbers, and similar lists score higher. Common words count for less. Modern search uses numbers that capture meaning, which is how it knows that "puppy" and "young dog" are close.

### 4. Train a network

![The error falls from 0.25 to almost zero over 5,000 steps](docs/4-network.svg)

The network guesses, measures how wrong it was, and nudges every weight a little in the better direction. That's all training is. Here there are 17 weights, so you can follow each one.

## Run it

You need Python 3.8 or newer. There is nothing to install.

```bash
git clone https://github.com/chhavi-gg/ai-from-scratch.git
cd ai-from-scratch
python 1_next_word.py
```

The browser version is the same four programs in JavaScript. Read [web/ai.js](web/ai.js) next to the Python files to compare them.

## Break it, then fix it

Changing these programs teaches more than reading them.

1. **Next word:** replace `TEXT` with a page of your own writing. What does it copy, and what does it get wrong?
2. **Spam filter:** it marks "are you free today" as spam. Add one example that fixes it.
3. **Search:** search for "tomato" and see why "tomatoes" is missed.
4. **Neural network:** set `HIDDEN = 1` and watch it fail to learn.

## What this is not

These are teaching versions with tiny made-up data. For real work, use a tested library such as scikit-learn or PyTorch.

## Three ideas to try

- **Easy:** Give the word guesser a page of your own writing.
- **Medium:** Teach the spam filter ten messages from your own language.
- **Harder:** Train the small network on a different rule, and draw what it learned.

## Where this is used at work

Spam filters, search boxes and phone keyboards use bigger versions of these ideas. Machine learning engineers, analysts and testers need to know where they fail.

## Next step

Learn to read the code in [Python for AI](https://github.com/chhavi-gg/python-for-ai-step-by-step), or see the whole route in [the AI path](https://github.com/chhavi-gg/agentic-ai-learning-path).

## Check your changes

```bash
python -m unittest
node --test
```

The second line checks the browser version, and needs Node.js.

## Licence

MIT. See [LICENSE](LICENSE).
