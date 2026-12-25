// The same four programs as the Python files, written in JavaScript so they run in a page.
const add = (map, key, n = 1) => map.set(key, (map.get(key) ?? 0) + n);
const sum = (values) => [...values].reduce((a, b) => a + b, 0);
export const split = (text) => text.toLowerCase().match(/[\p{L}\p{M}\p{N}'’]+|[.!?]/gu) ?? [];
const words = (text) => split(text).filter((w) => !/^[.!?]$/.test(w));

// ---- 1. Guess the next word ----
export function trainNextWord(text) {
  const list = split(text), follows = new Map();
  for (let i = 0; i + 1 < list.length; i++) {
    if (!follows.has(list[i])) follows.set(list[i], new Map());
    add(follows.get(list[i]), list[i + 1]);
  }
  return follows;
}
export function predict(follows, word) {
  const counts = follows.get(word) ?? new Map(), total = sum(counts.values());
  return [...counts].map(([w, n]) => [w, n / total]).sort((a, b) => b[1] - a[1]);
}
export function pick(options, random = Math.random) {
  let r = random();
  for (const [word, chance] of options) if ((r -= chance) < 0) return word;
  return options.at(-1)?.[0];
}

// ---- 2. Sort messages ----
export function trainSpam(examples) {
  const model = { words: { spam: new Map(), normal: new Map() }, messages: { spam: 0, normal: 0 } };
  for (const [text, label] of examples) {
    for (const w of words(text)) add(model.words[label], w);
    model.messages[label] += 1;
  }
  return model;
}
// Above 0 means spam. `clues` shows how far each word pushed the score.
export function classify({ words: seen, messages }, text) {
  const vocabulary = new Set([...seen.spam.keys(), ...seen.normal.keys()]).size;
  const chance = (word, label) => Math.log(((seen[label].get(word) ?? 0) + 1) / (sum(seen[label].values()) + vocabulary));
  const start = Math.log(messages.spam / messages.normal);
  const clues = words(text).map((word) => ({
    word,
    push: chance(word, 'spam') - chance(word, 'normal'),
    known: seen.spam.has(word) || seen.normal.has(word)
  }));
  const score = start + sum(clues.map((c) => c.push));
  return { label: score >= 0 ? 'spam' : 'normal', score, start, clues };
}

// ---- 3. Search ----
export function search(query, documents) {
  const seenIn = new Map();
  for (const d of documents) for (const w of new Set(words(d))) add(seenIn, w);
  const rarity = (w) => (seenIn.has(w) ? Math.log(documents.length / seenIn.get(w)) + 1 : 0);
  const numbers = (text) => {
    const counts = new Map();
    for (const w of words(text)) add(counts, w);
    return new Map([...counts].map(([w, n]) => [w, n * rarity(w)]));
  };
  const size = (v) => Math.sqrt(sum([...v.values()].map((n) => n * n)));
  const q = numbers(query);
  return documents.map((document) => {
    const d = numbers(document), both = size(q) * size(d);
    const shared = sum([...q].map(([w, n]) => n * (d.get(w) ?? 0)));
    return { document, score: both ? shared / both : 0 };
  }).sort((a, b) => b.score - a.score);
}

// ---- 4. A tiny neural network ----
export const XOR = [[[0, 0], 0], [[0, 1], 1], [[1, 0], 1], [[1, 1], 0]];
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
export function newNetwork(hidden, random = Math.random) {
  const start = () => random() * 2 - 1;
  return { hidden: Array.from({ length: hidden }, () => [start(), start(), start()]), out: Array.from({ length: hidden }, start), bias: 0 };
}
export function forward(net, x) {
  const hidden = net.hidden.map((w) => sigmoid(w[0] * x[0] + w[1] * x[1] + w[2]));
  return { hidden, guess: sigmoid(hidden.reduce((total, h, i) => total + h * net.out[i], net.bias)) };
}
// One pass over the four examples. Returns the average mistake.
export function step(net, rate = 0.5) {
  let loss = 0;
  for (const [x, target] of XOR) {
    const { hidden, guess } = forward(net, x);
    loss += (guess - target) ** 2;
    const blame = (guess - target) * guess * (1 - guess);
    hidden.forEach((h, i) => {
      const blameHidden = blame * net.out[i] * h * (1 - h);
      net.out[i] -= rate * blame * h;
      net.hidden[i][0] -= rate * blameHidden * x[0];
      net.hidden[i][1] -= rate * blameHidden * x[1];
      net.hidden[i][2] -= rate * blameHidden;
    });
    net.bias -= rate * blame;
  }
  return loss / XOR.length;
}
