// Run with: node --test
import test from 'node:test';
import assert from 'node:assert/strict';
import { trainNextWord, predict, trainSpam, classify, search, newNetwork, forward, step, XOR } from './ai.js';

test('next word chances add up to 1', () => {
  const chances = predict(trainNextWord('the cat sat. the dog sat. the cat ran.'), 'the');
  assert.equal(chances[0][0], 'cat');
  assert.ok(Math.abs(chances.reduce((total, [, p]) => total + p, 0) - 1) < 1e-9);
});

test('one new example fixes the spam mistake', () => {
  const examples = [['free cash now', 'spam'], ['free prize now', 'spam'], ['see you today', 'normal'], ['send the notes', 'normal']];
  const label = (list) => classify(trainSpam(list), 'free now').label;
  assert.equal(label(examples), 'spam');
  assert.equal(classify(trainSpam([...examples, ['are you free', 'normal']]), 'are you free').label, 'normal');
});

test('search puts the best match first', () => {
  assert.equal(search('train my puppy', ['tomato soup', 'how to train a puppy'])[0].document, 'how to train a puppy');
});

test('the network learns', () => {
  let seed = 1;
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647); // the same start every time
  const net = newNetwork(4, random);
  for (let i = 0; i < 10000; i++) step(net);
  for (const [x, target] of XOR) assert.equal(Math.round(forward(net, x).guess), target);
});
