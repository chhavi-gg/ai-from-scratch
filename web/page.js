import { trainNextWord, predict, pick, split, trainSpam, classify, search, newNetwork, forward, step } from './ai.js';

const $ = (id) => document.getElementById(id);
// Builds an element. Text is set as text, never as HTML, so typed input is safe.
const make = (tag, props = {}, ...children) => {
  const el = Object.assign(document.createElement(tag), props);
  el.append(...children);
  return el;
};

// ---- 1. Guess the next word ----
$('text').value = `the cat sat on the mat. the dog sat on the rug. the cat chased the mouse.
the mouse ran under the mat. the dog chased the cat. the cat ran under the rug.`;
let sentence = [];

function showNext() {
  const follows = trainNextWord($('text').value);
  if (!sentence.length) sentence = [split($('text').value)[0]].filter(Boolean);
  const options = predict(follows, sentence.at(-1));
  const done = /^[.!?]$/.test(sentence.at(-1) ?? '.') || !options.length;
  $('sentence').textContent = sentence.join(' ').replace(/ ([.!?])/g, '$1');
  $('sentence').classList.toggle('done', done);
  const choose = (word) => { sentence.push(word); showNext(); };
  $('options').replaceChildren(...(done ? [make('p', { textContent: sentence.length ? 'The sentence is finished. Start again to write another.' : 'Give it some text to learn from.' })]
    : options.slice(0, 6).map(([word, chance]) => {
      const button = make('button', { className: 'option', onclick: () => choose(word) },
        make('span', { textContent: word === '.' ? '. (end)' : word }), make('span', { textContent: `${Math.round(chance * 100)}%` }));
      button.style.setProperty('--w', `${chance * 100}%`);
      return button;
    })));
  $('pick').disabled = done;
  $('pick').onclick = () => choose(pick(options));
}
$('again').onclick = $('text').oninput = () => { sentence = []; showNext(); };
showNext();

// ---- 2. Sort spam ----
const EXAMPLES = [
  ['win a free prize now', 'spam'], ['claim your free reward today', 'spam'],
  ['urgent your account wins cash', 'spam'], ['free cash click now', 'spam'],
  ['are we meeting today', 'normal'], ['please send the notes', 'normal'],
  ['the class starts at ten', 'normal'], ['your notes were useful thanks', 'normal']
];
let taught = [];

function showSpam() {
  const all = [...EXAMPLES, ...taught];
  const { label, start, clues } = classify(trainSpam(all), $('message').value);
  $('verdict').textContent = clues.length ? (label === 'spam' ? 'Spam' : 'Normal') : 'Type a message';
  $('verdict').className = clues.length ? label : '';
  const rows = clues.map((c) => ({ name: c.word, push: c.push, note: c.known ? '' : ' (new to it)' }));
  if (clues.length && Math.abs(start) > 0.01) rows.unshift({ name: 'Before reading', push: start, note: '' });
  const most = Math.max(1.5, ...rows.map((r) => Math.abs(r.push)));
  $('clues').replaceChildren(
    ...(rows.length ? [make('div', { className: 'scale' }, make('span', { className: 'normal', textContent: '← normal' }), make('span', { className: 'spam', textContent: 'spam →' }))] : []),
    ...rows.map(({ name, push, note }) => {
      const bar = make('i'), width = (Math.abs(push) / most) * 50;
      bar.style.cssText = `width:${width}%;left:${push > 0 ? 50 : 50 - width}%;background:var(${push > 0 ? '--one' : '--zero'})`;
      return make('div', { className: 'clue', title: `${name}${note}: ${push > 0 ? 'towards spam' : 'towards normal'}` },
        make('b', { textContent: name }), make('div', { className: 'track' }, bar));
    }));
  $('count').textContent = `See the ${all.length} messages it learned from`;
  $('examples').replaceChildren(...all.map(([text, kind]) => make('li', {}, make('span', { className: kind, textContent: `${kind}: ` }), text)));
  $('forget').disabled = !taught.length;
  for (const b of document.querySelectorAll('[data-teach]')) b.disabled = !clues.length;
}
$('message').oninput = showSpam;
for (const b of document.querySelectorAll('[data-teach]')) b.onclick = () => { taught.push([$('message').value, b.dataset.teach]); showSpam(); };
$('forget').onclick = () => { taught = []; showSpam(); };
showSpam();

// ---- 3. Search ----
$('documents').value = `how to grow tomatoes in a small garden
how to train a puppy to sit
easy tomato soup recipe
how to repair a flat bicycle tyre`;

function showSearch() {
  const wanted = new Set(split($('query').value));
  const documents = $('documents').value.split('\n').map((d) => d.trim()).filter(Boolean);
  $('results').replaceChildren(...search($('query').value, documents).map(({ document: text, score }) => {
    const meter = make('div', { className: 'meter' }, make('span', { textContent: score.toFixed(2) }));
    meter.style.setProperty('--w', `${score * 100}%`);
    return make('li', {}, ...text.split(/(\s+)/).map((part) => (wanted.has(split(part)[0]) ? make('mark', { textContent: part }) : part)), meter);
  }));
}
$('query').oninput = $('documents').oninput = showSearch;
showSearch();

// ---- 4. Neural network ----
const STEPS_PER_FRAME = 15, LAST_STEP = 10000;
let net, steps, history, running = false;

function reset() {
  net = newNetwork(+$('hidden').value);
  steps = 0;
  history = [step(structuredClone(net))];
  setRunning(false);
  showNetwork();
}

function setRunning(on) {
  running = on;
  $('train').textContent = on ? 'Pause' : steps ? 'Keep training' : 'Train';
  $('train').disabled = steps >= LAST_STEP;
}

function frame() {
  if (!running) return;
  for (let i = 0; i < STEPS_PER_FRAME; i++) {
    const loss = step(net);
    if (++steps % 25 === 0) history.push(loss);
  }
  if (steps >= LAST_STEP) setRunning(false);
  showNetwork();
  requestAnimationFrame(frame);
}

// 0 is blue, 0.5 is cream, 1 is orange.
function color(value) {
  const from = value < 0.5 ? [44, 98, 214] : [250, 238, 218], to = value < 0.5 ? [250, 238, 218] : [232, 86, 42];
  const t = value < 0.5 ? value * 2 : value * 2 - 1;
  return from.map((c, i) => c + (to[i] - c) * t);
}

function showNetwork() {
  const map = $('map').getContext('2d'), n = 48, image = map.createImageData(n, n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    image.data.set([...color(forward(net, [x / (n - 1), 1 - y / (n - 1)]).guess), 255], (y * n + x) * 4);
  }
  map.putImageData(image, 0, 0);

  $('corners').replaceChildren(...[[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b]) => {
    const tag = make('span', { textContent: `${a},${b} → ${forward(net, [a, b]).guess.toFixed(2)}` });
    tag.style.cssText = `${a ? 'right' : 'left'}:8px;${b ? 'top' : 'bottom'}:8px`;
    return tag;
  }));

  const y = (i) => 100 + (i - (net.hidden.length - 1) / 2) * Math.min(48, 176 / net.hidden.length);
  const wire = (x1, y1, x2, y2, w) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(${w > 0 ? '--one' : '--zero'})" stroke-width="${Math.min(9, 0.6 + Math.abs(w) * 0.9)}" stroke-opacity=".75"/>`;
  const dot = (cx, cy) => `<circle cx="${cx}" cy="${cy}" r="9" fill="#fffdf8" stroke="#211d18" stroke-width="2"/>`;
  $('wires').innerHTML = net.hidden.map((w, i) => wire(20, 65, 100, y(i), w[0]) + wire(20, 135, 100, y(i), w[1]) + wire(100, y(i), 180, 100, net.out[i])).join('')
    + dot(20, 65) + dot(20, 135) + net.hidden.map((_, i) => dot(100, y(i))).join('') + dot(180, 100);

  const top = Math.max(0.3, ...history);
  const points = history.map((loss, i) => `${((i * 25) / LAST_STEP) * 400},${86 - (loss / top) * 78}`).join(' ');
  $('curve').innerHTML = `<polyline points="${points}" fill="none" stroke="var(--one)" stroke-width="3" vector-effect="non-scaling-stroke"/>`;
  $('loss').textContent = `Average mistake: ${history.at(-1).toFixed(3)} after ${steps.toLocaleString('en')} rounds`;
}

$('train').onclick = () => { setRunning(!running); requestAnimationFrame(frame); };
$('reset').onclick = $('hidden').onchange = reset;
reset();
