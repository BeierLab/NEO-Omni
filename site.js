const $ = selector => document.querySelector(selector);
const menu = $('#menu');
const navigation = $('#navigation');

function setMenu(open) {
  menu.setAttribute('aria-expanded', open);
  menu.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
  menu.querySelector('img').src = 'assets/icons/' + (open ? 'x' : 'menu') + '.svg';
  navigation.classList.toggle('open', open);
}

menu.addEventListener('click', () => setMenu(!navigation.classList.contains('open')));
document.addEventListener('click', event => {
  if (!menu.contains(event.target) && navigation.classList.contains('open')) setMenu(false);
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && navigation.classList.contains('open')) {
    setMenu(false);
    menu.focus();
  }
});

const links = [...navigation.querySelectorAll('a')];
function markSection() {
  const bottom = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  const current = bottom ? links.at(-1) :
    links.filter(link => $(link.hash).getBoundingClientRect().top <= 130).at(-1);
  for (const link of links) {
    if (link === current) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
addEventListener('scroll', markSection, { passive: true });
addEventListener('resize', markSection);
markSection();

const resources = {
  paper: {
    heading: 'arXiv preprint',
    text: 'The preprint has not been posted yet. A BibTeX entry for the project is available below.',
    link: '#citation', action: 'View citation'
  },
  models: {
    heading: 'Model weights',
    text: 'We plan to release the NEO-Omni-2B and NEO-Omni-9B checkpoints. Compare the two variants on 11 audio and audio-video benchmarks.',
    link: '#results', action: 'Compare models'
  },
  demo: {
    heading: 'Interactive demo',
    text: 'The web demo is not live yet. Explore how NEO-Omni matches video frames to the sounds that accompany them.',
    link: '#method', action: 'Explore method'
  }
};
const resourceDialog = $('#resource');
document.querySelectorAll('[data-resource]').forEach(button => {
  button.addEventListener('click', () => {
    const item = resources[button.dataset.resource];
    $('#resource-title').textContent = item.heading;
    $('#resource p').textContent = item.text;
    $('#related').href = item.link;
    $('#related').textContent = item.action;
    resourceDialog.showModal();
  });
});
$('#related').addEventListener('click', () => resourceDialog.close());
document.querySelectorAll('dialog').forEach(dialog => {
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
});

function switcher(section, select) {
  const buttons = document.querySelectorAll(section + ' .switcher button');
  for (const button of buttons) {
    button.addEventListener('click', () => {
      buttons.forEach(item => item.setAttribute('aria-pressed', item === button));
      select(button.dataset);
    });
  }
}

const figures = {
  overview: { alt: $('#diagram').alt, caption: $('figcaption').textContent },
  rope: {
    alt: 'Native RoPE assigns a shared temporal index to each frame and its corresponding audio tokens. Native attention follows the interleaved sequence.',
    caption: 'Native RoPE aligns sound and video on an absolute timeline. At 25 audio tokens per second, a frame at 4 seconds and its corresponding audio token both receive temporal index 100.'
  },
  training: {
    alt: 'Pre-training on speech and text, mid-training on audio followed by audio-video, and supervised fine-tuning on 1.44 million examples.',
    caption: 'Training starts with speech recognition and translation, then progresses to audio and audio-video understanding. We finish with supervised fine-tuning on 1.44 million examples.'
  }
};
switcher('#method', ({ figure }) => {
  const diagram = $('#diagram');
  diagram.src = 'assets/' + figure + '.png';
  diagram.alt = figures[figure].alt;
  $('#enlarge').href = diagram.src;
  $('figcaption').textContent = figures[figure].caption;
});
$('#enlarge').addEventListener('click', event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  const image = $('#lightbox .scroll img');
  image.src = $('#diagram').src;
  image.alt = $('#diagram').alt;
  $('#lightbox').showModal();
  $('.scroll').scrollLeft = 0;
});

// Paper Tables 1 and 2. Each benchmark has equal weight, including MER-UniBench.
const audio = ['MMAU', 'MMAU-Pro', 'MMAR', 'MMSU', 'Big Bench Audio'];
const video = ['Daily-Omni', 'Video-Holmes', 'WorldSense', 'JointAVBench', 'OmniVideoBench', 'MER-UniBench'];
const models = [
  ['NEO-Omni-9B', [75.50, 56.27, 56.80, 59.98, 59.50], [73.18, 56.61, 45.68, 62.25, 37.60, 73.15]],
  ['NEO-Omni-2B', [73.40, 52.08, 52.80, 54.38, 49.00], [70.68, 56.23, 45.62, 56.89, 36.20, 71.57]],
  ['Gemma 4 12B Unified', [64.80, 45.38, 55.40, 57.58, 63.50], [60.23, 44.42, 39.66, 41.96, 28.60, 63.20]],
  ['Qwen3-Omni-30B-A3B', [77.50, 61.22, 66.40, 69.00, 79.80], [71.85, 50.40, 54.00, 53.10, 43.90, 68.74]],
  ['MiniCPM-o 4.5', [76.90, 39.65, 55.75, 60.96, 84.80], [80.20, 64.30, 55.70, 60.00, 36.90, 69.44]]
];
function mean(scores) {
  const sum = scores.reduce((total, score) => total + Math.round(score * 100), 0);
  return Math.round(sum / scores.length) / 100;
}

const columns = ['Audio', 'Audio-video', 'Overall'];
const subsets = {
  all: {
    names: columns,
    scores: (a, v) => [mean(a), mean(v), mean([...a, ...v])],
    note: 'Overall is the unweighted mean of 5 audio and 6 audio-video scores.'
  },
  audio: {
    names: audio, scores: a => a,
    note: 'Big Bench Audio uses speech-to-text evaluation.'
  },
  video: {
    names: video, scores: (a, v) => v,
    note: 'MER-UniBench counts as one benchmark and uses the mean across its nine subsets.'
  }
};

function showResults({ group }) {
  const { names, scores, note } = subsets[group];
  const table = $('#scores');
  const rows = models.map(([model, a, v]) => [model, ...scores(a, v)]);
  const best = names.map((_, i) => Math.max(...rows.map(row => row[i + 1])));
  table.caption.textContent = note;
  table.tHead.innerHTML = '<tr>' + ['Model', ...names].map(s => '<th scope="col">' + s + '</th>').join('') + '</tr>';
  table.tBodies[0].innerHTML = rows.map(([model, ...values]) => {
    const cells = values.map((value, i) =>
      '<td class="' + (value === best[i] ? 'best' : '') + '">' + value.toFixed(2) + '</td>');
    return '<tr class="' + (model.startsWith('NEO-') ? 'ours' : '') + '"><th scope="row">' +
      model + '</th>' + cells.join('') + '</tr>';
  }).join('');
  table.parentElement.scrollLeft = 0;
  $('#metric').textContent = note + ' Higher is better.';
}
switcher('#results', showResults);
showResults({ group: 'all' });

const csv = [
  ['Model', ...audio, ...video, 'Audio mean', 'Audio-video mean', 'Overall'],
  ...models.map(([model, a, v]) => [model, ...[...a, ...v, ...subsets.all.scores(a, v)].map(s => s.toFixed(2))])
].map(row => row.join(',')).join('\r\n');
$('#download').href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));

let resetCopy;
$('#copy').addEventListener('click', async () => {
  const entry = $('#entry');
  const label = $('#copy span');
  try {
    await navigator.clipboard.writeText(entry.textContent);
    label.textContent = 'Copied';
    $('#copy img').src = 'assets/icons/check.svg';
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren(entry);
    label.textContent = document.execCommand('copy') ? 'Copied' : 'Selected';
  }
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => {
    label.textContent = 'Copy';
    $('#copy img').src = 'assets/icons/copy.svg';
  }, 2200);
});
