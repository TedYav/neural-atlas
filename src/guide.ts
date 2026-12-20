import { isEmbedding, isNorm, type Region, type TensorKind } from './atlas.ts'
import { icon } from './icons.ts'
import { full, short } from './math.ts'
import { activeSize, blockAt, counts, helloWork, routedAt, type Model } from './models.ts'
import type { Lens } from './navigate.ts'
import { signed } from './draw/details.ts'

const matrixCopy: Record<TensorKind, string> = {
  map: 'This learned projection changes the size or the mix of the features passing through it.',
  vector: 'One learned number per channel or expert.',
  table: 'A lookup table places image patches in the picture.',
  memory: 'A short filter mixes four nearby positions in one channel.',
  gain: 'These gains rescale individual features.',
  tokens: 'Each row gives one token its starting list of numbers.',
  positions: 'Add this row to a token to mark its place in the sentence.',
  query: 'A query is what this token looks for. Compare it with keys to decide where to pay attention.',
  key: 'Each token offers a key. A better match with the query gets a larger share of attention.',
  value: 'These weights produce the information each token can pass along when it gets attention.',
  mix: 'Combine what all the heads found into a single update to this token.',
  gate: 'This branch controls how much of each feature gets through.',
  up: 'Turn the token into a new list of features. Different neurons respond to different patterns.',
  down: 'Combine the features into an update that fits the original token vector.',
  norm1: 'Rescale the token’s numbers before attention so they stay in a useful range.',
  norm2: 'Rescale the updated numbers before looking for patterns in them.',
  final: 'One last rescaling prepares the token for its vocabulary scores.',
  logits: 'Each row scores a possible next token. Softmax turns those scores into probabilities.',
  route: 'The router scores the experts for this token. Only the highest-scoring experts do the work.',
}

export function explanation(m: Model, r: Region) {
  switch (r.role) {
    case 'input':
      if (m.kimi?.hybrid)
        return 'Text uses the token table. For images a separate 27-block encoder turns patches into text-width features.'
      return m.positions
        ? 'Turn each piece of text into numbers, then add a signal for its position.'
        : 'Look up a list of numbers for each token. Position will enter later, in attention.'
    case 'output':
      return m.tied
        ? 'Normalize the result and reuse the embedding table to score every possible next token.'
        : 'Normalize the result and score every possible next token.'
    case 'layer':
      if (blockAt(m, r.plate).a.method === 'kda')
        return (
          'Kimi Delta Attention updates a running memory. ' +
          (r.plate === 1 ? 'This first block is dense.' : 'Then 16 routed and 2 shared experts run.')
        )
      if (m.kimi && r.plate === 1) return 'This first block is dense. The experts start in block 2.'
      if (blockAt(m, r.plate).a.method === 'dsa')
        return 'An index chooses up to 2,048 positions to look back at. Shared and routed experts then process the token.'
      return 'Hover or tap a head to see which tokens it draws on. The brighter the arc, the stronger the attention.'
    case 'attention':
      if (blockAt(m, r.plate).a.method === 'kda')
        return 'Each head updates a fixed-size memory as tokens arrive. Older information can fade.'
      if (m.kimi)
        return m.kimi.hybrid
          ? 'An index picks positions to read. The heads gather values from those positions in parallel.'
          : 'Heads share a compressed record of earlier tokens. Each head projects it into its own keys and values.'
      return 'Attention heads work in parallel. Each mixes information from the current token and earlier tokens.'
    case 'feed':
      if (m.kimi && routedAt(m, r.plate))
        return `A router selects ${m.active} of ${m.experts} experts for this token. ${m.kimi.shared === 1 ? 'One shared expert always runs.' : 'Two shared experts always run.'}`
      return routedAt(m, r.plate)
        ? `Only ${m.active} of these ${m.experts} experts process a given token. The router blends their answers.`
        : 'A small network inside the block transforms each token separately, then adds its update back.'
    case 'head':
      if (blockAt(m, r.plate).a.method === 'kda')
        return 'This head reads and updates its own memory, carrying context forward without keeping every past token.'
      if (m.kimi)
        return 'This head builds its own query, key and value from compressed features shared across heads.'
      return m.heads !== m.kv
        ? `This head asks its own question. It shares a set of keys and values with ${m.heads / m.kv - 1} other head${m.heads / m.kv === 2 ? '' : 's'}.`
        : 'A query looks for matching keys. The better the match, the more of that token’s value passes through.'
    case 'kv':
      return `A group of ${m.heads / m.kv} heads shares these keys and values. Each head still has its own query.`
    case 'shared':
      return 'This expert processes every token alongside the specialists selected by the router.'
    case 'group':
      return r.address.startsWith('IN:IMG')
        ? 'The image encoder processes patches of a picture. It stays idle during text-only examples.'
        : 'These smaller projections and control values help the block mix and carry the signal.'
    case 'expert':
      return `One of ${m.experts} specialist networks. A router chooses ${m.active} for each token in this block.`
    case 'matrix':
      if (r.plate > 0 && r.plate <= m.layers && blockAt(m, r.plate).a.method === 'kda') {
        if (r.tensor!.kind === 'query')
          return 'This head uses the query to read information from its running memory.'
        if (r.tensor!.kind === 'key') return 'The key identifies which part of this head’s memory to update.'
        if (r.tensor!.kind === 'value') return 'The value supplies new content for this head’s memory.'
      }
      return matrixCopy[r.tensor!.kind]
    case 'unit': {
      const kind = r.tensor!.kind
      if (kind === 'vector') return matrixCopy.vector
      if (isNorm(kind)) return 'Each learned number adjusts a feature during normalization.'
      if (isEmbedding(kind))
        return 'One row of the lookup table. Zoom into the colored dots to read the stored numbers.'
      if (kind === 'logits')
        return 'Multiply the final token vector by these weights and add the products to get one score.'
      return `Multiply each input by its weight, then add the results${r.tensor!.bias ? ' and a bias' : ''}. Zoom into the dots to read the numbers.`
    }
    case 'weight':
      return 'One learned number among ' + full(counts(m).total) + '.'
  }
}

export const dataName = (m: Model) =>
  m.data === 'live' ? 'Live model' : m.data === 'hypothetical' ? 'Hypothetical model' : 'Simulated weights'

export function modelInfo(m: Model) {
  const c = counts(m)
  const total = (n: number) => full(n)
  const rows = [
    ['Unique parameters', total(c.total)],
    [m.positions ? 'Token & position tables' : 'Token table', total(c.embedding - c.vision)],
    ...(c.vision ? [['Vision encoder & bridge', total(c.vision)]] : []),
    [
      m.kimi ? `${m.layers} blocks · combined` : `${m.layers} blocks × ${total(c.blocks[0].total)}`,
      total(c.total - c.output - c.embedding),
    ],
    [m.tied ? 'Final norm · shared output table' : 'Final norm & output table', total(c.output)],
    ['Numbers per token', total(m.width)],
    m.kimi ? ['Heads per block', total(m.heads)] : ['Query heads / key-value heads', `${m.heads} / ${m.kv}`],
    ...(m.kimi
      ? [
          ['Always-on experts per sparse block', total(m.kimi.shared)],
          ['Routed experts per sparse block', `${m.active} of ${m.experts}`],
        ]
      : []),
    ['Vocabulary', total(m.vocab)],
  ]
  return `<p class="eyebrow">${m.maker}${m.year ? ' · ' + m.year : ''}</p>
    <h2>${m.name}</h2><p>${m.description}</p>
    <dl class="facts">${rows.map(([key, val]) => `<div><dt>${key}</dt><dd>${val}</dd></div>`).join('')}</dl>
    ${
      m.kimi
        ? `<h3>About ${short(activeSize(m))} active per token</h3><p>Moonshot reports this rounded figure. The selected and shared text paths total ${short(c.active - m.width * m.vocab, 2)} without the input table, or ${short(c.active, 2)} including it. Only one input row is read for the new token.${m.kimi.hybrid ? ' The image encoder stays idle for text.' : ''}</p>`
        : m.experts > 1
          ? `<h3>${short(c.active)} active per token</h3>
      <p>About ${((100 * c.active) / c.total).toFixed(1)}% of the model is active for a single token. A router selects ${m.active} of ${m.experts} experts in each block. This conventional estimate includes every shared parameter, including the entire input table. The input lookup uses only the requested rows.</p>`
          : ''
    }
    <h3>How much work goes into “Hi!”?</h3>
    ${m.kimi ? `<p>We count ${full(helloWork(m))} individual products in text projections, including the shared and selected experts. The estimate excludes vision, cache operations, token comparisons, convolutions and recurrent updates.</p>` : `<p>For this one-token greeting and two-token reply, the illustrated architecture uses ${full(helloWork(m))} multiplications in its matrix operations. That counts the attention projections, scores and weighted values, feedforward layers, any router and selected experts, and the vocabulary scores.</p>`}
    <p>We count one pass for “hello” and one for “Hi”, reusing earlier context. This is an arithmetic count for the pictured layout. It excludes operations such as normalization, activations and sampling. A real chat may also include instructions, formatting and a longer history.</p>
    <h3>Reading this map</h3>
    <p>${
      m.data === 'live'
        ? 'This small model runs in the browser. The numbers at the deepest level are its actual parameters.'
        : (m.data === 'illustrated'
            ? 'The dimensions follow the published architecture. '
            : 'The dimensions are hypothetical. ') +
          'Scalar values are generated from stable addresses. Routes, signals and predictions are illustrations. No trained checkpoint is loaded.'
    }</p>
    <p>${m.data === 'live' ? 'In Starfield, the 24 stars in each block brighten with the size of the feedforward activations for the last token on the current visit.' : m.experts > 1 ? 'In Starfield, a routed star represents ' + (m.experts > 64 ? 'a group of ' + m.experts / 64 + ' experts. It lights up if any one of them runs. Zoom in to see the individual routes.' : 'one expert. Watch which ones the router chooses for each token.') : 'In Starfield each block contains a sample of features. Their brightness illustrates activity for one token.'}</p>
    <p>Sheets show successive stages. Spacing favors readability. Dots and strands stand for groups until you reach individual numbers. The zoom factor measures horizontal magnification relative to the whole map. Once a sheet faces you, the frame count includes each parameter whose center lies inside the canvas, even behind the controls.</p>
    ${m.sources.length ? `<h3>Sources</h3>${m.sources.map(([title, url]) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${title} ${icon('link')}</a>`).join('')}` : ''}`
}

export function helpContent() {
  return `<p class="eyebrow">Neural Atlas</p><h2>Find one weight</h2>
    <p>Every sheet is a stage in a language model. Start at the glowing input and follow the network to the right. Click a sheet to look inside.</p>
    <h3>Explore at your pace</h3>
    <dl class="facts">
    <div><dt>Zoom at the pointer</dt><dd>Scroll or pinch</dd></div>
    <div><dt>Pan the network</dt><dd>Drag or arrows</dd></div>
    <div><dt>Zoom in or out</dt><dd>+ / −</dd></div>
    <div><dt>Jump or slide between scales</dt><dd>Bottom ruler</dd></div>
    <div><dt>Return to the model</dt><dd>0</dd></div>
    <div><dt>Toggle Starfield</dt><dd>S</dd></div>
    <div><dt>Rotate the whole model in 3D</dt><dd>R, then drag</dd></div>
    <div><dt>Pan while rotating</dt><dd>Shift + drag</dd></div>
    <div><dt>Compare model sizes</dt><dd>C</dd></div>
    <div><dt>Auto zoom in or back out</dt><dd>Z</dd></div>
    <div><dt>Presentation mode</dt><dd>P</dd></div>
    <div><dt>Pause or resume</dt><dd>Space</dd></div>
    <div><dt>Full screen</dt><dd>F</dd></div>
    <div><dt>Leave a tour or close</dt><dd>Esc</dd></div>
    </dl>
    <p>In 3D, drag or use the arrow keys to look around. Choose Spin to let the camera orbit. Click a stage to go inside. It turns to face you as you zoom.</p>
    <p>Press P during playback for an uninterrupted loop. Space pauses the signal. A training replay repeats the same update. Press P again or tap to bring the controls back.</p>
    <h3>What am I seeing?</h3>
    <p>Parameters are the numbers the model learns. During inference they stay fixed as the moving signal changes. During training the model adjusts them to reduce errors.</p>
    <p>In Starfield, sparks follow a sample of the connections. Mint traces a token through the model. Pink travels backward during training, then gold marks the update. In a mixture of experts, dim paths lead to experts the token skips.</p>
    <p>A head is one way to gather context. A matrix is a table of numbers. Zoom into one row to see how a single neuron combines its inputs.</p>
    <h3>Where am I?</h3>
    <p>The color of each sheet follows you into the block. In Atlas 10T, <code>47:04:E:83:227</code> means block 47, expert 4, Expand, neuron 83, weight 227. Tap any segment to go back to it. The link icon copies a shortcut to this location. Edits to Pocket GPT stay in your tab.</p>
    <p>The strip above a block splits its parameters between attention and the feedforward network. The panels below give both sides room. Tap the two colored squares to compare their actual sizes by area.</p>
    <p>At the deepest scale, mint means positive and coral means negative. Select Pocket GPT to try changing one real weight and see how the prediction shifts.</p>
    <h3>Credits and licenses</h3>
    <p>Neural Atlas by TedYav. Inter by the Inter Project Authors and IBM Plex Mono by IBM are bundled via Fontsource. The drawing code adapts Chris Wellons’s public-domain <code>lowbias32</code> routine. Model sources are in each model’s info panel.</p>`
}

export function readout(lens: Lens, { signal = 0, value, output }: import('./experiment.ts').Reading) {
  const { model } = lens
  const r = lens.path.at(-1)!
  const t = r.tensor!
  const bias = t.bias && r.index === t.cols - 1
  const scalar = `<strong class="value ${value < 0 ? 'minus' : ''}">${signed(value, 6)}</strong>`
  let text: string
  if (bias) text = `<span>Add this bias after summing the products.</span>${scalar}`
  else if (isEmbedding(t.kind) || isNorm(t.kind) || t.kind === 'vector') {
    text = `<span>${isNorm(t.kind) ? 'Normalization parameter' : t.kind === 'vector' ? 'Control value' : 'Embedding entry'}</span>${scalar}`
  } else {
    text = `<span class="term"><small>Input</small>${signed(signal, 4)}</span><span>×</span>
      <span class="term"><small>Weight</small>${scalar}</span><span>=</span><span class="term"><small>Contribution</small>${signed(signal * value, 6)}</span>`
  }
  const sum =
    output === undefined
      ? ''
      : `<div class="address">Full row sum${t.bias ? ' with bias' : ''} · ${signed(output, 6)}</div>`
  return `<div class="equation">${text}</div>${sum}
    <div class="address">${dataName(model)} · Parameter ${full(r.start + 1)} of ${full(counts(model).total)}</div>
    <button class="try-weight">${icon('sliders')}${model.data === 'live' ? 'Try changing this weight' : 'Try a real weight in Pocket GPT'}</button>`
}
