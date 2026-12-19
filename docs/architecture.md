# How the atlas works

## A token’s trip

A token is a piece of text. The embedding table gives each token a list of numbers. The position of a token matters too. GPT-2 adds a learned position vector, while the illustrated Mixtral and Llama layouts use rotary positions in attention.

Each transformer block has two main jobs.

* **Self-attention** mixes in context. In a causal model a token can draw on itself and earlier tokens. Heads do that work in parallel. Each query is compared with keys, and a softmax converts the scaled scores to shares. The resulting weighted sum of values passes information to the next stage. The arcs show one head’s shares for the last token.
* **The feedforward network** transforms each token separately. A dense block uses one network. In a mixture of experts, a router chooses several networks and combines their answers. Each part of a block adds its update to the signal it received. This is the residual path.

A final normalization and a linear map produce scores for the next token. Softmax gives a probability distribution. Inference starts by choosing the highest probability. **Sample from top 3** instead draws proportionally to the three largest probabilities. A replay retains the choices within that run.

The next token travels through the network again. The KV cache holds keys and values for earlier positions, one set per block visit. The pale strips below the sheets show saved context. The current token adds the bright strip. Weights persist across prompts, while the cache belongs to a particular sequence.

## Layouts and sources

The [model definitions](../src/models.ts) are the source of dimensions and counts in the app. These are parameter counts for the represented layouts. They exclude checkpoints’ auxiliary buffers, inference caches, optimizer state and quantization metadata.

* **GPT-2 Small** follows [OpenAI’s original implementation](https://github.com/openai/gpt-2/blob/master/src/model.py) and [the 124M model configuration](https://huggingface.co/openai-community/gpt2/blob/main/config.json). The output layer reads the same token table as the input. Both views lead to the same scalar addresses.
* **Mixtral 8×7B** follows [the Mixtral paper](https://arxiv.org/abs/2401.04088) and [Mistral’s configuration](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json). Eight key/value groups serve 32 queries. Each token uses two of eight feedforward experts per block.
* **Llama 3.1 405B** follows [Meta’s architecture table](https://arxiv.org/abs/2407.21783) and [the 405B configuration published with Red Hat’s FP8 conversion](https://huggingface.co/RedHatAI/Meta-Llama-3.1-405B-Instruct-FP8/blob/main/config.json). The count uses 128,256 vocabulary rows, independent input and output tables, 128 query heads and eight key/value groups.
* **Atlas 10T** is a scale experiment. It has 96 blocks of width 16,384, 64 experts per block, 32,768 hidden features per expert, and two experts selected per token. It makes no claim about an undisclosed model.
* **Pocket GPT** is a small original decoder. It uses affine LayerNorm, causal multi-head attention, a GELU feedforward network, learned positions, and a shared embedding/output table. See [the implementation](../src/pocket.ts) and the [original attention paper](https://arxiv.org/abs/1706.03762).

## Counting without allocating the weights

Let `d` be model width, `f` feedforward width, `H` query heads and `K` groups of keys and values. Each head has width `d/H`. Let `b` be 1 for the two GPT-style layouts with biases, otherwise 0.

| Component | Trainable numbers |
| --- | ---: |
| Embeddings | `(vocabulary + learned positions) × d` |
| One normalization | `(1 + b) × d` |
| Query, key, value and output projections | `(d + b) × (2d + 2Kd/H)` |
| One GPT-style feedforward network | `(d + 1) × f + (f + 1) × d` |
| One gated feedforward network | `3df` |
| Router, when present | `d × number of experts` |
| Independent output table, when present | `vocabulary × d` |

A block has two normalizations, attention, an optional router and all its feedforward networks. Add the embeddings, one final normalization and any independent output table. The active-size estimate subtracts unused experts. By convention it includes all shared parameters, even though an input lookup reads only selected rows. Mixtral activates about 12.88B of 46.70B parameters. Atlas 10T activates about 368.30B of 9.95T.

## What does “Hi!” cost?

The tour assumes a one-token prompt, a two-token reply and cached context. Processing “hello” predicts “Hi”. Processing “Hi” predicts “!”. The example ends there. No extra decoding pass is needed to display the last token.

In GPT-2 Small, `d = 768` and `f = 3,072`. For one new position with `s` available tokens, including itself, each of the 12 blocks uses `4d² + 2df + 2ds` scalar multiplications in its projections, feedforward matrices, query/key comparisons and weighted value sums. The vocabulary projection adds `50,257d`.

Using `s = 1` and `s = 2` gives **247,119,360 multiplications**. This counts individual products in matrix operations. It excludes additions, nonlinear functions, normalization, sampling, the rest of a real chat prompt and implementation-specific overhead. It is neither a timing estimate nor a hardware instruction count.

## Geometry and scale

[The atlas](../src/atlas.ts) gives each block a contiguous range of integer addresses. Within a linear matrix one row corresponds to one output unit. Its incoming weights are consecutive, with any bias at the end. A row in an embedding table corresponds to a token or learned position. Display labels count from one. The packing order is internal to this visualization.

At low magnification the drawing samples structure. The two overview styles use the same block coordinates. In constellation view, sparse blocks have one cluster per expert. Other clusters illustrate groups of features. Lines show flow schematically. Neither screen area nor the number of specks represents a literal parameter count.

Each sheet turns toward the camera as you zoom. The magnification is the ratio of horizontal layer spacing to its fit-to-screen value. Each model fits independently. The ruler has named stops, with logarithmic interpolation between them. The exact zoom needed to frame one weight varies with the viewport and the matrix.

The renderer creates only visible rows and cells. A deterministic integer mixer uses both halves of the address to generate a scalar for the illustrated models. When a sheet is face-on, [the frame counter](../src/scope.ts) counts scalar centers inside the viewport, including positions behind controls. It aggregates whole interior rows and checks clipped boundaries. The selected component can have fewer weights than the frame, which may include neighbors.

### Comparing every model on one scale

In the separate [size comparison](../src/compare.ts), a model with `N` parameters has radius `R × √(N / C)`, where `R` is the radius of the fixed circular ruler and `C` is the current readout. This makes the area of a whole disc proportional to its parameter count. The circles share a center so their sizes can be compared. They represent separate models. The stars are decorative, and the fine dashed circles mark factors of ten in area.

The reading-time comparison assumes one second per parameter without a break, with 365.25 days per year. This is a human-scale analogy. It says nothing about inference speed.

## The small model

Pocket GPT trains in the browser for 540 Adam steps on nine short completions, predicting both the first answer token and punctuation. It is a demonstration of memorization. The training examples also serve as prompts. There is no held-out accuracy claim.

The decoder retains keys and values when appending a new token. Increasing **Shared blocks** makes one to four visits to the same two blocks. Each visit has its own cache. Shared weights receive the sum of their gradient contributions. Extra visits can make the prediction worse because the initial training used one pass.

During **Training**, a reverse pass differentiates cross-entropy through the entire prefix. The interactive update uses gradient descent with a step size that backs off if necessary. Playback interpolates two snapshots for visibility. Finishing a live step applies it once. Scrubbing previews the snapshots, and replaying the same step does not train twice. **Train another step** starts from the new weights. **Change one real weight** runs on a separate copy that disappears when the dialog closes.

The large models use sample prompts, illustrative token boundaries, scores, routes and gradients. These do not predict what a particular checkpoint would say. The simulated update is a one-step preview. Only Pocket GPT computes its activations, next-token probabilities and gradients from a trained parameter array.
