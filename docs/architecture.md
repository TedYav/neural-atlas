# How the atlas works

## A token’s trip

A token is a piece of text. The embedding table gives each token a list of numbers. The position of a token matters too. GPT-2 adds a learned position vector, while the illustrated Mixtral and Llama layouts use rotary positions in attention.

Each transformer block has two main jobs.

* **Self-attention** mixes in context. In a causal model a token can draw on itself and earlier tokens. Heads do that work in parallel. Each query is compared with keys, and a softmax converts the scaled scores to shares. The resulting weighted sum of values passes information to the next stage. The arcs show one head’s shares for the last token.
* **The feedforward network** transforms each token separately. A dense block uses one network. In a mixture of experts, a router chooses several networks and combines their answers. Each part of a block adds its update to the signal it received. This is the residual path.

A final normalization and a linear map produce scores for the next token. Softmax gives a probability distribution. Inference starts by choosing the highest probability. **Sample from top 3** instead draws proportionally to the three largest probabilities. A replay retains the choices within that run.

The next token travels through the network again. The KV cache holds keys and values for earlier positions, one set per block visit. The pale strips below the sheets show saved context. The current token adds the bright strip. Weights persist across prompts, while the cache belongs to a particular sequence.

Kimi K2 keeps a compressed record of past tokens. Kimi K3.1 Pro mixes two kinds of memory. Its gold blocks update a running state in place with Kimi Delta Attention (KDA). Its gated DeepSeek Sparse Attention (DSA) blocks index saved positions and select up to 2,048 to read. In the inference view, watch a second token add a slot to each sparse cache while the gold states change in place.

## Layouts and sources

The [model registry](../src/models.ts) computes the counts from the dimensions, including the [rotary decoder catalog](../src/catalog.ts). These are parameter counts for the represented layouts. They exclude checkpoints’ auxiliary buffers, inference caches, optimizer state and quantization metadata.

* **Stories 260K and Stories 15M** use Andrej Karpathy’s [llama2.c models](https://github.com/karpathy/llama2.c#models) trained on TinyStories. The [TinyLlamas files](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add) give the dimensions directly. The seven integers of the binary header are width, feedforward width, blocks, query heads, key/value heads, signed vocabulary size and context length. They read `64, 172, 5, 8, 4, 512, 512` and `288, 768, 6, 6, 6, 32000, 256`. Positive vocabulary sizes indicate shared tables. Removing the 28-byte header and the rotary frequency arrays leaves 260,032 and 15,191,712 float32 values.
* **TinyStories 2M** follows shibatch’s [tinygpt1m configuration](https://huggingface.co/shibatch/tinygpt1m/blob/35183741eec9273e191b1f3b333c6ce3655e4b58/hf/config.json). Summing the shapes in the safetensors header gives 1,961,622 parameters. It has the same number of blocks as Pocket GPT but nearly 660 times the weights.
* **GPT-2 Small** follows [OpenAI’s original implementation](https://github.com/openai/gpt-2/blob/master/src/model.py) and [the 124M model configuration](https://huggingface.co/openai-community/gpt2/blob/main/config.json). The output layer reads the same token table as the input. The two paths lead to the same global parameter numbers.
* **SmolLM2 360M and TinyLlama 1.1B** follow the published [Hugging Face](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/config.json) and [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/blob/59f6f375b26bde864a6ca194a9a3044570490064/config.json) configurations. The former ties the token tables. The latter keeps two independent copies.
* **Llama 3.2 3B, Llama 3.1 8B and Llama 3.1 70B** use the dimensions in Red Hat’s [3B](https://huggingface.co/RedHatAI/Llama-3.2-3B-Instruct-FP8/blob/f94118b8f9f26f1aff06b488468d33fa4c486475/config.json), [8B](https://huggingface.co/RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8/blob/5bbe28ab517619a8766527ab71c5df1f6f162f1d/config.json) and [70B](https://huggingface.co/RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8/blob/8bde01a8b2d1da0dbcb3ba298efc5387fead8d57/config.json) conversions. We checked the totals against Meta’s original [3B](https://huggingface.co/meta-llama/Llama-3.2-3B), [8B](https://huggingface.co/meta-llama/Llama-3.1-8B) and [70B](https://huggingface.co/meta-llama/Llama-3.1-70B) tensor counts. Only the 3B shares the input and output weights.
* **Mistral Small 24B** uses [Mistral’s 2501 base configuration](https://huggingface.co/mistralai/Mistral-Small-24B-Base-2501/blob/b0a2e4ed093c26997495ae625528f81ea04b749f/config.json). Each of the 32 heads has 128 channels. The output projection maps 4,096 channels back to 5,120.
* **Mixtral 8×7B** follows [the Mixtral paper](https://arxiv.org/abs/2401.04088) and [Mistral’s configuration](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json). Eight key/value groups serve 32 queries. Each token uses two of eight feedforward experts per block.
* **Mixtral 8×22B** follows [Mistral’s configuration](https://huggingface.co/mistralai/Mixtral-8x22B-v0.1/blob/e1cd34ff1747406fb2277635ed25242803009bc2/config.json). It keeps the two-of-eight routing policy over 56 blocks. The [count tests](../tests/models.test.ts) compare stored weights with the published totals for both Mixtrals and the other models.
* **Llama 3.1 405B** follows [Meta’s architecture table](https://arxiv.org/abs/2407.21783) and [the 405B configuration published with Red Hat’s FP8 conversion](https://huggingface.co/RedHatAI/Meta-Llama-3.1-405B-Instruct-FP8/blob/main/config.json). The count uses 128,256 vocabulary rows, independent input and output tables, 128 query heads and eight key/value groups.
* **Kimi K2** follows Moonshot AI’s [model card](https://huggingface.co/moonshotai/Kimi-K2-Instruct) and [configuration](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/config.json). It uses 64 heads of multi-head latent attention. A dense block comes first. In each of the next 60 blocks the router chooses eight of 384 experts. One more expert always runs.
* **Kimi K3.1 Pro** follows Moonshot AI’s [model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) and [configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/config.json). All 93 text blocks use 96 heads. Every fourth block and the final block use gated DSA. The other 69 use KDA. The first block is dense. Later blocks select 16 of 896 routed experts and use both shared experts. The [image input](https://tedyav.github.io/neural-atlas/#kimi-k31/IN:IMG) contains the 27-block MoonViT-V2 encoder and the projection into the text model.
* **Atlas 10T** is a scale experiment. It has 96 blocks of width 16,384, 64 experts per block, 32,768 hidden features per expert, and two experts selected per token. It makes no claim about an undisclosed model.
* **Pocket GPT** is a small original decoder. It uses affine LayerNorm, causal multi-head attention, a GELU feedforward network, learned positions, and a shared embedding/output table. See [the implementation](../src/pocket.ts) and the [original attention paper](https://arxiv.org/abs/1706.03762).

## Counting without allocating the weights

For the non-Kimi layouts, let `d` be model width, `f` feedforward width, `H` query heads and `K` groups of keys and values. Head width `a` defaults to `d/H`. Mistral Small 24B specifies its own value. Let `b` be 1 for the two GPT-style layouts with biases, otherwise 0.

| Component | Trainable numbers |
| --- | ---: |
| Embeddings | `(vocabulary + learned positions) × d` |
| One normalization | `(1 + b) × d` |
| Query, key, value and output projections | `(d + b) × 2a(H + K)` |
| One GPT-style feedforward network | `(d + 1) × f + (f + 1) × d` |
| One gated feedforward network | `3df` |
| Router, when present | `d × number of experts` |
| Independent output table, when present | `vocabulary × d` |

A block has two normalizations, attention, an optional router and all its feedforward networks. Add the embeddings, one final normalization and any independent output table. The active-size estimate subtracts unused experts. By convention it includes all shared parameters, even though an input lookup reads only selected rows. Mixtral 8×7B activates about 12.88B of 46.70B parameters. Mixtral 8×22B activates 39.15B of 140.62B. Atlas 10T activates about 368.30B of 9.95T.

### Counting Kimi

[The Kimi dimensions](../src/kimi.ts) include separate projections for compressed features, gates, the sparse index, residual connections and the vision path. To check them, we used Moonshot’s [K2 tensor index](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/model.safetensors.index.json) and [K3.1 Pro tensor index](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/model.safetensors.index.json) to locate a sample of each distinct block type and the input and output tensors. Only JSON metadata and the tensor headers were needed. The [count checks](../tests/kimi.test.ts) use the sum of the logical shapes, counting two values per byte in packed four-bit weights and excluding storage scales and rotary frequency buffers.

| Part | Kimi K2 | Kimi K3.1 Pro |
| --- | ---: | ---: |
| Token table | 1,174,405,120 | 1,174,405,120 |
| Dense first block | 497,500,160 | 1,170,446,592 |
| Later blocks | 60 × 17,059,365,248 | 68 × 30,228,720,256 plus 24 × 30,024,614,528 |
| Final stage | 1,174,412,288 | 1,174,426,624 |
| Vision encoder plus bridge | — | 401,214,464 plus 46,144,512 |
| **Total** | **1,026,408,232,448** | **2,780,110,363,392** |

In K3.1 Pro a routed expert uses a compressed input of width 3,584. Its three matrices hold `3 × 3,584 × 3,072 = 33,030,144` numbers. A shared expert uses the full width of 7,168 and holds twice as many.

As a cross-check, every block in each index has the same tensor names as its example of that type. Repeating the stored byte counts for those examples and adding the remaining tensors reproduces the indexes’ total sizes exactly. The files hold 1,029,173,256,720 bytes of tensor data for Kimi K2 and 1,561,217,377,280 for Kimi K3.1 Pro, excluding file headers. Quantization changes storage size without changing the number of logical weights.

The overview shows Moonshot’s published active sizes of 32B and 104B. Including the entire input table, the selected and shared text paths sum to 32,861,500,928 and 105,542,546,176 respectively. Excluding that table gives about 31.69B and 104.37B, consistent with the published figures after rounding. The image encoder and bridge stay idle during the text example.

## What does “Hi!” cost?

The tour assumes a one-token prompt, a two-token reply and cached context. Processing “hello” predicts “Hi”. Processing “Hi” predicts “!”. The example ends there. No extra decoding pass is needed to display the last token.

In GPT-2 Small, `d = 768` and `f = 3,072`. For one new position with `s` available tokens, including itself, each of the 12 blocks uses `4d² + 2df + 2ds` scalar multiplications in its projections, feedforward matrices, query/key comparisons and weighted value sums. The vocabulary projection adds `50,257d`.

Using `s = 1` and `s = 2` gives **247,119,360 multiplications**. This counts individual products in matrix operations. It excludes additions, nonlinear functions, normalization, sampling, the rest of a real chat prompt and implementation-specific overhead. It is neither a timing estimate nor a hardware instruction count.

For Kimi we count just the text projections, including the selected experts, shared experts, router and vocabulary scores. This leaves out recurrent updates, short convolutions, attention comparisons, cache operations, sparse selection and vision. The tour visits latent attention in K2 block 31 and gated DSA in K3.1 Pro block 48. Both use 512 compressed inputs for the value projection.

## Geometry and scale

[The atlas](../src/atlas.ts) gives each block a contiguous range of integer addresses. Within a linear matrix one row corresponds to one output unit. Its incoming weights are consecutive, with any bias at the end. A row in an embedding table corresponds to a token or learned position. Display labels count from one. The packing order is internal to this visualization.

The [address](../src/location.ts) `47:04:E:83:227` in Atlas 10T leads to the 227th weight of neuron 83 in expert 4’s Expand matrix in block 47. Short labels on neighboring tiles share the prefix above the map. Select any part of that address to zoom back out. A link stores a model ID, a path and optional display settings in the URL fragment. For example, [`#giant/47:04?view=starfield&orbit=31,-6`](https://tedyav.github.io/neural-atlas/#giant/47:04?view=starfield&orbit=31,-6) opens that expert as stars and remembers the horizontal and vertical angles in whole degrees for the return trip. A spinning view shares `orbit=spin` and starts still on devices that request reduced motion. The link excludes edits to Pocket GPT, prompts, playback time and predictions.

| Example segment | Meaning |
| --- | --- |
| `IN`, `OUT`, `47` | Input, output or block 47 |
| `A`, `F` | Entire attention or feedforward panel. Deeper addresses omit this segment. |
| `04`, `S02`, `H004`, `KV04` | Routed expert, shared expert, head or shared key/value pair |
| `E`, `G`, `C` | Expand (up projection), gate or contract (down projection) |
| `Q`, `K`, `V` | Query, key or value projection |
| `83:227`, `83:b` | Row 83 and input weight 227, or that row’s bias |

At low magnification the drawing samples structure. All three styles use the same block coordinates. In constellation view, sparse blocks have up to 64 clusters. Nearby experts share a cluster in larger banks. Other clusters illustrate groups of features. Lines show flow schematically. A sheet’s color marks its position in the model. Local colors distinguish matrix roles. At the deepest level mint and coral encode positive and negative signs.

The thin strip above the block panels splits its exact count by width. Each panel includes its own input normalization. The panels below expand to equal widths for navigation. A separate [area comparison](../src/parts.ts) draws squares with side lengths proportional to the square root of parameter count. Where several heads share keys and values, the head square covers just one query projection. In Atlas 10T an expert has 1,610,612,736 parameters and one query has 2,097,152. The expert square is about 27.7 times wider and 768 times larger by area.

Each sheet turns toward the camera as you zoom. The magnification is the ratio of horizontal layer spacing in the unrotated map to its fit-to-screen value. Turning the model does not change that scale. Each model fits independently. The ruler has named stops, with logarithmic interpolation between them. The exact zoom needed to frame one weight varies with the viewport and the matrix.

The renderer creates only visible rows and cells. A deterministic integer mixer uses both halves of the address to generate a scalar for the illustrated models. When a sheet is face-on, [the frame counter](../src/scope.ts) counts scalar centers inside the viewport, including positions behind controls. It aggregates whole interior rows and checks clipped boundaries. The selected component can have fewer weights than the frame, which may include neighbors.

### What a star means

The [Starfield renderer](../src/draw/starfield.ts) places groups in a twisting volume. Their positions stay fixed between tokens. The curves sample how information moves between blocks. A line between two expert stars represents a possible route through successive blocks. The real model combines expert outputs before sending the result onward.

* In **Pocket GPT**, each block has 24 stars, one per feedforward feature. During playback their light follows the magnitude of the actual activation after GELU on this visit to the block. Select one to reach the corresponding row of the Expand matrix. Its weighted sum is the input to GELU.
* In the **Mixtrals** and **Atlas 10T**, each sparse block has one star per expert. The illustrated router and the scene use the same choices. During playback the token travels only through selected stars.
* In **Kimi K2** and **Kimi K3.1 Pro**, each of 64 routed stars groups six or fourteen experts, respectively. A group lights up if any member runs. Shared experts have separate stars. Click a group to open the expert bank, or the particular active expert if there is just one. Zoom into the bank to see the individual experts.
* Elsewhere, stars illustrate groups of features. Only Pocket GPT computes activations from a trained network. Decorative lights, apparent distance and star size carry no parameter counts.

Mint moves forward during playback, pink moves backward and gold marks a training update. The signs of individual weights still use mint and coral. In the block view, the [interior drawing](../src/draw/wiring.ts) follows the same address geometry as the other styles. The small spiral clouds resolve into neurons as they come into view. In a neuron, the sampled branches end on actual input cells.

### Looking around

The [3D view](../src/orbit.ts) uses an orthographic camera. Stars have depth as well as horizontal and vertical coordinates. The renderer rotates all three coordinates, including the corners of the crystal sheets, and draws the sheets from back to front. Looking directly through the stack reduces the brightness of overlapping paths.

To go inside, pick a projected star or sheet. As you zoom in, the camera aligns with the map by 2.5×. Only then does the detailed drawing appear. The inverse map that identifies one weight and the count of parameter centers are the same across styles.

Presentation mode hides the controls. In Explore it follows a slow dive and return, or keeps orbiting if Spin is on. During inference and training it replays the same experiment. The replay reuses the chosen tokens and saved weight snapshots, so it never trains an extra step.

### Comparing every model on one scale

In the separate [size comparison](../src/compare.ts), a model with `N` parameters has radius `R × √(N / C)`, where `R` is the radius of the fixed circular ruler and `C` is the current readout. This makes the area of a whole disc proportional to its parameter count. The circles share a center so their sizes can be compared. They represent separate models. The stars are decorative, and the fine dashed circles mark factors of ten in area.

The reading-time comparison assumes one second per parameter without a break, with 365.25 days per year. This is a human-scale analogy. It says nothing about inference speed.

## The small model

Pocket GPT trains in the browser for 540 Adam steps on nine short completions, predicting both the first answer token and punctuation. It is a demonstration of memorization. The training examples also serve as prompts. There is no held-out accuracy claim.

The decoder retains keys and values when appending a new token. Increasing **Shared blocks** makes one to four visits to the same two blocks. Each visit has its own cache. Shared weights receive the sum of their gradient contributions. Extra visits can make the prediction worse because the initial training used one pass.

During **Training**, a reverse pass differentiates cross-entropy through the entire prefix. The interactive update uses gradient descent with a step size that backs off if necessary. Playback interpolates two snapshots for visibility. Finishing a live step applies it once. Scrubbing previews the snapshots, and replaying the same step does not train twice. **Train another step** starts from the new weights. **Change one real weight** runs on a separate copy that disappears when the dialog closes.

The large models use sample prompts, illustrative token boundaries, scores, routes and gradients. These do not predict what a particular checkpoint would say. The simulated update is a one-step preview. Only Pocket GPT computes its activations, next-token probabilities and gradients from a trained parameter array.
