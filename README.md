# Neural Atlas

Follow a word through a transformer, from a whole model down to one multiplication.

[Explore Neural Atlas](https://tedyav.github.io/neural-atlas/) · [Watch the 3D Starfield](https://tedyav.github.io/neural-atlas/#gpt2?view=starfield&orbit=spin)

![Twelve luminous transformer blocks between the input and output of GPT-2 Small](docs/overview.jpg)

## Take a look

Open the built `dist/index.html` directly in a browser. It’s a self-contained file with its fonts and code inside. A fresh checkout needs the build step below.

**Start with “What happens when I say hello?”** The one-minute tour follows a token into an attention head, finds a single weight, and pulls back to see how much work goes into “Hi!”.

Click the **parameter count** or press **C** to compare the models at the same scale. Press **Pull back from one** to watch a single number shrink as nearly ten trillion come into frame.

Then try three small experiments.

1. **Find the scale.** [Start at weight `47:04:E:83:227`](https://tedyav.github.io/neural-atlas/#giant/47:04:E:83:227) in Atlas 10T. Click **Zoom out**. Follow the gold marker as one number disappears into a neuron, a matrix, an expert and a block.
2. **Follow a word.** Choose **Mixtral 8×7B** and **Inference**. Look for two lit experts in each block. When the next token enters, the route changes and the previous token’s keys and values remain available.
3. **Change the answer.** Choose **Pocket GPT** and **Change one real weight**. Drag left until “The sky is blue” turns into “The sky is black”. Close the experiment to restore the original number. In **Training**, watch a real gradient step change the weights and the loss.

### Watch the stars light up

[Open Mixtral in 3D](https://tedyav.github.io/neural-atlas/#mixtral?view=starfield&orbit=23,-2) and choose **Inference**. Each block has eight expert stars. Watch the mint signal travel through just two, then pause and click one to see the weights inside. In [Pocket GPT](https://tedyav.github.io/neural-atlas/#pocket?view=starfield), each of the 24 stars per block leads to a real neuron.

[![A pink pulse travels backward through the stars of GPT-2 Small during an illustrated training pass](docs/starfield.jpg)](https://tedyav.github.io/neural-atlas/#gpt2?view=starfield&orbit=28,-4)

For an ambient loop, open [GPT-2 Small](https://tedyav.github.io/neural-atlas/#gpt2?view=starfield&orbit=-35,16), choose **Training**, switch off **Follow update** and start **Spin**. Set speed to **0.5×** to see exactly one orbit per training pass. Press **P** or choose **Display → Presentation mode**. Watch pink travel backward, then gold light up the weights that change. Tap to get the controls back.

### Read a block

Open [block 47 in Atlas 10T](https://tedyav.github.io/neural-atlas/#giant/47). Its attention and expert panels get equal space so you can explore both. The thin strip above them shows their share of the block’s parameters. The mixture of experts holds **99.45%**. Tap the colored squares below to compare areas. A single expert has **768 times** as many parameters as the query projection of one head.

The address above the map tells you where you are. In `47:04:E:83:227`, the parts mean block 47, expert 4, Expand, neuron 83 and input weight 227. Try [the same local weight in block 48](https://tedyav.github.io/neural-atlas/#giant/48:04:E:83:227). The local index stays the same. The stored number and its position in the model change.

## Controls

| Action | How |
| --- | --- |
| Zoom at a point | Wheel or pinch |
| Pan | Drag or arrow keys |
| Toggle Starfield | **Starfield** or `S` at any zoom |
| Rotate the whole model | **3D** or `R`, then drag or use the arrow keys. Shift-drag pans |
| Orbit hands-free | **Spin**. Drag to take over |
| Inspect a part | Click or tap it |
| Compare the areas of all 17 models | Click the parameter count or press `C` |
| Compare parts of a block | Tap the two colored squares below it |
| Return to a parent | Tap a segment of the address |
| Share a view | Tap the link icon by the model name or address |
| Change scale | Drag the ruler, click its labels, or use `+` and `−` |
| Cinematic zoom | **Auto zoom** or `Z`. From a weight, the trip goes outward |
| Fit the whole model | `0` or Home |
| Follow a token or update | Enable the camera in the playback strip |
| Control time | Space, the scrubber, the speed selector, or left and right arrows during playback |
| Present a slow zoom, a spin or the current replay | `P` or **Display → Presentation mode** |
| Change the look | **Display** has three network styles and three palettes |
| Full screen, help, exit | `F`, `?`, Escape |

## What’s real?

| Model | Blocks | Unique parameters | Data |
| --- | ---: | ---: | --- |
| Pocket GPT | 2 | 2,976 | A transformer trained and run in this tab |
| [Stories 260K](https://tedyav.github.io/neural-atlas/#stories-260k) | 5 | 260,032 | Published shape, paired queries and a 512-token vocabulary |
| [TinyStories 2M](https://tedyav.github.io/neural-atlas/#stories-2m) | 2 | 1,961,622 | Published shape, nine heads in three groups |
| [Stories 15M](https://tedyav.github.io/neural-atlas/#stories-15m) | 6 | 15,191,712 | Published shape, shared token table |
| GPT-2 Small | 12 | 124,439,808 | Published shape, illustrated values and activity |
| [SmolLM2 360M](https://tedyav.github.io/neural-atlas/#smollm2) | 32 | 361,821,120 | Published shape, 15 heads in five groups |
| [TinyLlama 1.1B](https://tedyav.github.io/neural-atlas/#tinyllama) | 22 | 1,100,048,384 | Published shape, four key/value groups |
| [Llama 3.2 3B](https://tedyav.github.io/neural-atlas/#llama-3b) | 28 | 3,212,749,824 | Published shape, shared token table |
| [Llama 3.1 8B](https://tedyav.github.io/neural-atlas/#llama-8b) | 32 | 8,030,261,248 | Published shape, eight key/value groups |
| [Mistral Small 24B](https://tedyav.github.io/neural-atlas/#mistral-24b) | 40 | 23,572,403,200 | Published shape, attention narrows to 4,096 features |
| Mixtral 8×7B | 32 | 46,702,792,704 | Published shape, illustrated two-of-eight routing |
| [Llama 3.1 70B](https://tedyav.github.io/neural-atlas/#llama-70b) | 80 | 70,553,706,496 | Published shape, 64 heads in eight groups |
| [Mixtral 8×22B](https://tedyav.github.io/neural-atlas/#mixtral-22b) | 56 | 140,620,634,112 | Published shape, illustrated two-of-eight routing |
| Llama 3.1 405B | 126 | 405,853,388,800 | Published shape, illustrated values and activity |
| [Kimi K2](https://tedyav.github.io/neural-atlas/#kimi-k2) | 61 | 1,026,408,232,448 | Published shape, eight routed experts plus one shared in each sparse block |
| [Kimi K3.1 Pro](https://tedyav.github.io/neural-atlas/#kimi-k31) | 93 | 2,780,110,363,392 | Published shape, 16 routed experts plus two shared in each sparse block, vision encoder included |
| Atlas 10T | 96 | 9,954,672,001,024 | Invented two-of-64 mixture of experts |

Every model except Pocket GPT uses deterministic weights generated from its addresses. The atlas never downloads a checkpoint. “Hi!” is a scripted example. Pocket GPT uses a 24-token vocabulary and nine short training examples. It runs locally and keeps changes in memory until reset or reload.

For a close look at two ways of remembering context, compare Kimi K3.1 Pro’s [running memory in block 47](https://tedyav.github.io/neural-atlas/#kimi-k31/47) with [sparse attention in block 48](https://tedyav.github.io/neural-atlas/#kimi-k31/48).

See [How the atlas works](docs/architecture.md) for model sources, the arithmetic behind “Hi!”, the camera, and the limits of the illustration.

## Build and check

Use Node.js 22.13 or later and npm. Run the following in the repository root.

```sh
npm ci
npm run dev
```

For a portable HTML file and the numerical checks, run

```sh
npm run build
npm test
```

The build typechecks first. Browser tests load the built file from disk, monitor runtime errors and flag unexpected HTTP requests.

```sh
npx playwright install chromium
npm run test:browser
```

For the additional engines, install them with `npx playwright install webkit firefox` and run `npx playwright test --browser all` after building. The pinch and one-finger rotation tests use Chromium’s touch injection.

The app uses TypeScript, Canvas 2D and Vite. No runtime service or API key is needed. Inter and IBM Plex Mono are bundled through Fontsource. Their licenses are in the help dialog.

## Publishing

GitHub Pages serves the root of the `gh-pages` branch. After a verified build on `main`, publish `dist/index.html` and `docs/overview.jpg` at the root of that branch alongside an empty `.nojekyll` file. The image is used for link previews. Check the live page against the built HTML after deployment.

## License and credits

Neural Atlas is available under the [MIT License](LICENSE). See [Credits](CREDITS.md) for the fonts, code attribution, tools and research behind the visualization.
