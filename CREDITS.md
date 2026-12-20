# Credits

Neural Atlas is an original interactive visualization by TedYav, released under the [MIT License](LICENSE). The network artwork, icons and diagrams are drawn in code. The overview and Starfield images are screenshots of the app.

## Included in the web page

| Contribution | Credit | Terms |
| --- | --- | --- |
| Inter | [Rasmus Andersson and the Inter Project Authors](https://rsms.me/inter/) | [SIL Open Font License 1.1](https://github.com/rsms/inter/blob/master/LICENSE.txt) |
| IBM Plex Mono | [IBM and the Plex contributors](https://github.com/IBM/plex) | [SIL Open Font License 1.1](https://github.com/IBM/plex/blob/master/LICENSE.txt) |
| Repeatable visual noise | The integer mixer in [src/math.ts](src/math.ts) adapts Chris Wellons’s [`lowbias32`](https://github.com/skeeto/hash-prospector#two-round-functions) | [Public domain via the Unlicense](https://github.com/skeeto/hash-prospector/blob/master/UNLICENSE) |

[Fontsource](https://fontsource.org/) supplies the font files. The help dialog includes the full project and font notices, including in the standalone HTML file.

## Models and learning

The [architecture notes](docs/architecture.md#layouts-and-sources) link to the work of Andrej Karpathy (llama2.c), shibatch (tinygpt1m), OpenAI (GPT-2), Hugging Face (SmolLM2), TinyLlama, Mistral AI (Mistral Small and Mixtral), Meta (Llama) and Red Hat (public configuration files). The two Kimi maps use Moonshot AI’s published descriptions, configurations and tensor shapes for [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct) and [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro). The large models illustrate dimensions and computation. No model checkpoints, training corpora or vendor logos ship with the app.

Pocket GPT implements a small transformer from scratch. Its references include [Vaswani et al. on attention](https://arxiv.org/abs/1706.03762), [Hendrycks and Gimpel on GELU](https://arxiv.org/abs/1606.08415) and [Kingma and Ba on Adam](https://arxiv.org/abs/1412.6980). The long zoom takes inspiration from Charles and Ray Eames’s *Powers of Ten*.

## Development tools

[TypeScript](https://www.typescriptlang.org/), [Vite](https://vite.dev/) and [Richard S. Tallent II’s vite-plugin-singlefile](https://github.com/richardtallent/vite-plugin-singlefile) build the portable page. [Playwright](https://playwright.dev/) drives browser tests. The original code and design were developed with AI assistance.
