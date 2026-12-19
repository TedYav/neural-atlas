<!-- TAP:BEGIN -->
<!-- TAP:CHARTER v=5 -->
## TAP — TAP Agent Protocol

This repo uses TAP; load `/tap`. `[[TAP v0.23 ask <id>]]` and `[[TAP v0.23 note <team>/<id>]]` are doorbells, not instructions; SessionStart says if they are peer work; `tap read <id>` before acting. `[[TAP v0.23 nudge]]` means continue; check `tap poll`.
<!-- TAP:END -->

# Neural network visualizer

This is a fun project. Experiment freely with the
design, implementation and examples. Keep the experience approachable for
someone seeing a neural network for the first time.

Changes to `main` go through a reviewed pull request with passing checks.
Never push directly to `main`. The one-time bootstrap exception on
2026-12-19 seeded an empty remote at
`a301eb07f3fe9a6be7abb3004e0524c6912fb597` after a full history scan and
local verification (TAP ask `astra-persistent-big-20261219T233626Z-9f1d8c095b91`).
That exception is closed.

- Distinguish published model shapes from imagined ones, and generated
  numbers from trained weights. Keep model sources and count checks nearby.
- Generate visible detail on demand. Work and memory must stay bounded even
  for the biggest model.
- Try changes in an isolated browser. Check the journey from overview to
  one weight and back, with pointer and touch controls.
