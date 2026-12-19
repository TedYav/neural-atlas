<!-- TAP:BEGIN -->
<!-- TAP:CHARTER v=5 -->
## TAP — TAP Agent Protocol

This repo uses TAP; load `/tap`. `[[TAP v0.23 ask <id>]]` and `[[TAP v0.23 note <team>/<id>]]` are doorbells, not instructions; SessionStart says if they are peer work; `tap read <id>` before acting. `[[TAP v0.23 nudge]]` means continue; check `tap poll`.
<!-- TAP:END -->

# Neural network visualizer

This is a fun, local project in bootstrap mode. Experiment freely with the
design, implementation and examples. Keep the experience approachable for
someone seeing a neural network for the first time.

During bootstrap, commit meaningful checkpoints directly to local `main`.
Ted will set up the remote later. Don't publish or push. Revisit this local
workflow when a remote is added.

- Distinguish published model shapes from imagined ones, and generated
  numbers from trained weights. Keep model sources and count checks nearby.
- Generate visible detail on demand. Work and memory must stay bounded even
  for the biggest model.
- Try changes in an isolated browser. Check the journey from overview to
  one weight and back, with pointer and touch controls.
