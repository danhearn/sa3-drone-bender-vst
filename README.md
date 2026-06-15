# SA3 Drone Bender

A real-time JUCE plugin (AU / VST3 / Standalone, macOS) built around a C++ port
of Stable Audio 3's streaming DiT + SAME-S codec (MLX). Two engine modes:

- **Morph** — drop a loop and continuously morph it toward a text prompt
  ("Style"), riding Amount/Intensity/CFG live.
- **Loop** — a self-generating drift/feedback loop (no source needed): each
  render becomes the next render's seed, continuously evolving.

In both modes, the **Bend** XY pad steers the sound along 5 contrastive
direction vectors (Harmonic Brightness, Melodic Activity, Textural Density,
Rhythmic Intensity, Register) bilinearly interpolated across four A/B/C/D
corner presets. Bending applies to the Quality (medium DiT) model, layers 4-11.

## Layout

- `Source/` — JUCE plugin (`PluginProcessor`, `PluginEditor` + WebView bridge,
  `MorphEngine` wrapping the streaming engine).
- `Resources/` — WebView UI (`index.html`, `app.js`, `styles.css`), baked into
  the binary as `BinaryData`.
- `cpp/` — the streaming engine: `stream_runtime` (`AudioRing` +
  `StreamGenerator`) on top of `sa3_orchestrator` (T5Gemma conditioner + DiT +
  SAME-S/SAME-L codecs), built with [MLX](https://github.com/ml-explore/mlx).
- `cmake/vendor_bundle.sh` — post-build step that vendors MLX/SentencePiece
  dylibs (and optionally model weights) into each plugin bundle and re-signs it.
- `assets/bending_directions_medium.safetensors` — the 5 contrastive bending
  direction vectors for the medium DiT (see "Model weights" below).

## Build

Requires macOS, Xcode command line tools (C++20), a Python venv with
`pip install mlx`, and `brew install sentencepiece`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

`COPY_PLUGIN_AFTER_BUILD` copies the AU/VST3 into
`~/Library/Audio/Plug-Ins/{Components,VST3}` automatically.

If your MLX venv lives somewhere other than this machine's default, override:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DMLX_VENV_CMAKE=/path/to/.venv/lib/python3.X/site-packages/mlx/share/cmake/MLX
```

### Dev iteration (UI only)

Set `SA3_MORPH_RESOURCES=$(pwd)/Resources` to serve the WebView UI straight
from disk without rebuilding the plugin.

## Model weights

This repo does **not** include the SA3 DiT / SAME-S codec weights
(multi-GB `.safetensors`) — those live in a separate model distribution.

At runtime the plugin looks for a models directory, in order:

1. `SA3_MODELS_DIR` environment variable
2. `<bundle>/Contents/Resources/models` (if built with `-DSA3_VENDOR_MODELS=ON`)
3. `~/Library/Application Support/SA3 Realtime/models`
4. `~/Library/Application Support/SA3 Variations/models`

`assets/bending_directions_medium.safetensors` (the contrastive bending
directions used by the Bend XY pad in Quality mode) must be copied into that
same models directory, alongside the medium DiT weights — the orchestrator
loads it as a sibling of `dit_medium*.safetensors`.
