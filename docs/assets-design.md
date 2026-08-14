# Character Explorer assets — design decision

The original overview ([project-overview.md](project-overview.md)) says the
Character Explorer "displays one of the stored character images," which implies
multiple images per character without pinning down a count. The specific choice
— **3 images per character, selected at random per lookup** — was made after
Stage 1/2 were built, and is recorded here rather than editing the overview, so
the original spec stays intact as a reference.

## What's decided

- 3 curated images per character, any filename, under `assets/images/<slug>/`.
- 1 audio clip per character (not randomized) under `assets/audio/<slug>.<ext>`.
- Convention over configuration: nothing in `characters.json` lists filenames.
  The backend globs the character's folder and picks randomly at request time,
  so adding, replacing or removing an image never requires touching JSON.
- Explorer images are a **separate, curated set** from `data/raw/` — that
  dataset is intentionally noisy for training robustness; these should be clean,
  single-character, on-model images.

## Why convention-based rather than listed in JSON

Two options were available: enumerate exact filenames in `characters.json`, or
let the backend discover files by convention. Convention won because the asset
count is expected to change over time as you replace weak images, and a
filename list in JSON would need to stay in sync with the filesystem by hand —
exactly the kind of drift Stage 1's manifests were built to avoid.

## Legal note

Voice clips are copyrighted show audio. `assets/audio/` is gitignored — clips
live locally and in the Docker build context, never in git history. See
[assets/ASSETS_README.md](../assets/ASSETS_README.md) for how that's shipped at
deploy time.

## Status

Run `uv run python scripts/validate_assets.py` for current progress. As of this
writing: scaffold created, 0/15 characters have images or audio collected.
