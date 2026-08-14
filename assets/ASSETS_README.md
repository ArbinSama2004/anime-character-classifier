# Character Explorer assets

These are display assets for the Character Explorer feature (Stage 4). They are
**separate from `data/raw/`** — that dataset is deliberately messy and varied to
train a robust classifier; these are curated, single-character, on-model images
meant to look good on a results page.

## Where files go

```
assets/
├── images/
│   └── <slug>/
│       ├── 1.jpg          <- any filename, any of jpg/jpeg/png/webp
│       ├── 2.jpg
│       └── 3.jpg
└── audio/
    └── <slug>.mp3         <- exactly this name; mp3, wav, m4a or ogg
```

`<slug>` is the character's `slug` field in [characters.json](characters.json) —
e.g. `naruto-uzumaki`, `kisuke-urahara`. All 15 folders under `assets/images/`
already exist; drop files straight in.

## Per character

- **3 images**, each showing that one character clearly and only that character
  (no group shots, no text overlays, no watermarks). Roughly square or portrait
  works best for the explorer layout. At least 400px on the short side.
- **1 audio clip**, a few seconds, a line or catchphrase. One file per character
  — the app does not randomize audio, only images.

At request time, the app picks one of the 3 images at random per lookup, per
the spec's "displays one of the stored character images."

Fewer than 3 images degrades gracefully — the app picks randomly from whatever
is present — but validation below will flag it so you know what is missing.

## Legal note on audio

Voice clips are the copyrighted show's audio. **`assets/audio/` is gitignored**
(except `.gitkeep`) — files you drop there exist on your machine and in your
Docker build context, but never enter git history or the public repo. Ship them
separately at deploy time: copy the folder into the built image, or mount it as
a volume.

Images don't have this problem to the same degree — the training set (`data/raw/`,
already gitignored for size reasons) and the 3 curated explorer images per
character are treated the same way as any fan-collected reference image, which
is a lower-risk category than redistributing show audio verbatim.

I'm not fetching or downloading the clips myself — sourcing them legally is on
you.

## Checking progress

```bash
uv run python scripts/validate_assets.py
```

Reports, per character, how many valid images were found and whether the audio
file exists. Exits non-zero only on files that exist but fail to open (e.g. a
truncated download) — a missing file is reported, not treated as an error, since
you'll be filling these in incrementally.
