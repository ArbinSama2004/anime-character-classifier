# Stage 4 — Frontend, Grad-CAM, and Deployment

Streamlit app, Grad-CAM explanations, and a Docker Compose deployment. All of
it exercised for real: `docker compose up`, then driven through an actual
Chrome browser tab — file upload via a real `File`/`DataTransfer`, prediction,
reference image, and Grad-CAM overlay all confirmed rendering, not just
assumed to work from reading the code.

## Grad-CAM (backend)

Lives in `anime_training.gradcam` — a generic implementation, not
backend-specific, following the pattern set by `preprocessing.py` and
`characters.py`: shared modules that both training and serving can use.

**How it works:** hooks the target convolutional layer (`layer4` for ResNet-18,
recorded per-architecture in `anime_training.models.GRADCAM_LAYER` and per
*checkpoint* in its metadata), captures that layer's activations and their
gradient with respect to the predicted class's raw logit, weights each channel
by its gradient's global average, and upsamples the result to input
resolution.

**Verified, not assumed working:** an early check confirmed the map is
non-uniform (std 0.264) and genuinely class-dependent (0.38 mean absolute
difference between two different target classes on the same image) — the
standard failure mode for a miswired Grad-CAM is a plausible-looking map that's
identical regardless of which class it's supposedly explaining.
`training/tests/test_gradcam.py` pins both properties, plus hook cleanup (a
leaked hook on the one long-lived model instance would accumulate across every
subsequent request).

The first versions of those two tests picked one or two fixed class indices
and asserted their maps were non-flat / different from each other. Stress
testing (60 runs) caught roughly 1-in-5 to 1-in-15 flakes: on an untrained,
randomly-initialised network, any single class has a real independent chance
of producing an all-zero post-ReLU map — a genuine property of Grad-CAM on
random weights, not a bug — so a fixed pair of classes can coincidentally both
land on that case. Both tests now check across all 15 classes and assert *at
least one* differs, which keeps them able to catch a real miswiring while not
failing on this benign per-class randomness. 60/60 stress runs clean after the
fix.

**Backend integration:** `POST /predictions?include_gradcam=true` returns the
overlay as an inline `data:image/png;base64,...` URI rather than a stored file
— there's no reason to make the API stateful (a cache keyed on an upload the
server has no reason to retain) for an image the client displays once. Off by
default, so the response matches the original API contract exactly; on
request it costs a second forward pass and ~50-100 KB.

The overlay is drawn over the 224×224 model input, not the user's original
upload — the heatmap is only meaningful over pixels the network actually saw,
and overlaying it on the full-resolution original would visually imply the
model considered regions the centre crop discarded.

Rejections carry Grad-CAM too, explained against the argmax class — "here's
what I nearly said" is more informative than a bare refusal, and
`nearest_slug` is returned alongside it.

## Frontend

Two pages (Streamlit's file-based routing from `frontend/pages/`) plus
`frontend/app.py` as the landing page with live backend status.

**Assets are proxied, not linked.** `ApiClient.fetch_asset` fetches
`/assets/...` bytes through the Streamlit process and hands `st.image`/`st.audio`
raw bytes, rather than pointing the browser at the backend's own URL. Under
Docker Compose the backend is `http://backend:8000` — resolvable from inside
the Streamlit container, meaningless to the user's browser. This one design
choice means local dev and Compose behave identically with no CORS
configuration and no second public hostname.

**The random image selection is respected, not fought.** `/characters/{slug}`
picks one of the character's images per request; `get_character` is
deliberately excluded from the `@st.cache_data` wrapper that covers everything
else, or the random choice would freeze for the session. `cached_asset` is
still safe to cache — it's keyed by the resolved path, so a different random
pick is simply a different cache key.

**The upload limit is enforced client-side too.** `.streamlit/config.toml` sets
`maxUploadSize = 5`, matching the API's 5 MB limit. Without it Streamlit
advertises its own 200 MB default, letting a user transfer a large file only to
have the backend reject it with a 413 — caught during manual verification, not
anticipated in advance.

**Search logic and the API client are unit-testable in isolation.**
`anime_ui.search.filter_characters` and `ApiClient` (via `httpx.MockTransport`,
no live server) are both pulled out of the page scripts specifically so they
have tests — Streamlit page files execute top-to-bottom on import and are
awkward to exercise directly. 22 tests cover error-body mapping for all 5
backend error types, connection failures, query-parameter construction, and
search matching.

**A character's voice clip loops until paused, and autoplays where it's
unambiguous.** On the Recognition result and on an Explorer search that
narrows to exactly one character, the clip starts on its own and keeps
repeating. On a broader Explorer search (e.g. "bleach", 2 matches) it does
not autoplay — several clips starting at once would overlap into noise — but
still loops once a user presses play.

This surfaced a real bug in the installed Streamlit build (1.61.1): `st.audio`
accepts `loop=True` in its Python signature but does not apply the native
`loop` attribute to the rendered `<audio>` element — confirmed by inspecting
the live DOM (`hasAttribute('loop')` was `false` with `loop=True` passed),
not assumed from the changelog. `autoplay` was unaffected. Worked around with
a small injected script (`_ENFORCE_AUDIO_LOOP_JS` in
`components/render.py`) that sets `.loop = true` via a `MutationObserver`,
covering both the initial render and any later Streamlit rerun. The injection
mechanism itself went through two more real failures before working:
`st.components.v1.html` is deprecated (its stated removal date has already
passed) so `st.iframe` was used instead, and `st.iframe(..., height=0)`
turned out to raise `StreamlitInvalidHeightError` — only discovered by reading
the actual exception Streamlit rendered in the browser, not from its API docs.
Final verification: fast-forwarded the real clip to 0.3s from its end,
watched `currentTime` wrap back to the start with `paused: false` and
`ended: false` — i.e. observed the loop actually occur, not just that the
`loop` property was set correctly.

## Deployment

**The backend image was 17.1 GB on the first build.** PyPI's default Linux
torch wheel bundles the full CUDA runtime. Nothing here needs it — training
runs on Colab (its own torch) or locally via Apple Silicon MPS, and the
container serves on CPU. Pointing `torch`/`torchvision` at PyTorch's CPU-only
wheel index (`[tool.uv.sources]` in the root `pyproject.toml`) cut it to
3.1 GB, re-verified against the full test suite and MPS availability
afterwards so the fix didn't cost local GPU-accelerated training.

**Models and assets are volume-mounted, not baked in.** Both
`docker-compose.yml` mounts are read-only. Two different reasons: model
weights are gitignored build artifacts that shouldn't need an image rebuild to
swap, and `assets/audio/` holds copyrighted voice clips that must never end up
inside a distributable image, matching the same gitignore rule from Stage 2's
asset design.

**The frontend waits on the backend's health check, not just its start.**
`depends_on: condition: service_healthy` in Compose — the backend accepts
TCP connections well before it's finished loading the checkpoint, and Streamlit
starting before that point would show a live but broken "backend unreachable"
error banner it would never see in practice.

**Build context is the repository root for both images**, not `backend/` or
`frontend/`: the backend imports `anime_training`, so its Dockerfile needs
`training/` in scope, and both need the workspace root's `pyproject.toml` and
`uv.lock` to resolve. `.dockerignore` excludes `data/`, `models/`, and
`assets/` so the ~150 MB dataset never reaches the Docker daemon on a build
that doesn't need it.

## Verified end-to-end

- `docker compose up --build` — both containers reach `healthy`
- `curl` against the containerized API: prediction, Grad-CAM, character
  lookup, mounted audio — all correct
- Real Chrome tab against the Compose stack: home page shows live backend
  status, Character Explorer search and audio playback work, Character
  Recognition accepts a real file upload (injected via `DataTransfer`, the
  standard headless-testing technique for file inputs) and renders the
  prediction, reference image, and Grad-CAM overlay

## Running it

```bash
# Local dev, two terminals
uv run --package anime-api uvicorn anime_api.main:app --reload
uv run --package anime-ui streamlit run frontend/app.py

# Or the full stack
docker compose up --build
# UI:  http://localhost:8501
# API: http://localhost:8000/docs
```

Requires a trained, calibrated checkpoint at `models/resnet18-baseline.pt`
(Stage 2) either way.

## Known limitations

- Grad-CAM's second forward pass duplicates `predict()`'s rather than reusing
  its graph — simpler than entangling the two paths, and at ~16 ms per pass the
  cost is negligible at this scale.
- The frontend has no automated browser test; verification here was manual
  (documented above) rather than a Selenium/Playwright suite, which felt like
  disproportionate infrastructure for a two-page app at this stage.
