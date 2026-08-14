# Stage 3 — Backend

FastAPI service exposing the Stage 2 model and the Character Explorer assets.
Verified against the real `resnet18-baseline` checkpoint and real collected
assets, both via `TestClient` and a live `uvicorn` process over an actual
socket (static file serving in particular behaves differently under a real
server than under `TestClient`, so both were checked).

## Running it

```bash
uv run --package anime-api uvicorn anime_api.main:app --reload
```

Config is environment-driven (prefix `ANIME_API_`) — see
[backend/src/anime_api/config.py](../backend/src/anime_api/config.py). Defaults
point at `models/resnet18-baseline.pt` and `assets/`; override with e.g.
`ANIME_API_MODEL_CHECKPOINT=models/resnet18-320.pt`.

## Endpoints

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/health` | Model version, architecture, class count, active threshold |
| GET | `/characters` | All 15, in `class_index` order |
| GET | `/characters/{slug}` | One random image + the one audio clip, or `null` if not collected |
| POST | `/predictions` | Multipart image upload → accepted/rejected prediction |
| GET | `/assets/...` | Static mount serving `assets/` directly (images, audio, `characters.json`) |
| GET | `/docs` | Auto-generated OpenAPI UI |

## Error contract

Every failure path returns the same shape: `{"detail": str, "error_type": str}`.

| Condition | Status | `error_type` |
| --- | --- | --- |
| Corrupted / undecodable image, empty upload, decompression bomb | 400 | `invalid_image` |
| Format isn't JPEG or PNG by content (GIF, WebP, animated PNG, garbage bytes) | 415 | `unsupported_media_type` |
| Upload exceeds 5 MB | 413 | `payload_too_large` |
| Unknown character slug | 404 | `not_found` |
| Unhandled server error | 500 | `internal_error` |
| Request exceeds the configured timeout | 504 | `timeout` |

413 for oversized uploads isn't literally listed in the original API contract
(only 400/415/404/500 are), but it's the standard HTTP status for this case and
was chosen as the natural completion of that table.

Format is always decided by sniffing the file's magic bytes, never by the
client-supplied `Content-Type` header or filename extension — the same rule
`scripts/validate_dataset.py` applies to raw training data, and for the same
reason: headers and extensions lie. `test_client_supplied_content_type_is_not_trusted`
pins this.

## Design decisions worth knowing

**Preprocessing was consolidated before writing any backend code.**
`open_rgb`, `pad_to_square` and `sniff_format` moved from `scripts/dataset_common.py`
into `anime_training.preprocessing`, so the offline Stage 1 pipeline and the
live upload path in `model_service.py` call the *same functions*, not
parallel re-implementations. `backend/tests/test_serving_parity.py` asserts a
raw training image produces a bit-identical tensor through both paths. This is
the direct lesson from the Stage 2 temperature-scaling bug: duplicated
preprocessing is how train/serve skew happens, so it isn't duplicated.

**`characters.json` now has exactly one loader.** Previously
`scripts/dataset_common.py` and `anime_training/data.py` each parsed and
validated it independently. Both now call `anime_training.characters.load_characters`,
which the backend's asset service also uses — three consumers, one
implementation, so they cannot silently disagree on class ordering.

**Threshold and temperature are read from the checkpoint, never re-derived.**
`ModelService` refuses to load a checkpoint with no `rejection_threshold` set,
and divides logits by the stored `temperature` before softmax — exactly what
`calibrate_threshold.py` fit the threshold against. This closes the same gap
`training/tests/test_calibration.py` guards on the training side.

**Assets are convention-based at serving time too.** `/characters/{slug}`
globs `assets/images/<slug>/` and picks randomly per request; nothing lists
filenames anywhere. A missing image or audio file returns `null` in the
response rather than a 404 — the character exists, only that particular asset
doesn't, and `assets/audio/` is gitignored by design (see
[assets/ASSETS_README.md](../assets/ASSETS_README.md)), so a fresh clone
legitimately has none.

**Inference runs inline on the event loop, not in a thread pool.** CPU latency
is ~16ms (docs/stage2-results.md), fast enough that offloading isn't worth the
complexity at this scale. Would need revisiting under real concurrent traffic.

## Known limitation

Starlette's `TestClient` emits a `StarletteDeprecationWarning` recommending an
`httpx2` package. It isn't installed — `httpx2` isn't an established package as
of this writing, and blindly installing an unfamiliar package on a warning
alone isn't a good trade for a suppressible warning. Tests pass regardless;
revisit if a future Starlette release makes this a hard requirement rather than
a deprecation notice.

## Test coverage

17 tests across `backend/tests/` (41 total across the whole project), all
against the real checkpoint and real assets rather than mocks — `test_health.py`, `test_characters.py`,
`test_predictions.py` (happy path, all 5 error codes, statistical rejection
checks against measured Stage 2 rates), `test_serving_parity.py`.
