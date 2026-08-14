"""Check progress collecting Character Explorer display assets.

Unlike scripts/validate_dataset.py, this is advisory rather than a hard gate:
assets are expected to be filled in incrementally, so a missing file is reported
as missing, not treated as a failure. It only exits non-zero when a file exists
but is unreadable -- e.g. a truncated download -- since that is worth catching
before Stage 3 tries to serve it.

See assets/ASSETS_README.md for the file layout this checks against.

Usage:
    uv run python scripts/validate_assets.py
"""

from __future__ import annotations

from dataset_common import PROJECT_ROOT, load_characters, open_rgb, sniff_format

ASSETS_DIR = PROJECT_ROOT / "assets"
IMAGES_DIR = ASSETS_DIR / "images"
AUDIO_DIR = ASSETS_DIR / "audio"

TARGET_IMAGES_PER_CHARACTER = 3
MIN_IMAGE_SIDE = 400
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg"}
MIN_AUDIO_BYTES = 1024  # catches empty or near-empty files without decoding audio


def check_images(slug: str) -> tuple[list[str], list[str]]:
    """Return (valid image paths, problems) for one character."""
    directory = IMAGES_DIR / slug
    problems: list[str] = []
    valid: list[str] = []

    if not directory.is_dir():
        return valid, [f"missing directory: {directory.relative_to(PROJECT_ROOT)}"]

    candidates = sorted(
        p for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for path in candidates:
        real_format = sniff_format(path)
        try:
            image = open_rgb(path)
        except Exception as exc:  # noqa: BLE001 - any decode failure is a real problem
            problems.append(f"{path.name}: unreadable ({type(exc).__name__}: {exc})")
            continue

        if min(image.size) < MIN_IMAGE_SIDE:
            problems.append(
                f"{path.name}: {image.size[0]}x{image.size[1]}px, "
                f"below the {MIN_IMAGE_SIDE}px minimum short side"
            )
            continue
        if real_format == "unknown":
            problems.append(f"{path.name}: unrecognised image format")
            continue

        valid.append(path.name)

    return valid, problems


def check_audio(slug: str) -> tuple[str | None, list[str]]:
    problems: list[str] = []
    matches = [
        p for p in AUDIO_DIR.glob(f"{slug}.*")
        if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file()
    ]

    if not matches:
        return None, problems
    if len(matches) > 1:
        problems.append(
            f"multiple audio files match {slug}.*: "
            f"{', '.join(m.name for m in matches)} -- keep exactly one"
        )

    chosen = matches[0]
    if chosen.stat().st_size < MIN_AUDIO_BYTES:
        problems.append(f"{chosen.name}: only {chosen.stat().st_size} bytes, likely empty/corrupt")
        return None, problems

    return chosen.name, problems


def main() -> int:
    characters = load_characters()
    hard_failures = 0
    complete = 0

    print(f"{'character':<22}{'images':<10}{'audio':<8}notes")
    print("-" * 70)

    for character in characters:
        images, image_problems = check_images(character.slug)
        audio_file, audio_problems = check_audio(character.slug)
        problems = image_problems + audio_problems
        hard_failures += len(problems)

        image_status = f"{len(images)}/{TARGET_IMAGES_PER_CHARACTER}"
        audio_status = "yes" if audio_file else "no"
        if len(images) >= TARGET_IMAGES_PER_CHARACTER and audio_file and not problems:
            complete += 1

        notes = "; ".join(problems) if problems else ""
        print(f"{character.slug:<22}{image_status:<10}{audio_status:<8}{notes}")

    print("-" * 70)
    print(f"{complete}/{len(characters)} characters fully ready "
          f"({TARGET_IMAGES_PER_CHARACTER}+ valid images and audio present)")

    if hard_failures:
        print(f"\n{hard_failures} file(s) exist but have a problem -- see notes above.")
        return 1

    print("\nNo broken files found. Missing items above are just not collected yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
