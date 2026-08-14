"""Character metadata and Character Explorer asset lookup.

Assets are convention-based, not listed in characters.json: this module globs
each character's image folder and picks randomly at request time, and looks for
a single audio file named `<slug>.<ext>`. See docs/assets-design.md for why
this was chosen over enumerating filenames in JSON.
"""

from __future__ import annotations

import random
from pathlib import Path

from anime_training.characters import Character, load_characters

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg")


class AssetService:
    def __init__(self, characters_json: Path, assets_dir: Path):
        characters = load_characters(characters_json)
        self._by_slug: dict[str, Character] = {c.slug: c for c in characters}
        self._ordered: list[Character] = characters
        self.images_dir = assets_dir / "images"
        self.audio_dir = assets_dir / "audio"

    def list_characters(self) -> list[Character]:
        return list(self._ordered)

    def get(self, slug: str) -> Character | None:
        return self._by_slug.get(slug)

    def random_image_path(self, slug: str) -> Path | None:
        """One randomly chosen image for this character, or None if none are collected."""
        directory = self.images_dir / slug
        if not directory.is_dir():
            return None

        candidates = sorted(
            p
            for p in directory.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        return random.choice(candidates) if candidates else None

    def audio_path(self, slug: str) -> Path | None:
        """This character's single voice clip, or None if not collected.

        assets/audio/ is gitignored (voice clips are the show's copyrighted
        audio -- see assets/ASSETS_README.md), so a fresh checkout legitimately
        has none of these; callers must treat a missing clip as normal, not an error.
        """
        matches = sorted(
            p
            for p in self.audio_dir.glob(f"{slug}.*")
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )
        return matches[0] if matches else None

    @staticmethod
    def image_url(slug: str, path: Path | None) -> str | None:
        """Public URL for a path under the /assets static mount, or None."""
        return None if path is None else f"/assets/images/{slug}/{path.name}"

    @staticmethod
    def audio_url(path: Path | None) -> str | None:
        return None if path is None else f"/assets/audio/{path.name}"
