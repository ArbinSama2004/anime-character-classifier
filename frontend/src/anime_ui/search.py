"""Character search for the Explorer page.

Kept out of the page script so it can be tested directly -- Streamlit page
files execute top-to-bottom on import and are awkward to exercise in isolation.
"""

from __future__ import annotations


def filter_characters(characters: list[dict], query: str) -> list[dict]:
    """Case-insensitive substring match over name, slug and series.

    Matching on series as well as name is deliberate: "bleach" returning all
    five Bleach characters is the behaviour someone browsing expects, and the
    supported set is small enough that a broad match is more useful than a
    precise one.
    """
    needle = query.strip().casefold()
    if not needle:
        return list(characters)

    return [
        character
        for character in characters
        if needle in character["name"].casefold()
        or needle in character["slug"].casefold()
        or needle in character["series"].casefold()
    ]
