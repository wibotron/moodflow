"""Spotify track identifier parsing and zero-auth embed URL builders."""

from __future__ import annotations


def extract_track_id(uri: str) -> str:
    """Extract the alphanumeric Spotify Track ID from a Spotify URI or web URL.

    Examples
    --------
    >>> extract_track_id("spotify:track:7cqliUhNYcZgy6lgs7r0Ou")
    '7cqliUhNYcZgy6lgs7r0Ou'
    """
    clean = str(uri).strip()
    if ":" in clean:
        return clean.split(":")[-1]
    if "/track/" in clean:
        return clean.split("/track/")[-1].split("?")[0]
    return clean


def build_spotify_url(uri: str) -> str:
    """Convert a Spotify URI into a clickable public Spotify web link."""
    track_id = extract_track_id(uri)
    return f"https://open.spotify.com/track/{track_id}"


def build_spotify_embed_url(uri: str, dark_theme: bool = True) -> str:
    """Build the official zero-auth Spotify Embed iframe URL for a track.

    Parameters
    ----------
    uri : str
        Spotify track URI (e.g., ``spotify:track:<id>``).
    dark_theme : bool, default=True
        Use Spotify's dark compact embed skin (``theme=0``) for visual cohesion.
    """
    track_id = extract_track_id(uri)
    theme_flag = "0" if dark_theme else "1"
    return f"https://open.spotify.com/embed/track/{track_id}?utm_source=generator&theme={theme_flag}"
