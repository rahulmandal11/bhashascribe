"""Regenerate the committed audio fixtures: python tests/fixtures/make_fixtures.py"""

from pathlib import Path

from tests.media import write_wav

if __name__ == "__main__":
    write_wav(Path(__file__).parent / "tone_2s.wav", 2.0)
