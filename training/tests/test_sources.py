import io
import tarfile
from pathlib import Path

import pytest

from bhashascribe_train.data import fleurs, kathbath
from tests.helpers import wav_bytes

FLEURS_TSV = (
    "127\t111.wav\tपहला वाक्य।\tपहला वाक्य\tp\t32000\tMALE\n"
    "127\t222.wav\tपहला वाक्य।\tपहला वाक्य\tp\t32000\tFEMALE\n"
    "128\t333.wav\tदूसरा वाक्य\tदूसरा वाक्य\tp\t32000\tMALE\n"
)


def test_fleurs_row_standardisation() -> None:
    row = {
        "id": 127,
        "path": "train/111.wav",
        "audio": {"bytes": b"RIFF", "path": "111.wav"},
        "raw_transcription": "पहला  वाक्य २",
        "gender": 1,
    }
    out = fleurs.standardize_fleurs_row(row, "hi", "train")
    assert out["id"] == "127-111"
    assert out["group_id"] == "127"
    assert out["text"] == "पहला वाक्य 2"
    assert out["gender"] == "female"
    assert out["speaker_id"] == ""
    assert out["audio_bytes"] == b"RIFF"


def test_fleurs_tsv_dedupes_sentences() -> None:
    assert fleurs.parse_fleurs_tsv(FLEURS_TSV) == {"127": "पहला वाक्य।", "128": "दूसरा वाक्य"}


def test_fleurs_tsv_metadata_keeps_every_recording() -> None:
    rows = fleurs.split_metadata_from_tsv(FLEURS_TSV, "hi", "test")
    assert [r["id"] for r in rows] == ["127-111", "127-222", "128-333"]
    assert {r["group_id"] for r in rows} == {"127", "128"}


def test_kathbath_filename() -> None:
    parsed = kathbath.parse_filename("kb/hindi/test/audio/844424930707967-153-f.m4a")
    assert parsed == kathbath.KathbathName("844424930707967", "153", "female")


@pytest.mark.parametrize("name", ["foo.m4a", "123-456.m4a", "1-2-x.m4a"])
def test_kathbath_filename_rejects_unexpected(name: str) -> None:
    with pytest.raises(ValueError):
        kathbath.parse_filename(name)


def test_kathbath_manifest() -> None:
    content = "1-2-m.m4a\tपहला वाक्य\n\n3-4-f.m4a\tदूसरा\n"
    assert kathbath.parse_manifest(content) == [("1-2-m.m4a", "पहला वाक्य"), ("3-4-f.m4a", "दूसरा")]


def test_kathbath_hf_row_standardisation() -> None:
    row = {"fname": "11-22-m.m4a", "text": "नमस्ते", "audio": {"bytes": b"x", "path": None}}
    out = kathbath.standardize_kathbath_row(
        row,
        language="hi",
        split="train",
        audio_column="audio",
        text_column="text",
        name_column="fname",
    )
    assert (out["id"], out["speaker_id"], out["gender"]) == ("11", "22", "male")


def test_kathbath_name_from_audio_path_when_no_name_column() -> None:
    row = {"text": "नमस्ते", "audio_filepath": {"bytes": b"x", "path": "33-44-f.m4a"}}
    out = kathbath.standardize_kathbath_row(
        row,
        language="hi",
        split="valid",
        audio_column="audio_filepath",
        text_column="text",
        name_column="audio_filepath",
    )
    assert (out["speaker_id"], out["gender"]) == ("44", "female")


def test_kathbath_test_set_from_prepared_dir(tmp_path: Path) -> None:
    lang_dir = tmp_path / "kathbath" / "noisy" / "hindi"
    (lang_dir / "audio").mkdir(parents=True)
    (lang_dir / "transcription_n2w.txt").write_text(
        "1-7-f.m4a\tनमस्ते\n2-8-m.m4a\tदुनिया\n", encoding="utf-8"
    )
    ds = kathbath.load_test_set(tmp_path, "hi", "noisy")
    assert ds["speaker_id"] == ["7", "8"]
    assert ds[0]["split"] == "test_noisy"
    assert ds[0]["audio_path"].endswith("1-7-f.m4a")


def test_kathbath_test_set_missing_has_hint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"bhashascribe_train\.data\.kathbath"):
        kathbath.load_test_set(tmp_path, "hi", "clean")


def _tar(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_extracts_only_wanted_languages(tmp_path: Path) -> None:
    archive = _tar(
        tmp_path / "a.tar",
        {
            "kb/hindi/test/audio/1-2-f.m4a": wav_bytes(0.1),
            "kb/hindi/test_known/audio/3-4-f.m4a": b"x",
            "kb/kannada/test/audio/5-6-m.m4a": b"x",
        },
    )
    out = tmp_path / "out"
    assert kathbath._extract_members(archive, {"hindi": out}, "audio", "test") == 1
    assert [p.name for p in (out / "audio").iterdir()] == ["1-2-f.m4a"]


def test_refuses_path_traversal(tmp_path: Path) -> None:
    archive = _tar(tmp_path / "evil.tar", {"kb/hindi/test/../../../evil.txt": b"x"})
    with pytest.raises(ValueError, match="unsafe"):
        kathbath._extract_members(archive, {"hindi": tmp_path / "out"}, "", "test")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('"a ""quoted"" word"', 'a "quoted" word'),
        ('plain "quoted" text', 'plain "quoted" text'),
        ('"whole sentence in quotes"', '"whole sentence in quotes"'),
    ],
)
def test_unescape_csv_quotes(raw: str, expected: str) -> None:
    assert fleurs.unescape_csv_quotes(raw) == expected
