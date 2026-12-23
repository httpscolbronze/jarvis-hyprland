"""Tests for the Hinglish, stutter, filler, phonetic, and fast-path STT preprocessor."""

from jarvis.audio.preprocessor import TranscriptPreprocessor


def test_stutter_and_hinglish_fillers() -> None:
    prep = TranscriptPreprocessor()
    res = prep.process("Uh, hey Jarvis, o-o-open open the the terminal yaar please")
    assert res.cleaned == "open the terminal please"
    assert res.fast_path is not None
    assert res.fast_path.tool_name == "launch_app"
    assert res.fast_path.arguments == {"app": "terminal"}


def test_repeated_bigram_and_phonetic_fixes() -> None:
    prep = TranscriptPreprocessor()
    res = prep.process("um can you can you check hyperland work space and c p u temp matlab")
    assert res.cleaned == "can you check Hyprland workspace and CPU temp"
    assert res.fast_path is None  # Compound command must go to LLM


def test_elongated_words_and_safe_hyphens_preserved() -> None:
    prep = TranscriptPreprocessor()
    res = prep.process("pleaaaase check wi-fi status")
    assert res.cleaned == "please check Wi-Fi status"


def test_hinglish_fast_path_commands() -> None:
    prep = TranscriptPreprocessor()

    r1 = prep.process("arre bhai volume 40 kar do")
    assert r1.fast_path is not None
    assert r1.fast_path.tool_name == "set_volume"
    assert r1.fast_path.arguments == {"percent": 40}

    r2 = prep.process("awaz band karo")
    assert r2.fast_path is not None
    assert r2.fast_path.tool_name == "set_mute"
    assert r2.fast_path.arguments == {"muted": True}

    r3 = prep.process("workspace 3 pe jao")
    assert r3.fast_path is not None
    assert r3.fast_path.tool_name == "switch_workspace"
    assert r3.fast_path.arguments == {"workspace": 3}

    r4 = prep.process("browser khol do")
    assert r4.fast_path is not None
    assert r4.fast_path.tool_name == "launch_app"
    assert r4.fast_path.arguments == {"app": "browser"}


def test_compound_command_bypasses_fast_path() -> None:
    prep = TranscriptPreprocessor()
    res = prep.process("volume 40 kar do aur CPU temp batao")
    assert res.fast_path is None


def test_self_correction_flagged_and_disables_fast_path() -> None:
    prep = TranscriptPreprocessor()
    res = prep.process("set volume to 60 wait no 30")
    assert res.has_self_correction is True
    assert res.fast_path is None
    assert "60" in res.cleaned and "30" in res.cleaned


def test_devanagari_fillers_and_empty_noise() -> None:
    prep = TranscriptPreprocessor()
    assert prep.process("hmm uhh yaar matlab").is_empty_intent is True
    res = prep.process("अरे यार, एक सेकंड, volume 25")
    assert "25" in res.cleaned
    assert "यार" not in res.cleaned


def test_intentional_directional_repeats_preserved() -> None:
    prep = TranscriptPreprocessor()
    res = prep.process("volume up up")
    assert res.cleaned == "volume up up"
