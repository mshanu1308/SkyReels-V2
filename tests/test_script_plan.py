import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from script2video.plan import (  # noqa: E402
    ScriptError,
    extension_request_frames,
    frames_for,
    load_script,
    parse_json,
    parse_text,
)


def test_frames_are_4k_plus_1_and_at_least_17():
    for seconds in [0.1, 0.5, 1, 2.5, 4, 5, 10, 30]:
        n = frames_for(seconds=seconds, fps=24)
        assert (n - 1) % 4 == 0
        assert n >= 17
    assert frames_for(seconds=4, fps=24) == 97
    assert frames_for(frames=97) == 97
    assert frames_for(frames=100) == 101


def test_default_length_is_four_seconds():
    assert frames_for(fps=24) == 97


def test_bad_lengths_raise():
    with pytest.raises(ScriptError):
        frames_for(seconds=0)
    with pytest.raises(ScriptError):
        frames_for(frames=-4)


def test_text_paragraphs_become_shots():
    plan = parse_text(
        """
# comment
STYLE: cinematic

[5s] A woman walks
along a harbour.

She stops.

[cut] [3s] A lighthouse.
"""
    )
    assert [s.text for s in plan.shots] == ["A woman walks along a harbour.", "She stops.", "A lighthouse."]
    assert [s.continues for s in plan.shots] == [False, True, False]
    assert plan.shots[0].num_frames == frames_for(seconds=5)
    assert plan.shots[1].num_frames == 97
    assert plan.shots[2].num_frames == frames_for(seconds=3)
    assert plan.shots[0].prompt == "A woman walks along a harbour. cinematic"
    assert plan.shots[1].prompt == "She stops. cinematic"


def test_style_adds_full_stop_and_multiple_styles_join():
    plan = parse_text("STYLE: warm light\nSTYLE: 35mm\n\nA cat sleeps")
    assert plan.style == "warm light, 35mm"
    assert plan.shots[0].prompt == "A cat sleeps. warm light, 35mm"


def test_frame_tag_and_image_tag():
    plan = parse_text("[49f] One.\n\n[image: start.png] [2s] Two.")
    assert plan.shots[0].num_frames == 49
    assert plan.shots[1].image == "start.png"
    assert plan.shots[1].continues is False


def test_unknown_tag_and_empty_shot_raise():
    with pytest.raises(ScriptError):
        parse_text("[slowmo] A dog runs.")
    with pytest.raises(ScriptError):
        parse_text("[5s]")
    with pytest.raises(ScriptError):
        parse_text("# only comments\n\n")


def test_json_script():
    plan = parse_json(
        json.dumps(
            {
                "style": "noir",
                "shots": [
                    {"prompt": "A detective lights a cigarette.", "seconds": 2},
                    "Smoke curls toward the ceiling fan.",
                    {"prompt": "Rain on the window.", "cut": True},
                ],
            }
        )
    )
    assert len(plan.shots) == 3
    assert [s.continues for s in plan.shots] == [False, True, False]
    assert plan.shots[1].prompt == "Smoke curls toward the ceiling fan. noir"


def test_json_errors():
    with pytest.raises(ScriptError):
        parse_json("{not json")
    with pytest.raises(ScriptError):
        parse_json('{"shots": [{"seconds": 3}]}')


def test_total_length_and_describe():
    plan = parse_text("[4s] A.\n\n[4s] B.")
    assert plan.total_frames == 194
    assert "2 shots" in plan.describe()


def test_extension_request_adds_overlap():
    n = extension_request_frames(97, 17)
    assert (n - 1) % 4 == 0
    # extend_video adds about num_frames - overlap_history new frames
    assert abs((n - 17) - 97) <= 4


@pytest.mark.parametrize("name", ["harbour.txt", "harbour.json"])
def test_example_scripts_parse(name):
    plan = load_script(os.path.join(ROOT, "examples", "scripts", name))
    assert len(plan.shots) == 4
    assert [s.continues for s in plan.shots] == [False, True, False, True]


def test_load_script_resolves_image_relative_to_script(tmp_path):
    script = tmp_path / "s.txt"
    script.write_text("[image: frame.png] A shot.", encoding="utf-8")
    plan = load_script(str(script))
    assert plan.shots[0].image == str(tmp_path / "frame.png")


def test_dry_run_needs_no_torch(tmp_path):
    import generate_video_script

    script = tmp_path / "s.txt"
    script.write_text("A shot.\n\nAnother shot.", encoding="utf-8")
    plan = generate_video_script.main(["--script", str(script), "--dry_run"])
    assert len(plan.shots) == 2
    assert "torch" not in sys.modules
