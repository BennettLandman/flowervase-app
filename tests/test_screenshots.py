from datetime import date

from flowervase.config import Config
from flowervase.screenshots import (
    DEFAULT_SCENES,
    SCENES_BY_KEY,
    _stable_seed,
    _weekday_date,
    build_scene_prompt,
)


def test_default_scenes_cover_all_seven_weekdays():
    weekdays = sorted(scene.weekday for scene in DEFAULT_SCENES)
    assert weekdays == list(range(7))


def test_default_scenes_have_unique_keys():
    keys = [scene.key for scene in DEFAULT_SCENES]
    assert len(keys) == len(set(keys))
    assert set(keys) == set(SCENES_BY_KEY)


def test_weekday_date_matches_python_weekday():
    for weekday in range(7):
        assert _weekday_date(weekday).weekday() == weekday


def test_build_scene_prompt_is_deterministic():
    config = Config.from_dict({})
    scene = SCENES_BY_KEY["monday-sunrise"]
    ctx1 = build_scene_prompt(config, scene)
    ctx2 = build_scene_prompt(config, scene)
    assert ctx1 == ctx2
    assert ctx1.time_phrase == "at sunrise"
    assert "Monday" not in ctx1.prompt  # the prompt itself never names the weekday
    assert ctx1.prompt  # non-empty


def test_wilting_progresses_monday_to_sunday_across_scenes():
    config = Config.from_dict({})
    monday_ctx = build_scene_prompt(config, SCENES_BY_KEY["monday-sunrise"])
    sunday_ctx = build_scene_prompt(config, SCENES_BY_KEY["sunday-wilted"])
    assert monday_ctx.wilting_sentence != sunday_ctx.wilting_sentence
    assert "freshly bloomed" in monday_ctx.wilting_sentence
    assert "fully wilted" in sunday_ctx.wilting_sentence


def test_stable_seed_is_deterministic_across_calls():
    assert _stable_seed("monday-sunrise") == _stable_seed("monday-sunrise")
    assert _stable_seed("monday-sunrise") != _stable_seed("tuesday-morning")
