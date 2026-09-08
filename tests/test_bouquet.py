import random
from datetime import date

from flowervase.bouquet import (
    FLOWERS_SPRING,
    WILTING_DESCRIPTIONS,
    make_bouquet_rng,
    seasonal_bouquet_sentence,
    wilting_description,
)


def test_spring_bouquet_uses_spring_flowers():
    rng = random.Random(0)
    sentence = seasonal_bouquet_sentence(date(2026, 4, 10), rng)
    assert any(flower in sentence for flower in FLOWERS_SPRING)


def test_wilting_progresses_across_the_week():
    monday = wilting_description(date(2026, 9, 7))  # a Monday
    sunday = wilting_description(date(2026, 9, 13))  # the following Sunday
    assert monday == WILTING_DESCRIPTIONS[0]
    assert sunday == WILTING_DESCRIPTIONS[6]
    assert monday != sunday


def test_bouquet_rng_is_stable_within_a_reseed_window():
    from datetime import datetime

    t1 = datetime(2026, 1, 1, 10, 0, 0)
    t2 = datetime(2026, 1, 1, 10, 30, 0)  # 30 min later, same 1-hour bucket
    t3 = datetime(2026, 1, 1, 11, 30, 0)  # next bucket

    s1 = seasonal_bouquet_sentence(t1.date(), make_bouquet_rng(t1, reseed_seconds=3600))
    s2 = seasonal_bouquet_sentence(t2.date(), make_bouquet_rng(t2, reseed_seconds=3600))
    s3 = seasonal_bouquet_sentence(t3.date(), make_bouquet_rng(t3, reseed_seconds=3600))

    assert s1 == s2
    # Not guaranteed to differ (random.sample could coincidentally repeat),
    # but should be deterministic given the same bucket, which is what matters.
    assert isinstance(s3, str)
