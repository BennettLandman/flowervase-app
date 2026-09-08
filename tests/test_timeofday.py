from datetime import datetime

from flowervase.timeofday import make_location, time_of_day_phrase

NASHVILLE = make_location("Nashville", "Tennessee", "United States", 36.1659, -86.7844)


def test_midday_is_midday():
    # Nashville summer midday, well clear of sunrise/sunset windows.
    noon = datetime(2026, 7, 15, 12, 0)
    assert time_of_day_phrase(noon, NASHVILLE) == "at midday"


def test_middle_of_the_night_is_night():
    middle_of_night = datetime(2026, 7, 15, 2, 0)
    assert time_of_day_phrase(middle_of_night, NASHVILLE) == "at night"


def test_returns_one_of_the_known_phrases():
    known = {"at night", "at sunrise", "in the morning", "at midday", "in the afternoon", "at sunset"}
    for hour in range(24):
        phrase = time_of_day_phrase(datetime(2026, 3, 1, hour, 0), NASHVILLE)
        assert phrase in known
