from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from flowervase.timeofday import make_location, time_of_day_phrase

NASHVILLE = make_location(
    "Nashville", "Tennessee", "United States", 36.1659, -86.7844, "America/Chicago"
)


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


def test_sun_times_are_computed_in_the_locations_own_timezone():
    """Regression test for a live bug: 7:41am local was reading as "at night".

    Root cause was that astral's sun() defaults to UTC when no tzinfo is
    given, so the dawn/sunrise/etc. times were coming back several hours
    off from the naive local `now` this function is called with. This
    checks the actual fix (that we now pass tzinfo=ZoneInfo(location.timezone)
    through to sun()) without depending on real sunrise/sunset data, which
    can't be verified in an environment without network access to compute
    astral's real astronomical tables.
    """
    with patch("flowervase.timeofday.sun") as mock_sun:
        # Return something with the shape time_of_day_phrase expects, so the
        # rest of the function doesn't blow up before we inspect the call.
        from datetime import timezone as dt_timezone

        placeholder = datetime(2026, 3, 1, 12, 0, tzinfo=dt_timezone.utc)
        mock_sun.return_value = {
            "dawn": placeholder,
            "sunrise": placeholder,
            "noon": placeholder,
            "sunset": placeholder,
            "dusk": placeholder,
        }
        time_of_day_phrase(datetime(2026, 3, 1, 7, 41), NASHVILLE)

    _, kwargs = mock_sun.call_args
    assert kwargs.get("tzinfo") == ZoneInfo("America/Chicago")
