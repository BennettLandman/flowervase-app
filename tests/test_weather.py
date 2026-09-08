from flowervase.weather import FALLBACK_DESCRIPTION, describe_weather_code


def test_known_code():
    assert describe_weather_code(0) == "clear skies"
    assert describe_weather_code(82) == "violent rain showers"
    assert describe_weather_code(95) == "thunderstorm"


def test_unknown_code_falls_back():
    assert describe_weather_code(12345) == FALLBACK_DESCRIPTION


def test_none_falls_back():
    assert describe_weather_code(None) == FALLBACK_DESCRIPTION
