"""Unit tests: the next release number follows MAJOR.MINOR.PATCH."""
from types import SimpleNamespace

import pytest

from mlops.register_release import next_semver


class Versions:
    def __init__(self, *semvers):
        self.items = [SimpleNamespace(tags={"semver": s}) for s in semvers]

    def search_model_versions(self, query):
        return self.items


def test_first_release_is_1_0_0():
    assert next_semver(Versions(), "minor") == "1.0.0"


@pytest.mark.parametrize("bump, expected", [("minor", "1.2.0"), ("patch", "1.1.1"), ("major", "2.0.0")])
def test_bump_from_the_latest_release(bump, expected):
    assert next_semver(Versions("1.0.0", "1.1.0", "1.0.1"), bump) == expected
