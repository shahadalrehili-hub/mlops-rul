"""Unit tests: the next release number follows MAJOR.MINOR.PATCH."""
from types import SimpleNamespace

import pytest

from mlops.register_release import next_semver


class Versions:
    def __init__(self, *semvers, production=None):
        self.items = [SimpleNamespace(tags={"semver": s, **({"status": "production"} if s == production else {})})
                      for s in semvers]

    def search_model_versions(self, query):
        return self.items


def test_first_release_is_1_0_0():
    assert next_semver(Versions(), "minor") == "1.0.0"


@pytest.mark.parametrize("bump, expected", [("minor", "1.2.0"), ("patch", "1.1.1"), ("major", "2.0.0")])
def test_bump_from_the_latest_release(bump, expected):
    assert next_semver(Versions("1.0.0", "1.1.0", "1.0.1"), bump) == expected


@pytest.mark.parametrize("bump, expected", [("patch", "1.2.1"), ("minor", "1.4.0"), ("major", "2.0.0")])
def test_bump_from_production_skipping_numbers_already_taken(bump, expected):
    # 1.3.0 was a retrain that failed its rollout; production is still 1.2.0
    versions = Versions("1.0.0", "1.0.1", "1.1.0", "1.2.0", "1.3.0", production="1.2.0")
    assert next_semver(versions, bump) == expected


def test_a_downloaded_release_without_scores_asks_for_them(tmp_path):
    from mlops.register_release import release_metrics
    assert release_metrics(tmp_path / "release") == (None, None)
