"""Unit tests: release states move only along the allowed lifecycle."""
from types import SimpleNamespace

import pytest

from mlops import lifecycle as L


class FakeRegistry:
    """In-memory stand-in for the parts of MlflowClient the lifecycle uses."""

    def __init__(self, versions):
        self.tags = {str(v): {} for v in versions}
        self.aliases, self.model_tags = {}, {}

    def get_model_version(self, name, version):
        return SimpleNamespace(tags=self.tags[str(version)])

    def set_model_version_tag(self, name, version, key, value):
        self.tags[str(version)][key] = value

    def get_registered_model(self, name):
        return SimpleNamespace(aliases=self.aliases, tags=self.model_tags)

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = str(version)

    def delete_registered_model_alias(self, name, alias):
        self.aliases.pop(alias, None)

    def set_registered_model_tag(self, name, key, value):
        self.model_tags[key] = value


def release(reg, version, *states):
    for state in states:
        L.set_status(reg, version, state)


def test_release_reaches_production_only_through_canary():
    reg = FakeRegistry([1])
    release(reg, 1, "candidate", "ready")
    with pytest.raises(L.LifecycleError):
        L.set_status(reg, 1, "production")


def test_failed_release_needs_a_reason_and_records_the_edge():
    reg = FakeRegistry([1])
    release(reg, 1, "candidate", "ready", "canary")
    with pytest.raises(L.LifecycleError):
        L.set_status(reg, 1, "failed")
    L.set_status(reg, 1, "failed", reason="no fresh predictions", edge="edge2")
    assert reg.tags["1"]["failed_reason"] == "no fresh predictions"
    assert reg.tags["1"]["failed_edge"] == "edge2"


def test_failed_release_cannot_come_back():
    reg = FakeRegistry([1])
    release(reg, 1, "candidate")
    L.set_status(reg, 1, "failed", reason="gate failed")
    with pytest.raises(L.LifecycleError):
        L.set_status(reg, 1, "ready")


def test_promote_keeps_the_old_release_as_previous():
    reg = FakeRegistry([1, 2, 3])
    release(reg, 1, "candidate", "ready", "canary")
    L.promote(reg, 1)
    release(reg, 2, "candidate", "ready", "canary")
    L.promote(reg, 2)
    assert reg.aliases == {"production": "2", "previous": "1"}
    assert L.status(reg, 1) == "previous"

    release(reg, 3, "candidate", "ready", "canary")
    L.promote(reg, 3)
    assert reg.aliases == {"production": "3", "previous": "2"}
    assert L.status(reg, 1) == "retired"


def test_rollback_returns_the_previous_release():
    reg = FakeRegistry([1, 2])
    release(reg, 1, "candidate", "ready", "canary")
    L.promote(reg, 1)
    release(reg, 2, "candidate", "ready", "canary")
    L.promote(reg, 2)
    L.rollback_production(reg, reason="errors after release")
    assert reg.aliases == {"production": "1"}
    assert L.status(reg, 2) == "failed"


def test_edge_versions_are_recorded():
    reg = FakeRegistry([1])
    L.set_edge_version(reg, "edge3", 1)
    assert reg.model_tags["edge3_version"] == "1"


class RegistryWithRuns(FakeRegistry):
    """Also keeps the run tags, like MLflow's experiment pages."""

    def __init__(self, versions):
        super().__init__(versions)
        self.run_tags = {str(v): {} for v in versions}

    def get_model_version(self, name, version):
        return SimpleNamespace(tags=self.tags[str(version)], run_id=str(version))

    def set_tag(self, run_id, key, value):
        self.run_tags[run_id][key] = value


def test_state_is_mirrored_on_the_run_as_release_status():
    reg = RegistryWithRuns([1, 2])
    release(reg, 1, "candidate", "ready", "canary")
    L.promote(reg, 1)
    release(reg, 2, "candidate", "ready", "canary")
    L.promote(reg, 2)
    assert reg.run_tags["2"][L.MIRROR_TAG] == "production"
    assert reg.run_tags["1"][L.MIRROR_TAG] == "previous"
    assert reg.tags["2"]["status_reason"] == "passed the canary on every edge"
