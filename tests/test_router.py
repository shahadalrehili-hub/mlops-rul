"""Unit tests: RETRAIN reaches Jenkins once, only from the active monitor, and waits while the pipeline is busy."""
from fleet.router import Router


class FakeJenkins:
    def __init__(self):
        self.running, self.builds = set(), []

    def busy(self, job):
        return job in self.running

    def build(self, job, params):
        self.builds.append((job, params))


def retrain(release=1, step=267, role="active"):
    return dict(action="RETRAIN", role=role, release_version=release, step=step, reason="3 engines changed")


def make(tmp_path, canary=False, data=True):
    jenkins, log = FakeJenkins(), []
    state = {"canary": canary, "data": data}
    router = Router(tmp_path / "state.json", jenkins, lambda: state["canary"], lambda fd: state["data"], "FD002",
                    record=lambda action, outcome, ref, reason: log.append(outcome))
    return router, jenkins, state, log


def test_retrain_starts_jenkins_with_the_new_data(tmp_path):
    router, jenkins, _, log = make(tmp_path)
    router.on_event(retrain())
    assert jenkins.builds == [("retrain", {"NEW_DATA": "FD002", "TRIGGER": "fleet monitor RETRAIN at step 267 (release v1)"})]
    assert log == ["pending", "sent"]


def test_shadow_and_other_decisions_never_start_jenkins(tmp_path):
    router, jenkins, _, _ = make(tmp_path)
    router.on_event(retrain(role="shadow"))
    router.on_event(dict(action="INVESTIGATE", role="active", release_version=1, step=274))
    assert jenkins.builds == []


def test_one_retrain_per_production_release(tmp_path):
    router, jenkins, _, log = make(tmp_path)
    router.on_event(retrain(step=267))
    router.on_event(retrain(step=400))
    assert len(jenkins.builds) == 1 and log[-1] == "duplicate"
    router.on_event(retrain(release=3, step=900))  # the new production release may ask again
    assert len(jenkins.builds) == 2


def test_waits_while_a_rollout_or_canary_runs_or_data_is_missing(tmp_path):
    router, jenkins, state, _ = make(tmp_path, canary=True, data=False)
    jenkins.running.add("rollout")
    router.on_event(retrain())
    assert jenkins.builds == []
    jenkins.running.clear()
    router.tick()
    state["canary"] = False
    router.tick()
    assert jenkins.builds == []
    state["data"] = True
    router.tick()
    assert len(jenkins.builds) == 1


def test_requests_survive_a_restart(tmp_path):
    router, jenkins, _, _ = make(tmp_path)
    router.on_event(retrain())
    again, jenkins2, _, log = make(tmp_path)
    again.on_event(retrain(step=300))
    assert jenkins2.builds == [] and log == ["duplicate"]
