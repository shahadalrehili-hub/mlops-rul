"""Unit tests: staged rollout order, edge checks, rollback and release states (no cluster needed)."""
import pytest

from mlops import rollout as R
from tests.test_lifecycle import FakeRegistry, release


class FakeCluster:
    """Edge Deployments in memory; an edge 'breaks' when deployed with the drill broker."""

    def __init__(self, version=1):
        self.images = {e: R.image_for(version) for e in R.ORDER}
        self.brokers = {e: R.BROKER for e in R.ORDER}
        self.calls = []

    def digest(self, version):
        return f"sha256:{version:064x}"

    def image(self, edge):
        return self.images[edge]

    def deploy(self, edge, image, broker=R.BROKER):
        self.calls.append((edge, R.version_of(image)))
        self.images[edge], self.brokers[edge] = image, broker

    def wait_ready(self, edge, timeout=180):
        return True

    def board_url(self, edge):
        return edge


def fake_check(cluster, unhealthy=()):
    """Edge checks against the fake cluster: an edge passes if it runs the version and has its broker."""
    def check(_cluster, edge, version):
        healthy = edge not in unhealthy and cluster.brokers[edge] == R.BROKER
        if R.version_of(cluster.images[edge]) == version and healthy:
            return True, "ok"
        return False, "not connected to MQTT"
    return check


def monitor_ok(role, version):
    return True, "ok"


def monitor_missing(role, version):
    return (role == "active"), "no shadow monitor loaded"


def setup(production=1, candidate=2):
    reg = FakeRegistry([production, candidate])
    release(reg, production, "candidate", "ready", "canary")
    R.L.promote(reg, production)
    release(reg, candidate, "candidate", "ready")
    return reg


def test_rollout_goes_edge3_edge2_edge1_and_promotes():
    reg, cluster = setup(), FakeCluster()
    assert R.rollout(reg, cluster, 2, check=fake_check(cluster), monitor_check=monitor_ok, log=lambda m: None)
    assert cluster.calls == [("edge3", 2), ("edge2", 2), ("edge1", 2)]
    assert reg.tags["2"]["status"] == "production" and reg.aliases["production"] == "2"
    assert reg.tags["1"]["status"] == "previous" and reg.aliases["previous"] == "1"
    assert reg.model_tags == {"edge3_version": "2", "edge2_version": "2", "edge1_version": "2"}


def test_failure_on_second_edge_rolls_back_every_updated_edge():
    reg, cluster = setup(), FakeCluster()
    assert not R.rollout(reg, cluster, 2, drill="edge2", check=fake_check(cluster), monitor_check=monitor_ok, log=lambda m: None)
    # edge3 and edge2 were updated, then restored newest first; edge1 was never touched
    assert cluster.calls == [("edge3", 2), ("edge2", 2), ("edge2", 1), ("edge3", 1)]
    assert set(cluster.images.values()) == {R.image_for(1)}
    assert set(cluster.brokers.values()) == {R.BROKER}
    assert reg.tags["2"]["status"] == "failed" and reg.tags["2"]["failed_edge"] == "edge2"
    assert reg.aliases["production"] == "1" and reg.tags["1"]["status"] == "production"
    assert reg.model_tags == {"edge3_version": "1", "edge2_version": "1"}


def test_release_without_a_running_monitor_is_rolled_back_everywhere():
    reg, cluster = setup(), FakeCluster()
    assert not R.rollout(reg, cluster, 2, check=fake_check(cluster), monitor_check=monitor_missing, log=lambda m: None)
    assert cluster.calls == [("edge3", 2), ("edge2", 2), ("edge1", 2), ("edge1", 1), ("edge2", 1), ("edge3", 1)]
    assert reg.tags["2"]["status"] == "failed" and reg.tags["2"]["failed_reason"].startswith("fleet monitor")
    assert reg.aliases["production"] == "1"


def test_unhealthy_fleet_aborts_before_any_change():
    reg, cluster = setup(), FakeCluster()
    with pytest.raises(R.RolloutAborted):
        R.rollout(reg, cluster, 2, check=fake_check(cluster, unhealthy={"edge1"}), monitor_check=monitor_ok,
                   log=lambda m: None)
    assert cluster.calls == [] and reg.tags["2"]["status"] == "ready"


def test_only_a_ready_release_is_rolled_out():
    reg, cluster = setup(), FakeCluster()
    with pytest.raises(R.RolloutAborted):
        R.rollout(reg, cluster, 1, check=fake_check(cluster), monitor_check=monitor_ok, log=lambda m: None)  # already production


def board(version=2, done=0, errors=0, mqtt=1):
    return {f'edge_release_info{{semver="1.0.{version}",version="{version}"}}': 1.0,
            "edge_predictions_total": float(done), "edge_errors_total": float(errors),
            "edge_mqtt_connected": float(mqtt)}


def run_check(boards, version=2):
    seq = iter(boards)
    clock = iter(range(0, 1000, 5))
    return R.check_edge(lambda: next(seq), version, window=20, sleep=lambda s: None, clock=lambda: next(clock))


def test_check_needs_fresh_predictions_on_the_intended_release():
    assert run_check([board(done=100), board(done=105), board(done=120)])[0]
    ok, reason = run_check([board(done=100)] * 10)
    assert not ok and "fresh predictions" in reason
    ok, reason = run_check([board(version=1, done=0), board(version=1, done=50)] * 5)
    assert not ok and "instead of v2" in reason


def test_check_fails_on_errors_and_lost_mqtt():
    ok, reason = run_check([board(done=0), board(done=30, errors=2)])
    assert not ok and "failed to produce a prediction" in reason
    ok, reason = run_check([board(mqtt=0, done=0)] * 10)
    assert not ok and reason == "not connected to MQTT"


def test_board_parsing():
    text = ('# HELP x\nedge_predictions_total 89.0\nedge_mqtt_connected 1.0\n'
            'edge_release_info{semver="1.0.0",version="1"} 1.0\n')
    b = R.parse_board(text)
    assert b["edge_predictions_total"] == 89.0 and R.release_on_board(b) == 1
    assert R.version_of("192.168.64.1:5002/rul-edge:v12") == 12
    assert R.version_of("192.168.64.1:5002/rul-edge:v3@sha256:" + "ab" * 32) == 3


def test_edges_get_the_image_by_digest():
    reg, cluster = setup(), FakeCluster()
    R.rollout(reg, cluster, 2, check=fake_check(cluster), monitor_check=monitor_ok, log=lambda m: None)
    assert all(image.endswith("@sha256:" + "0" * 63 + "2") for image in cluster.images.values())


def monitor_board(role="shadow", version=2, step=100):
    return {f'fleet_monitor_release_info{{role="{role}",semver="1.0.{version}",version="{version}"}}': 1.0,
            f'fleet_monitor_decided_step{{role="{role}"}}': float(step)}


def run_monitor_check(boards, role="shadow", version=2):
    seq, clock = iter(boards), iter(range(0, 1000, 5))
    return R.check_monitor(lambda: next(seq), role, version, window=20, sleep=lambda s: None, clock=lambda: next(clock))


def test_monitor_check_needs_the_release_monitor_deciding_on_fresh_data():
    assert run_monitor_check([monitor_board(step=100), monitor_board(step=104)])[0]
    ok, reason = run_monitor_check([monitor_board(step=100)] * 10)
    assert not ok and "new time steps" in reason
    ok, reason = run_monitor_check([monitor_board(version=1)] * 10)
    assert not ok and reason == "no shadow monitor of v2 loaded"
