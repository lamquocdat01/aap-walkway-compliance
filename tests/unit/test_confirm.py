from tests.conftest import FRAME_H, FRAME_W, person
from walkway.checker import WalkwayChecker
from walkway.confirm import ViolationConfirmer


def frames(config, xs):
    checker = WalkwayChecker(config)
    return [checker.process([person(7, x)], FRAME_W, FRAME_H) for x in xs]


def test_alert_after_three_frames_and_only_once(config):
    confirmer = ViolationConfirmer("cam-1", confirm_frames=3)
    alerts = [confirmer.update(d) for d in frames(config, [800] * 6)]
    assert [len(a) for a in alerts] == [0, 0, 1, 0, 0, 0]
    assert alerts[2][0].event_type == "walkway_violation" and alerts[2][0].frames_confirmed == 3


def test_count_is_cumulative_across_compliant_frames(config):
    confirmer = ViolationConfirmer("cam-1", confirm_frames=3)
    alerts = [confirmer.update(d) for d in frames(config, [800, 500, 800, 500, 800])]
    assert [len(a) for a in alerts] == [0, 0, 0, 0, 1]


def test_reset_allows_a_new_alert(config):
    confirmer = ViolationConfirmer("cam-1", confirm_frames=1)
    (decisions,) = frames(config, [800])
    assert len(confirmer.update(decisions)) == 1
    assert confirmer.update(decisions) == []
    confirmer.reset()
    assert len(confirmer.update(decisions)) == 1
