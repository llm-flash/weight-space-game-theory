import pytest

from wsom import kuhn


def test_twelve_info_states():
    assert len(kuhn.INFO_KEYS) == 12
    assert kuhn.info_tensors().shape == (12, 11)


def test_nash_value_and_exploitability():
    n = kuhn.nash_table()
    assert kuhn.seat_value(n, n, 0) == pytest.approx(-1 / 18)
    assert kuhn.payoff(n, n) == pytest.approx(0.0, abs=1e-12)
    for a in (0.0, 0.1, 1 / 3):
        assert kuhn.exploitability(kuhn.nash_table(a)) == pytest.approx(0.0, abs=1e-9)


def test_best_response_value_matches_payoff():
    for opp in (kuhn.uniform_table(), {k: 1.0 for k in kuhn.INFO_KEYS}):
        br, v = kuhn.best_response(opp)
        assert kuhn.payoff(br, opp) == pytest.approx(v)
        assert v >= kuhn.payoff(kuhn.nash_table(), opp) - 1e-12


def test_always_bet_known_value():
    # vs always-bet: best responder calls only with Q? no: calls with K always, folds J, and
    # with Q calls (wins vs J). Known BR value is 1/3 per hand, averaged over seats.
    _, v = kuhn.best_response({k: 1.0 for k in kuhn.INFO_KEYS})
    assert v == pytest.approx(1 / 3)


def test_capture():
    assert kuhn.capture(0.2, 0.0, 0.2) == pytest.approx(1)
    assert kuhn.capture(0.0, 0.0, 0.2) == pytest.approx(0)
    assert kuhn.capture(0.1, 0.1, 0.1) is None
