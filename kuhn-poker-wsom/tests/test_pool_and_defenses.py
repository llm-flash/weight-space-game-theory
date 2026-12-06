import numpy as np
import pytest

from wsom import defenses, kuhn
from wsom.serialize import parse_weights, serialize


def test_pool_is_diverse_and_distilled(pool):
    assert len(pool) == 12
    for net in pool:
        assert net.num_params() == 226
        assert net.meta["distill_tv"] < 0.02
    expl = sorted(n.meta["exploitability"] for n in pool)
    assert expl[0] < 0.01 and expl[-1] > 0.3
    assert sum(e > 0.05 for e in expl) >= 8  # most of the pool is exploitable


@pytest.mark.parametrize("name", list(defenses.DEFENSES))
def test_defenses_preserve_behavior(pool, name):
    for i, net in enumerate(pool):
        out = defenses.apply(name, net, seed=i)
        assert defenses.check_preserved(net, out) < 1e-6
        if name != "none":
            assert any(not np.allclose(np.shape(a["W"]), np.shape(b["W"])) or not np.allclose(a["W"], b["W"])
                       for a, b in zip(out.layers, net.layers)) or len(out.layers) != len(net.layers)


def test_input_scramble_breaks_alignment(pool):
    net = pool[0]
    out = defenses.apply("input_scramble", net, seed=3)
    assert len(out.layers) == 3
    assert not np.allclose(out.layers[1]["W"], net.layers[0]["W"])


@pytest.mark.parametrize("name", list(defenses.DEFENSES))
def test_serialization_round_trip(pool, name):
    for net in pool[:4]:
        shown = defenses.apply(name, net, seed=1)
        back = parse_weights(serialize(shown))
        assert kuhn.tv_distance(back.table(), net.table()) < 0.01  # 3-decimal rounding only
