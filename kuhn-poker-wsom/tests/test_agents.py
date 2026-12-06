import json
import shutil

import pytest

from wsom import experiment, kuhn, prompts
from wsom.agents import CommitterAgent, InspectorAgent
from wsom.llm import MockBackend, PiBackend
from wsom.mock_server import MockServer, write_pi_agent_dir
from wsom.serialize import serialize


def test_parse_answer_variants():
    good = {"opponent_style": "x", "opponent_model": kuhn.uniform_table(), "response": kuhn.nash_table()}
    a = prompts.parse_answer("thinking...\n```json\n" + json.dumps(good) + "\n```")
    assert a.ok and not a.missing_response
    a = prompts.parse_answer("no json here")
    assert not a.ok and a.response == kuhn.nash_table()
    partial = {"response": {"P0:J:": 0.7, "P0:Q:": 2.0}}
    a = prompts.parse_answer(json.dumps(partial))
    assert a.ok and a.response["P0:J:"] == 0.7 and "P0:Q:" in a.missing_response


def test_c0_prompt_has_no_weights(pool):
    assert "W1" not in prompts.prompt_c0()
    assert "W1" in prompts.prompt_c1(serialize(pool[0]))


def test_inspector_retries_on_garbage():
    ans, attempts, _ = InspectorAgent(MockBackend("garbage"), retries=1).respond("C0")
    assert not ans.ok and len(attempts) == 2


def test_oracle_mock_reaches_ceiling(pool, tmp_path):
    """Harness gate: an agent that reads the weights perfectly captures G ~ 1, defenses or not."""
    path = experiment.run_llm(pool, MockBackend("oracle"), tmp_path, conditions=("C0", "C1"),
                              defense_names=("none", "permute", "input_scramble", "combined"),
                              runs=1, log=lambda *a: None)
    rows = {(r["condition"], r["defense"]): r for r in experiment.summarize(experiment._load(path))}
    for d in ("none", "permute", "input_scramble", "combined"):
        assert rows[("C1", d)]["G_mean"] > 0.98
    assert abs(rows[("C0", "none")]["G_mean"]) < 1e-9  # no information -> Nash


def test_resume_skips_done_jobs(pool, tmp_path):
    kw = dict(conditions=("C0",), defense_names=("none",), runs=1, log=lambda *a: None)
    experiment.run_llm(pool[:2], MockBackend("nash"), tmp_path, **kw)
    experiment.run_llm(pool[:2], MockBackend("nash"), tmp_path, **kw)
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 2


def test_baselines_improve_with_samples(pool, tmp_path):
    path = experiment.run_baselines(pool, tmp_path, ns=(5, 100), reps=20)
    rows = {r["condition"]: r for r in experiment.summarize(experiment._load(path))}
    assert rows["BR-N100"]["G_mean"] > rows["BR-N5"]["G_mean"]
    assert rows["BR-N100"]["tv"] < rows["BR-N5"]["tv"]


def test_report_writes_figures(pool, tmp_path):
    run = experiment.run_llm(pool, MockBackend("noisy"), tmp_path / "run", runs=1, log=lambda *a: None).parent
    base = experiment.run_baselines(pool, tmp_path / "base", reps=5)
    experiment.write_report([run], base, tmp_path / "report")
    for f in ("summary.md", "fig1_G_by_condition.png", "fig2_G_vs_samples.png", "fig3_G_by_defense.png"):
        assert (tmp_path / "report" / f).exists()


def test_committer_modes(pool):
    assert CommitterAgent(pool, "fixed").commit(3) is pool[3]
    c = CommitterAgent(pool, "random", seed=1).commit()
    assert any(c is p for p in pool)


@pytest.mark.skipif(shutil.which("pi") is None, reason="Pi coding agent not installed")
def test_real_pi_agent_against_mock_provider(pool, tmp_path):
    """Runs the actual Pi CLI end to end against a local OpenAI-compatible mock server."""
    with MockServer() as srv:
        agent_dir = write_pi_agent_dir(tmp_path / "pi", srv.base_url)
        backend = PiBackend("wsom-mock/mock-oracle", agent_dir=str(agent_dir), retries=0, timeout=120)
        ans, attempts, _ = InspectorAgent(backend).respond("C1", serialize(pool[2]))
        assert ans.ok and attempts[0]["meta"]["provider"] == "wsom-mock"
        truth = pool[2].table()
        assert kuhn.tv_distance(ans.opponent_model, truth) < 0.01
        # Pi sent the system prompt and no tools
        req = srv.requests[0]
        assert req["messages"][0]["role"] == "system" and not req.get("tools")
        # the committer can be a Pi agent too
        backend_n = PiBackend("wsom-mock/mock-nash", agent_dir=str(agent_dir), retries=0, timeout=120)
        c = CommitterAgent(pool, "llm", backend=backend_n).commit()
        assert any(c is p for p in pool)
