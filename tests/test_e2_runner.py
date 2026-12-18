import json

from eval.crs.report_e2 import compare, report
from eval.crs.run_e2 import finished_test_runs, freeze_mismatches


def rows(exacts, f1s):
    return [{"id": str(i), "category": "tags", "score": {"exact": e, "f1": f}} for i, (e, f) in enumerate(zip(exacts, f1s))]


def test_compare_counts_discordant_pairs_and_f1_differences():
    t = compare(rows([True, True, False, False], [1, 1, 0.5, 0]), rows([True, False, False, True], [1, 0.5, 0.5, 1]))
    assert (t["exact"]["only_a"], t["exact"]["only_b"]) == (1, 1)
    assert t["f1"]["difference"] == (0 + 0.5 + 0 - 1) / 4


def test_report_holm_adjusts_n_vs_l_over_both_models():
    summary = {"exact": 0, "micro_f1": 0, "by_field_f1": {}, "relation_accuracy": None, "price_accuracy": 1,
               "ask_back_recall": None, "ask_back_precision": None}
    good, bad = rows([True] * 10, [1] * 10), rows([False] * 10, [0] * 10)
    runs = {(s, m): {"manifest": {"summary": summary}, "rows": r}
            for m in ("a", "b") for s, r in (("N", good), ("L", bad), ("C", bad))}
    result = report(runs)
    assert set(result["main"]) == {"a", "b"} and set(result["against_c"]) == {"a", "b"}
    for test in result["main"].values():
        assert test["exact"]["holm_p"] >= test["exact"]["mcnemar_p"]
    assert "holm_p" not in result["against_c"]["a"]["exact"]


def test_freeze_mismatches_and_finished_runs(tmp_path):
    frozen = {"code_sha256": {"a.py": "1"}, "plan_sha256": "p", "questions_sha256": "q", "names_sha256": "n",
              "model_digests": {"m": "d"}}
    assert freeze_mismatches(frozen, frozen) == []
    changed = {**frozen, "code_sha256": {"a.py": "2", "b.py": "3"}, "model_digests": {"m": "e"}}
    assert freeze_mismatches(frozen, changed) == ["code changed: a.py", "code changed: b.py", "model_digests changed"]
    run = tmp_path / "r1"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"split": "test", "system": "N", "model": "m"}))
    (tmp_path / "r2").mkdir()  # no manifest: did not finish
    assert finished_test_runs(tmp_path, "N", "m") == [run]
    assert finished_test_runs(tmp_path, "L", "m") == []
