import json

from eval.crs.report_b import report, run_report
from eval.crs.run_e1 import finished_test_runs
from eval.crs.utterance import TEMPLATES, clean_title, load_tag_names, opening_text

NAMES = {"tag:a": "エー", "tag:b": "ビー"}


def test_opening_text_states_both_tags_and_the_game_and_depends_on_the_seed():
    texts = {opening_text("p", seed, ["tag:a", "tag:b"], NAMES, "Portal™ 2", "same_developer") for seed in range(20)}
    assert all("エー" in t and "ビー" in t and "Portal 2" in t for t in texts)
    assert len(texts) == len(TEMPLATES["same_developer"])
    assert opening_text("p", 0, ["tag:a", "tag:b"], NAMES) in {t.format(a="エー", b="ビー", game="") for t in TEMPLATES[None]}
    assert clean_title("Ys I &amp; II Chronicles+") == "Ys I & II Chronicles+"


def test_every_tag_group_has_a_japanese_name():
    names = load_tag_names()
    assert len(names) >= 374 and all(names.values())


def dialogue(group, player, mode, success_turn, exact=True):
    return {"group": group, "player_id": player, "seed": 0, "opening_mode": mode, "success_turn": success_turn,
            "hdcg": 0.0, "parse_exact": exact if mode == "parsed" else None}


def test_report_compares_g_and_v_on_parsed_openings_and_the_cost_of_parsing():
    dialogues = []
    for player in "abcdefghij":
        dialogues += [dialogue("G", player, "parsed", 2), dialogue("G", player, "exact", 1),
                      dialogue("V-entropy", player, "parsed", None), dialogue("V-entropy", player, "exact", 3)]
    r = run_report(dialogues)
    assert r["main"]["G vs V-entropy"]["mean"] == 1.0
    assert r["cost"]["G"]["mean"] == 0.0 and r["rates"]["G"]["parsed"]["SR@1"] == 0.0
    both = report({"x": {"dialogues": dialogues, "manifest": {}}, "y": {"dialogues": dialogues, "manifest": {}}})
    t = both["x"]["main"]["G vs V-entropy"]
    assert t["holm_p"] >= t["wilcoxon_p"]


def test_with_g_tier_the_main_pairs_are_g_tier_against_g_and_v_holm_adjusted_together():
    dialogues = []
    for player in "abcdefghij":
        for mode in ("parsed", "exact"):
            dialogues += [dialogue("G-tier100", player, mode, 1), dialogue("G", player, mode, 1 if mode == "exact" else None),
                          dialogue("V-entropy", player, mode, None)]
    r = run_report(dialogues)
    assert set(r["main"]) == {"G-tier100 vs G", "G-tier100 vs V-entropy"}
    assert r["main"]["G-tier100 vs G"]["mean"] == 1.0 and r["exact_opening"]["G-tier100 vs G"]["mean"] == 0.0
    both = report({"x": {"dialogues": dialogues, "manifest": {}}, "y": {"dialogues": dialogues, "manifest": {}}})
    single = report({"x": {"dialogues": dialogues, "manifest": {}}})
    assert both["x"]["main"]["G-tier100 vs G"]["holm_p"] > single["x"]["main"]["G-tier100 vs G"]["holm_p"]


def test_finished_runs_are_told_apart_by_parse_model(tmp_path):
    for name, model in (("r1", "m1"), ("r2", None)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text(json.dumps({"split": "test", "layer": "none",
                                                                    "parse_model": model}))
    assert finished_test_runs(tmp_path, "none", "m1") == [tmp_path / "r1"]
    assert finished_test_runs(tmp_path, "none") == [tmp_path / "r2"]
    assert finished_test_runs(tmp_path, "none", "m2") == []
