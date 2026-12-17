import json

from eval.crs.report_e4 import judge_key, main_test, model_summary
from eval.crs.run_e4 import Vocabulary, auto_check


class FakeNames:
    games = {"10": {"name": "Portal 2"}, "400": {"name": "Portal"}, "500": {"name": "Half-Life 2"},
             "7": {"name": "Go"}}
    studios = {"valve": "Valve", "ea": "Electronic Arts"}
    tags = {"tag:puzzle": "Puzzle", "tag:action": "Action", "tag:gaming": "Gaming", "tag:soundtrack": "Soundtrack",
            "tag:great_soundtrack": "Great Soundtrack"}
    tags_ja = {"tag:puzzle": "パズル", "tag:action": "アクション", "tag:gaming": "ゲーム", "tag:soundtrack": "BGM",
               "tag:great_soundtrack": "BGMが良い"}
    tag_by_id = {"genre:action": "Action"}


VOCABULARY = Vocabulary(FakeNames())
GAME = {"appid": "10", "name": "Portal 2"}
FACTS = [{"id": "f1", "kind": "studio", "text": "「Portal」と同じ開発元「Valve」が作った", "evidence": 0},
         {"id": "f2", "kind": "tag", "text": "「Puzzle」のタグが付いている（ユーザが求めた条件）", "evidence": 1},
         {"id": "f3", "kind": "anchor_tag", "text": "「Portal」と同じく「BGMが良い」のタグが付いている", "evidence": 2},
         {"id": "f4", "kind": "co_play", "text": "「Portal」を遊んだ人のうち 120 人（42%）が、このゲームも遊んでいる",
          "evidence": 3}]


def check(text):
    return auto_check(text, GAME, FACTS, VOCABULARY)


def test_auto_check_allows_what_the_facts_say_in_other_words():
    # the tag in Japanese, the game's own name, a name ending in ゲーム, words inside a fact, ordinary words
    assert not check("Portal 2 は Portal と同じ Valve が作ったパズルゲームです。")["error"]
    assert not check("BGMも良く、Portal を遊んだ 120 人（42%）が遊んでいます。")["error"]
    assert not check("Go to the game.")["error"]  # short names and ゲーム/Gaming are not names


def test_auto_check_finds_names_and_numbers_the_facts_do_not_have():
    out = check("Half-Life 2 と同じ Electronic Arts のアクションで、200 人が遊んでいます。")
    assert [n["term"] for n in out["names"]] == ["Half-Life 2", "Electronic Arts", "アクション"]
    assert out["numbers"] == ["200"]  # the 2 of Half-Life 2 is part of a name
    assert out["error"]


def row(turn, appid, model, label, auto=False, cited=("f1",), used=("f1",)):
    item = f"{turn}|{appid}|{model}"
    return {"item": item, "turn_key": turn, "layer": "none", "appid": appid, "model": model, "text": "x",
            "cited": list(cited), "facts": FACTS, "call_seconds": 1.0,
            "auto": {"names": [], "numbers": [], "error": auto},
            "judged": {"key": judge_key(item), "label": label, "used": list(used)} if label else None}


def test_report_counts_labels_and_pairs_the_models_by_game():
    a, b = "qwen3.5:9b", "qwen2.5:7b-instruct"
    rows = [row("t1", "1", a, "faithful"), row("t1", "1", b, "added"),
            row("t1", "2", a, "faithful"), row("t1", "2", b, "wrong", auto=True),
            row("t2", "3", a, "added"), row("t2", "3", b, "faithful", cited=("f1", "f2"))]
    summary = model_summary([r for r in rows if r["model"] == b])
    assert summary["faithful"] == round(1 / 3, 4) and summary["wrong"] == round(1 / 3, 4)
    assert summary["auto_vs_hand"] == {"flagged_judged_wrong": 1.0, "wrong_flagged": 1.0}
    assert summary["citation"]["precision"] == round((1 + 1 + 0.5) / 3, 4)
    assert summary["says_key_path"] == 1.0
    test = main_test(rows)
    assert (test["pairs"], test["only_a"], test["only_b"]) == (3, 2, 1)
    assert test["difference"] == round(1 / 3, 4)


def test_load_tells_apart_the_same_dialogue_id_in_two_layers(tmp_path):
    from eval.crs.report_e4 import load

    base = {"item": "G-tier100|p|0|1|10|m", "turn_key": "G-tier100|p|0|1", "appid": "10", "model": "m",
            "text": "x", "cited": [], "facts": FACTS, "call_seconds": 1.0,
            "auto": {"names": [], "numbers": [], "error": False}}
    (tmp_path / "items.jsonl").write_text("\n".join(json.dumps({**base, "layer": layer}) for layer in ("none", "similar")))
    key = judge_key(base["item"])
    (tmp_path / "labels.jsonl").write_text(
        json.dumps({"key": key, "uid": "none|" + base["item"], "label": "faithful", "used": []}) + "\n"
        + json.dumps({"key": key, "uid": "similar|" + base["item"], "label": "wrong", "used": []}) + "\n")
    rows = load(tmp_path)
    assert [(r["turn_key"], r["judged"]["label"]) for r in rows] == [
        ("none|G-tier100|p|0|1", "faithful"), ("similar|G-tier100|p|0|1", "wrong")]
