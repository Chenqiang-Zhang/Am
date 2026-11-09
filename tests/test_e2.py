import pytest

from eval.crs.e2 import load_questions, match_slots, problems, score, split_of, summarize


def question(include=(), exclude=(), anchors=(), relation=None, max_price=None, unmatched=(), optional=None,
             text="テスト", category="tags", id="q"):
    return {"id": id, "category": category, "text": text,
            "gold": {"include": [list(s) for s in include], "exclude": [list(s) for s in exclude],
                     "anchors": [list(s) for s in anchors], "relation": relation, "max_price": max_price,
                     "unmatched": list(unmatched)},
            "optional": optional or {"include": [], "exclude": []}}


def test_one_id_fills_one_slot_even_when_it_fits_two():
    slots = [["tag:a", "tag:b"], ["tag:a"]]
    assert match_slots(slots, ["tag:a"])[0] == 1
    assert match_slots(slots, ["tag:a", "tag:b"])[0] == 2  # b goes to the first slot so a can fill the second


def test_alternatives_fill_a_slot_and_optional_ids_cost_nothing():
    q = question(include=[["tag:co_op", "tag:online_co_op"], ["tag:survival"]],
                 optional={"include": ["tag:multiplayer"], "exclude": []})
    s = score(q, {"include": ["tag:online_co_op", "tag:survival", "tag:multiplayer"]})
    assert (s["tp"], s["fp"], s["fn"]) == (2, 0, 0)
    assert s["exact"]


def test_an_id_in_the_wrong_field_is_both_extra_and_missing():
    q = question(include=[["tag:adventure"]], exclude=[["tag:horror"]])
    s = score(q, {"include": ["tag:adventure", "tag:horror"]})
    assert s["include"]["fp"] == 1 and s["exclude"]["fn"] == 1
    assert s["f1"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 1))
    assert not s["exact"]


def test_anchors_without_a_relation_count_as_similar():
    q = question(anchors=[["620"]], relation="similar")
    assert score(q, {"anchors": ["620"]})["relation_ok"]
    assert not score(q, {"anchors": ["620"], "relation": "co_played"})["relation_ok"]
    # no anchors on either side: the relation is not asked about
    assert score(question(), {"relation": "co_played"})["relation_ok"]


def test_price_and_ask_back_are_part_of_the_exact_match():
    q = question(include=[["tag:horror"]], max_price=10)
    assert score(q, {"include": ["tag:horror"], "max_price": 10.0})["exact"]
    assert not score(q, {"include": ["tag:horror"]})["exact"]
    q = question(unmatched=["猫"], text="猫のゲーム")
    assert score(q, {"unmatched": ["猫"]})["exact"]
    s = score(q, {})
    assert s["ask_back"] == {"should": True, "did": False} and not s["exact"]
    assert score(question(), {})["f1"] == 1.0


def test_summary_counts_ask_back_and_fields():
    qs = [question(id="a", unmatched=["x"], text="x"), question(id="b", include=[["tag:a"]])]
    scores = [score(qs[0], {"unmatched": ["x"]}), score(qs[1], {"include": ["tag:a"], "unmatched": ["y"]})]
    summary = summarize(scores)
    assert summary["ask_back_recall"] == 1.0
    assert summary["ask_back_precision"] == 0.5
    assert summary["by_field_f1"]["include"] == 1.0


def test_problems_finds_unknown_ids_and_missing_phrases():
    q = question(include=[["tag:nope"]], anchors=[["1"]], unmatched=["猫"], text="犬")
    found = problems([q], {"tag:a"}, set(), {"2"})
    assert any("unknown attribute tag:nope" in f for f in found)
    assert any("unknown appid 1" in f for f in found)
    assert any("not in the text" in f for f in found)
    assert any("anchors without a relation" in f for f in found)


def test_the_frozen_questions_split_a_third_of_each_category_to_dev():
    questions = load_questions()
    split = split_of(questions)
    assert len(questions) == 60
    assert sum(v == "dev" for v in split.values()) == 20
    for category in {q["category"] for q in questions}:
        ids = [q["id"] for q in questions if q["category"] == category]
        assert sum(split[i] == "dev" for i in ids) == round(len(ids) / 3)
