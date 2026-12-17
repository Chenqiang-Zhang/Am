import json

from app.api.chat_evidence import MAX_ANCHOR_TAGS, Explainer, facts
from app.api.chat_state import ChatState
from app.api.dialogue import DialogueEngine, DialogueRequest
from app.api.dialogue_view import Names
from tests.test_dialogue import CATALOG, FakeRetriever, NamesReader


def candidate(appid="10", name="Portal 2", evidence=None, checks=None, price=9.99):
    return {"appid": appid, "name": name, "price": price, "evidence": evidence or [], "checks": checks or []}


PORTAL = {"appid": "400", "name": "Portal"}
EVIDENCE = [
    {"path": "tag", "label": "パズル", "share": 1.0},
    {"path": "anchor_tag", "label": "一人称", "share": 2.1, "anchor": PORTAL},
    {"path": "studio", "label": "Valve", "share": 3.0, "anchor": PORTAL},
    {"path": "co_play", "label": "", "share": 0.42, "anchor": PORTAL, "count": 120},
]
CHECKS = [
    {"kind": "include", "attribute": {"key": "tag:puzzle", "kind": "tag", "label": "パズル"}, "ok": True},
    {"kind": "include", "attribute": {"key": "tag:co_op", "kind": "tag", "label": "協力プレイ"}, "ok": False},
    {"kind": "exclude", "attribute": {"key": "tag:horror", "kind": "tag", "label": "ホラー"}, "ok": True},
    {"kind": "budget", "min": None, "max": 20.0, "ok": True},
]


def test_facts_put_graph_paths_first_and_keep_their_evidence_index():
    out = facts(candidate(evidence=EVIDENCE, checks=CHECKS))
    assert [f["id"] for f in out] == [f"f{i}" for i in range(1, len(out) + 1)]
    assert [f["kind"] for f in out] == ["studio", "co_play", "anchor_tag", "tag", "unmet", "exclude", "budget"]
    assert [f["evidence"] for f in out] == [2, 3, 1, 0, None, None, None]
    assert out[0]["text"] == "「Portal」と同じ開発元「Valve」が作った"
    assert out[1]["text"] == "「Portal」を遊んだ人のうち 120 人（42%）が、このゲームも遊んでいる"
    assert "協力プレイ" in out[4]["text"] and "合わない" in out[4]["text"]
    assert out[6]["text"] == "価格は $9.99 で、ユーザの予算に合う"
    # a wanted tag the game has is said once, from the evidence, not again from the checks
    assert sum("パズル" in f["text"] for f in out) == 1


def test_facts_cap_shared_tags_and_say_free_games_in_english():
    many = [{"path": "anchor_tag", "label": f"Tag {i}", "share": 1.0, "anchor": PORTAL} for i in range(10)]
    out = facts(candidate(evidence=many, checks=[CHECKS[3]], price=0.0), lang="en")
    assert sum(f["kind"] == "anchor_tag" for f in out) == MAX_ANCHOR_TAGS
    assert out[-1]["text"] == "free to play (within the user's budget)"
    assert facts(candidate()) == []


class FakeComplete:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def __call__(self, messages, schema):
        self.calls.append((messages, schema))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_explainer_writes_the_top_games_in_one_call_and_drops_unknown_fact_ids():
    games = [candidate(appid=str(i), name=f"Game {i}", evidence=EVIDENCE[:1]) for i in range(5)]
    games[1] = candidate(appid="1", name="Game 1")  # no facts: nothing to say, not sent
    complete = FakeComplete({"g0": {"text": " パズルのタグが付いています。 ", "facts": ["f1", "f9", "x", "f1"]},
                             "g1": {"text": "", "facts": []}})
    out = Explainer(complete, top=3).explain(games)
    assert len(complete.calls) == 1
    messages, schema = complete.calls[0]
    assert schema["required"] == ["g0", "g1"]  # games 0 and 2; game 1 had no facts, 3 and 4 are past the top
    assert "g0: Game 0" in messages[1]["content"] and "g1: Game 2" in messages[1]["content"]
    assert "Game 1" not in messages[1]["content"]
    assert out == {"0": {"text": "パズルのタグが付いています。", "facts": ["f1"], "all_facts": facts(games[0])}}


def test_explainer_gives_nothing_when_the_llm_fails():
    games = [candidate(evidence=EVIDENCE)]
    assert Explainer(FakeComplete(OSError("down"))).explain(games) == {}
    assert Explainer(FakeComplete([])).explain(games) == {}
    assert Explainer(FakeComplete({})).explain([candidate()]) == {}


def test_engine_puts_reasons_on_the_top_cards_and_logs_them(tmp_path):
    complete = FakeComplete({"g0": {"text": "ホラーではありません。", "facts": ["f1"]},
                             "g1": {"text": "これもホラーではありません。", "facts": ["f1"]}})
    engine = DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader(), tag_names_ja=tmp_path / "none.json"),
                            lambda appids: {}, None, mode="tier", log_root=tmp_path,
                            explainer=Explainer(complete, top=2))
    response = engine.turn(DialogueRequest(state=ChatState(exclude=["tag:horror"])))
    cards = response["turn"]["candidates"]
    assert cards[0]["explanation"]["text"] == "ホラーではありません。"
    assert cards[0]["explanation"]["all_facts"][0]["kind"] == "exclude"
    assert cards[1]["explanation"]["facts"] == ["f1"]
    assert all(card["explanation"] is None for card in cards[2:])
    log = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).open()]
    assert set(log[0]["explanations"]) == {cards[0]["appid"], cards[1]["appid"]}
    assert "explain_seconds" in log[0]


def test_engine_without_an_explainer_leaves_the_reason_to_the_screen(tmp_path):
    engine = DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader(), tag_names_ja=tmp_path / "none.json"),
                            lambda appids: {}, None, mode="tier", log_root=None)
    response = engine.turn(DialogueRequest(state=ChatState()))
    assert all(card["explanation"] is None for card in response["turn"]["candidates"])


def test_facts_say_small_co_play_shares_as_under_one_percent_and_drop_repeated_names():
    evidence = [{"path": "co_play", "label": "", "share": 0.004, "anchor": PORTAL, "count": 17},
                {"path": "anchor_tag", "label": "ストラテジー", "share": 2.0, "anchor": PORTAL},
                {"path": "anchor_tag", "label": "ストラテジー", "share": 1.0, "anchor": PORTAL}]
    out = facts(candidate(evidence=evidence))
    assert out[0]["text"] == "「Portal」を遊んだ人のうち 17 人（1%未満）が、このゲームも遊んでいる"
    assert [f["kind"] for f in out] == ["co_play", "anchor_tag"]
