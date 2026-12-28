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
    response = engine.turn(DialogueRequest(state=ChatState(exclude=["tag:horror"]), card={"appid": "3", "action": "reject"}))
    cards = response["turn"]["candidates"]
    assert response["turn"]["reply"] == {"intro": "条件に合うゲームは23件あります。", "ask": None}  # counts are the program's
    assert any("- ユーザの操作：「Game 3」は違うと言った" in call[0][1]["content"] for call in complete.calls)
    assert cards[0]["explanation"]["text"] == "ホラーではありません。"
    assert cards[0]["explanation"]["all_facts"][0]["kind"] == "exclude"
    assert cards[1]["explanation"]["facts"] == ["f1"]
    assert all(card["explanation"] is None for card in cards[2:])
    log = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).open()]
    assert set(log[0]["explanations"]) == {cards[0]["appid"], cards[1]["appid"]}
    assert "explain_seconds" in log[0]


def test_the_turn_comes_before_its_reasons_and_is_logged_even_if_nobody_waits(tmp_path):
    complete = FakeComplete({"g0": {"text": "ホラーではありません。", "facts": ["f1"]}})
    engine = DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader(), tag_names_ja=tmp_path / "none.json"),
                            lambda appids: {}, None, mode="tier", log_root=tmp_path,
                            explainer=Explainer(complete, top=2))
    request = DialogueRequest(state=ChatState(exclude=["tag:horror"]))
    events = engine.stream(request)
    first = next(events)
    cards = [card["appid"] for card in first["turn"]["candidates"]]
    assert first["turn"]["explaining"] == cards[:2] and first["turn"]["reply"] is not None
    assert not any("g0" in schema["properties"] for _, schema in complete.calls)
    assert all(card["explanation"] is None for card in first["turn"]["candidates"])
    last = list(events)
    assert [set(event["explanations"]) for event in last] == [{cards[0]}]

    events = engine.stream(request)
    next(events)
    events.close()
    log = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).open()]
    assert [set(line["explanations"]) for line in log] == [{cards[0]}, set()]


def test_a_turn_without_reasons_is_one_event(tmp_path):
    engine = DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader(), tag_names_ja=tmp_path / "none.json"),
                            lambda appids: {}, None, mode="tier", log_root=None,
                            explainer=Explainer(FakeComplete({"intro": "", "ask": ""})))
    events = list(engine.stream(DialogueRequest()))
    assert len(events) == 1 and events[0]["turn"]["explaining"] == []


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


TURN = {
    "user": {"text": "協力プレイのホラー、猫", "include": [{"key": "tag:co_op", "label": "協力プレイ"}],
             "exclude": [], "anchors": [], "relation": None, "max_price": None, "unmatched": ["猫"], "answer": None},
    "state": {"include": [{"key": "tag:co_op", "label": "協力プレイ"}], "exclude": [{"key": "tag:zombies", "label": "ゾンビ"}],
              "anchors": [{"appid": "400", "name": "Portal"}], "relation": "similar", "max_price": 20.0,
              "tentative": ["tag:co_op"]},
    "candidates": [candidate(checks=[{"kind": "include", "attribute": {"key": "tag:co_op", "label": "協力プレイ"},
                                      "ok": False, "tentative": True}])],
    "question": {"key": "tag:multiplayer", "kind": "tag", "label": "マルチプレイ"},
    "relax": [],
}


def test_turn_facts_say_what_was_read_the_count_and_the_next_question():
    from app.api.chat_evidence import turn_facts

    lines = turn_facts(TURN, ["「Portal」に似たゲームを求めた"], "ja", total=53, fully_met=20)
    assert lines == [
        "ユーザの発言：「協力プレイのホラー、猫」", "読み取った欲しい条件：協力プレイ", "読み取れなかった言葉：猫",
        "ユーザの操作：「Portal」に似たゲームを求めた", "いまの欲しい条件：協力プレイ", "いまの避けたい条件：ゾンビ",
        "いま基準にしているゲーム：Portal（似ているゲーム）", "いまの予算：$20 まで（約3,000円）",
        "文章から読んだ条件は、まだ確定していない（画面で確定や取り消しができる）",
        "候補のゲーム：53件。上位1件をカードで見せる",
        "そのうち、文章から読んだ条件にすべて合うゲーム：20件（ほかは一部だけ合う）",
        "次に聞くこと：「マルチプレイ」のタグが欲しいか"]


def test_turn_facts_with_no_game_list_what_could_be_dropped():
    from app.api.chat_evidence import turn_facts

    turn = {**TURN, "candidates": [], "question": None, "user": {**TURN["user"], "text": None},
            "relax": [{"kind": "budget", "key": None, "attribute": None, "count": 100, "capped": True},
                      {"kind": "include", "key": "tag:co_op", "attribute": {"label": "協力プレイ"}, "count": 4,
                       "capped": False}]}
    lines = turn_facts(turn, [], "ja")
    assert lines[-3:] == ["合うゲーム：0件", "「予算」を外すと 100件以上", "「協力プレイ」を外すと 4件"]


def test_respond_writes_the_reply_and_the_reasons_with_the_prompt_e4_measured():
    from app.api.chat_evidence import PROMPT

    def complete(messages, schema):
        if "intro" in schema["properties"]:
            return {"intro": " 協力プレイのゲームを探しました。 ", "ask": "マルチプレイは欲しいですか？"}
        assert messages[0]["content"] == PROMPT["ja"]
        return {"g0": {"text": "パズルのタグがあります。", "facts": ["f1"]}}

    out = Explainer(complete).respond([candidate(evidence=EVIDENCE[:1])], ["候補のゲーム：1件"])
    assert out["reply"] == {"intro": "協力プレイのゲームを探しました。", "ask": "マルチプレイは欲しいですか？"}
    assert out["explanations"]["10"]["text"] == "パズルのタグがあります。"
    # no question: an empty ask; no games: still a reply; a failed call: nothing, and the screen keeps its templates
    assert Explainer(FakeComplete({"intro": "x", "ask": ""})).respond([], ["合うゲーム：0件"])["reply"] == \
        {"intro": "x", "ask": None}
    assert Explainer(FakeComplete(OSError())).respond([], []) == {"reply": None, "explanations": {}}
