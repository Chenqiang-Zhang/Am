import asyncio
import json
import time

import pytest

from app.api.dialogue_recommend.explain_games import (MAX_ANCHOR_TAGS, TURN_WORDS, Explainer, facts, misstates, says_none_fit,
                                   written_fields)
from app.api.dialogue_recommend.conversation_state import ChatState
from app.api.dialogue_recommend.engine import DialogueEngine, DialogueRequest
from app.api.dialogue_recommend.screen_view import Names
from tests.dialogue_recommend.test_engine import CATALOG, FakeRetriever, NamesReader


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
    out = dict(Explainer(complete, top=3).explain_parts(games))
    assert len(complete.calls) == 1
    messages, schema = complete.calls[0]
    assert schema["required"] == ["g0", "g1"]  # games 0 and 2; game 1 had no facts, 3 and 4 are past the top
    assert "g0: Game 0" in messages[1]["content"] and "g1: Game 2" in messages[1]["content"]
    assert "Game 1" not in messages[1]["content"]
    assert out == {"0": {"text": "パズルのタグが付いています。", "facts": ["f1"], "all_facts": facts(games[0])}}


def test_explainer_gives_nothing_when_the_llm_fails():
    games = [candidate(evidence=EVIDENCE)]
    assert dict(Explainer(FakeComplete(OSError("down"))).explain_parts(games)) == {}
    assert dict(Explainer(FakeComplete([])).explain_parts(games)) == {}
    assert dict(Explainer(FakeComplete({})).explain_parts([candidate()])) == {}


def test_engine_puts_reasons_on_the_top_cards_and_logs_them(tmp_path):
    complete = FakeComplete({"g0": {"text": "ホラーではありません。", "facts": ["f1"]},
                             "g1": {"text": "これもホラーではありません。", "facts": ["f1"]}})
    engine = DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader()),
                            lambda appids: {}, None, mode="tier", log_root=tmp_path,
                            explainer=Explainer(complete, top=2))
    response = engine.turn(DialogueRequest(state=ChatState(exclude=["tag:horror"]), card={"appid": "3", "action": "reject"}))
    cards = response["turn"]["candidates"]
    assert response["turn"]["reply"] is None  # the fake LLM wrote no intro
    assert any("- ユーザの操作：「Game 3」は違うと言った" in call[0][1]["content"] for call in complete.calls)
    assert cards[0]["explanation"]["text"] == "ホラーではありません。"
    assert cards[0]["explanation"]["all_facts"][0]["kind"] == "exclude"
    assert cards[1]["explanation"]["facts"] == ["f1"]
    assert all(card["explanation"] is None for card in cards[2:])
    log = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).open()]
    assert set(log[0]["explanations"]) == {cards[0]["appid"], cards[1]["appid"]}
    assert "explain_seconds" in log[0]


def streaming(tmp_path, answers, top=2, retriever=None):
    """An engine whose LLM writes its answers three characters at a time; `answers.written` has what it wrote."""
    def stream(messages, schema):
        name = "reply" if "intro" in schema["properties"] else "reasons"
        answers.written.setdefault(name, "")
        text = json.dumps(answers.texts[name], ensure_ascii=False)
        for i in range(0, len(text), 3):
            answers.written[name] += text[i:i + 3]
            yield text[i:i + 3]

    return DialogueEngine(retriever or FakeRetriever(), CATALOG, Names(NamesReader()),
                          lambda appids: {}, None, mode="tier", log_root=tmp_path,
                          explainer=Explainer(None, top=top, stream=stream))


class Answers:
    def __init__(self, reply=None, reasons=None):
        self.texts = {"reply": reply or {"intro": "候補を見つけました。", "ask": "Action は欲しいですか？"},
                      "reasons": reasons or {"g0": {"text": "ホラーでは\"ありません\"。", "facts": ["f1"]},
                                             "g1": {"text": "", "facts": []}}}
        self.written = {}


def logged(tmp_path):
    return [json.loads(line) for path in tmp_path.glob("*.jsonl") for line in path.open()]


NO_HORROR = ChatState(exclude=["tag:horror"])


def test_a_turn_comes_in_parts_each_as_soon_as_it_is_there(tmp_path):
    answers, retriever = Answers(), FakeRetriever()
    parts = streaming(tmp_path, answers, retriever=retriever).stream(DialogueRequest(state=NO_HORROR))
    read = next(parts)
    assert read["event"] == "read" and [item["key"] for item in read["state"]["exclude"]] == ["tag:horror"]
    assert not retriever.states  # what was read is shown before anything is searched

    answer = next(parts)
    turn = answer["response"]["turn"]
    assert answer["event"] == "turn" and answer["asking"] and len(turn["candidates"]) == 10 and turn["question"]
    assert turn["reply"] == {"intro": "候補を見つけました。", "ask": None}
    assert "欲しい" not in answers.written["reply"] and "reasons" not in answers.written  # not waited for
    assert answer["writing"] == [game["appid"] for game in turn["candidates"][:2]]
    assert all(game["explanation"] is None for game in turn["candidates"])

    assert next(parts) == {"event": "ask", "ask": "Action は欲しいですか？"} and "reasons" not in answers.written
    reason = next(parts)
    assert reason["event"] == "reason" and reason["appid"] == answer["writing"][0]
    assert reason["explanation"]["text"] == 'ホラーでは"ありません"。' and "g1" not in answers.written["reasons"]
    assert not logged(tmp_path) and list(parts) == []  # the other game's answer was empty
    (log,) = logged(tmp_path)
    assert set(log["explanations"]) == {reason["appid"]} and log["reply"]["ask"] == "Action は欲しいですか？"


def test_a_turn_that_is_left_is_logged_and_the_model_writes_no_more(tmp_path):
    answers = Answers()
    parts = streaming(tmp_path, answers).stream(DialogueRequest(state=NO_HORROR))
    next(parts), next(parts)
    parts.close()
    (log,) = logged(tmp_path)
    assert log["explanations"] == {} and log["reply"] == {"intro": "候補を見つけました。", "ask": None}
    assert "欲しい" not in answers.written["reply"] and "reasons" not in answers.written


def test_what_the_model_does_not_write_is_not_waited_for(tmp_path):
    # no facts, no reasons; a reply that says no game fits is dropped, and the screen words the question
    answers = Answers(reply={"intro": "合うゲームが見つかりませんでした。", "ask": "Action は欲しいですか？"})
    parts = list(streaming(tmp_path, answers).stream(DialogueRequest(state=ChatState())))
    assert [part["event"] for part in parts] == ["read", "turn"]
    assert not parts[1]["asking"] and parts[1]["writing"] == [] and parts[1]["response"]["turn"]["reply"] is None
    # an empty ask: the screen words the question, too
    parts = list(streaming(tmp_path, Answers(reply={"intro": "x", "ask": ""})).stream(DialogueRequest(state=ChatState())))
    assert parts[1]["asking"] and parts[2] == {"event": "ask", "ask": None}


def test_a_model_that_breaks_off_leaves_what_it_had_written():
    def stream(messages, schema):
        yield '{"g0": {"text": "パズルのタグがあります。", "facts": ["f1"]}, "g1": {"text": "パズ'
        raise OSError("timed out")

    games = [candidate(appid=str(i), evidence=EVIDENCE[:1]) for i in range(2)]
    assert list(dict(Explainer(None, stream=stream).explain_parts(games))) == ["0"]
    assert Explainer(None, stream=stream).reply([]) is None


@pytest.mark.parametrize("size", [1, 2, 7, 1000])
def test_written_fields_reads_json_in_pieces_of_any_size(size):
    answer = {"intro": '「A\\B」{"x": [1, "}"]}\n、です。', "g0": {"text": "a, \"b\": c", "facts": []}, "ask": ""}
    for text in (json.dumps(answer), json.dumps(answer, ensure_ascii=False, indent=2)):
        assert dict(written_fields(text[i:i + size] for i in range(0, len(text), size))) == answer
    assert list(written_fields(["{}"])) == [] and list(written_fields(["no JSON"])) == []


def test_the_api_sends_a_turn_as_lines_and_a_missing_parser_as_an_error(tmp_path):
    from fastapi.testclient import TestClient

    from app.api.dialogue_recommend.engine import get_dialogue_engine
    from app.api.main import app

    app.dependency_overrides[get_dialogue_engine] = lambda: streaming(tmp_path, Answers())
    try:
        client = TestClient(app)  # not entered: the app's shutdown closes the real graph
        body = {"state": NO_HORROR.model_dump(), "dialogue_id": "a"}
        parts = [json.loads(line) for line in client.post("/dialogue/stream", json=body).text.splitlines()]
        assert [part["event"] for part in parts] == ["read", "turn", "ask", "reason"]
        whole = client.post("/dialogue/turn", json=body).json()  # the same turn at once
        assert whole["turn"]["reply"]["ask"] == parts[2]["ask"]
        assert whole["turn"]["candidates"][0]["explanation"] == parts[3]["explanation"]
        whole["turn"]["reply"]["ask"] = whole["turn"]["candidates"][0]["explanation"] = None
        assert whole == parts[1]["response"]
        assert client.post("/dialogue/stream", json={"text": "ホラー"}).status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_a_turn_is_closed_when_the_browser_stops_listening():
    from app.api.main import EventStream

    closed, sent = [], []

    def events():
        try:
            for i in range(300):
                time.sleep(0.01)
                yield {"event": "reason", "appid": str(i)}
        finally:
            closed.append(True)

    async def leave_after_the_second_part():
        gone = asyncio.Event()

        async def send(message):
            sent.append(message)
            if len(sent) == 3:  # the head and two parts
                gone.set()

        async def receive():
            await gone.wait()
            return {"type": "http.disconnect"}

        await EventStream({"event": "turn"}, events())({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        return list(closed)

    assert asyncio.run(leave_after_the_second_part()) == [True] and len(sent) < 10


def test_engine_without_an_explainer_leaves_the_reason_to_the_screen(tmp_path):
    engine = DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader()),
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
    from app.api.dialogue_recommend.explain_games import turn_facts

    lines = turn_facts(TURN, ["「Portal」に似たゲームを求めた"], "ja", total=53, fully_met=20)
    assert lines == [
        "読み取った欲しい条件：協力プレイ",  # the screen says that "猫" was not used: neither it nor the message is here
        "ユーザの操作：「Portal」に似たゲームを求めた", "いまの欲しい条件：協力プレイ", "いまの避けたい条件：ゾンビ",
        "いま基準にしているゲーム：Portal（似ているゲーム）", "いまの予算：$20 まで（約3,000円）",
        "文章から読んだ条件は、まだ確定していない（画面で確定や取り消しができる）",
        "候補のゲーム：53件。上位1件をカードで見せる",
        "そのうち、文章から読んだ条件にすべて合うゲーム：20件（ほかは一部だけ合う）",
        "次に聞くこと：「マルチプレイ」のタグが欲しいか"]
    read = {**TURN, "user": {**TURN["user"], "unmatched": []}}
    assert turn_facts(read, [], "ja")[0] == "ユーザの発言：「協力プレイのホラー、猫」"
    # an offer is worded by the screen too
    offered = turn_facts({**TURN, "offer": {"side": "include", "words": "猫"}}, [], "ja")
    assert not [line for line in offered if line.startswith("次に聞くこと")]


def test_turn_facts_with_no_game_list_what_could_be_dropped():
    from app.api.dialogue_recommend.explain_games import turn_facts

    turn = {**TURN, "candidates": [], "question": None, "user": {**TURN["user"], "text": None},
            "relax": [{"kind": "budget", "key": None, "attribute": None, "count": 100, "capped": True},
                      {"kind": "include", "key": "tag:co_op", "attribute": {"label": "協力プレイ"}, "count": 4,
                       "capped": False}]}
    lines = turn_facts(turn, [], "ja")
    assert lines[-3:] == ["合うゲーム：0件", "「予算」を外すと 100件以上", "「協力プレイ」を外すと 4件"]


def test_the_reply_and_the_reasons_are_two_calls_the_latter_with_the_prompt_e4_measured():
    from app.api.dialogue_recommend.explain_games import PROMPT

    def complete(messages, schema):
        if "intro" in schema["properties"]:
            return {"intro": " 協力プレイのゲームを探しました。 ", "ask": "マルチプレイは欲しいですか？"}
        assert messages[0]["content"] == PROMPT["ja"]
        return {"g0": {"text": "パズルのタグがあります。", "facts": ["f1"]}}

    explainer = Explainer(complete)
    assert explainer.reply(["候補のゲーム：1件"], shown=1) == \
        {"intro": "協力プレイのゲームを探しました。", "ask": "マルチプレイは欲しいですか？"}
    assert dict(explainer.explain_parts([candidate(evidence=EVIDENCE[:1])]))["10"]["text"] == "パズルのタグがあります。"
    # no question: an empty ask; no games: still a reply; a failed call: nothing, and the screen keeps its templates
    assert Explainer(FakeComplete({"intro": "x", "ask": ""})).reply(["合うゲーム：0件"]) == {"intro": "x", "ask": None}
    assert Explainer(FakeComplete(OSError())).reply([]) is None


def test_turn_facts_say_what_a_later_message_took_back_turned_round_and_answered():
    from app.api.dialogue_recommend.explain_games import REPLY_PROMPT, turn_facts

    tag = lambda key, label: {"key": key, "kind": "tag", "label": label}  # noqa: E731
    user = {**TURN["user"], "text": "ゾンビはやっぱり平気、協力はなしで", "include": [tag("tag:zombies", "ゾンビ")],
            "unmatched": [], "removed": [{**tag("tag:horror", "ホラー"), "side": "exclude"}],
            "kept": [{**tag("tag:indie", "インディー"), "side": "include"}, {**tag("tag:war", "戦争"), "side": "exclude"}],
            "reversed": [{**tag("tag:zombies", "ゾンビ"), "now": "include"}, {**tag("tag:co_op", "協力プレイ"), "now": "exclude"}],
            "dropped_anchors": [{"appid": "400", "name": "Portal"}], "cleared_budget": True, "min_price": 5.0,
            "answer": {"question": tag("tag:multiplayer", "マルチプレイ"), "answer": "no", "typed": True}}
    turn = {**TURN, "user": user, "state": {**TURN["state"], "max_price": None, "min_price": 5.0}}
    lines = turn_facts(turn, [], "ja", total=53)
    # which side a condition was on is said: asked "インディー嫌だなんて言った？" about a wanted one, the model wrote that
    # it had been taken off the avoided ones
    assert lines[:11] == [
        "ユーザの発言：「ゾンビはやっぱり平気、協力はなしで」", "ユーザの言葉に合わせて避けたい条件から外した：ホラー（いまは条件にしていない）",
        "前から欲しい条件で、変えていない：インディー", "前から避けたい条件で、変えていない：戦争",
        "避ける条件から欲しい条件に変えた：ゾンビ", "欲しい条件から避ける条件に変えた：協力プレイ", "基準のゲームから外した：Portal",
        "予算の条件を改めた", "読み取った欲しい条件：ゾンビ", "読み取った予算：$5 より上",
        "ユーザの答え（文章から読んだ）：「マルチプレイ」→ いいえ"]
    assert "いまの予算：$5 より上" in lines and not any("まで" in line for line in lines if "予算" in line)
    lines = turn_facts(turn, [], "en", total=53)
    assert lines[1:11] == [
        "Dropped from the conditions to avoid as the user said: ホラー (no longer conditions)",
        "Wanted all along, unchanged: インディー", "Avoided all along, unchanged: 戦争",
        "Changed from avoided to wanted: ゾンビ", "Changed from wanted to avoided: 協力プレイ",
        "No longer searching from: Portal", "Changed the budget", "Wanted conditions read: ゾンビ",
        "Budget read: more than $5", 'The user\'s answer (read from text): "マルチプレイ" -> no']
    assert "Budget now: more than $5" in lines
    # a budget that went, with none in its place
    gone = {**turn, "user": {**user, "min_price": None}, "state": {**turn["state"], "min_price": None}}
    assert "予算の条件を外した" in turn_facts(gone, [], "ja") and "Dropped the budget" in turn_facts(gone, [], "en")
    # a complaint that left the budget as it was: without this line the reply took its amount for the budget
    kept = {**TURN["user"], "unmatched": [], "kept_budget": True}
    ja0, en0 = "この発言は予算の変更ではない（出てきた金額は予算ではない）。", "This message does not change the budget (an amount in it is not one). "
    for most, least, ja, en in (
            (10.0, None, ja0 + "前からの予算のまま：$10 まで（約1,500円）", en0 + "It is still up to $10"),
            (None, 5.0, ja0 + "前からの予算のまま：$5 より上", en0 + "It is still more than $5"),
            (None, None, "この発言は予算の希望ではない（出てきた金額は予算ではない）。予算の条件は前からない",
             "This message asks for no budget (an amount in it is not one). There was none before either")):
        same = {**TURN, "user": kept, "state": {**TURN["state"], "max_price": most, "min_price": least}}
        assert ja in turn_facts(same, [], "ja") and en in turn_facts(same, [], "en")
        silent = {**same, "user": {**kept, "kept_budget": False}}
        assert ja not in turn_facts(silent, [], "ja") and en not in turn_facts(silent, [], "en")
    # no answer read to the question on screen; a message that could not be read
    unanswered = {**TURN["user"], "unmatched": [], "unanswered": tag("tag:multiplayer", "マルチプレイ")}
    assert "質問「マルチプレイ」への答えは読み取らなかった" in turn_facts({**TURN, "user": unanswered}, [], "ja")
    # with words the screen says it could not use, that is left out: the reply took the question for them
    both = {**unanswered, "unmatched": ["猫"]}
    assert not any("読み取らなかった" in line for line in turn_facts({**TURN, "user": both}, [], "ja"))
    unread = {**TURN["user"], "include": [], "unmatched": [], "fallback": True}
    assert turn_facts({**TURN, "user": unread}, [], "en")[:2] == [
        'The user said: "協力プレイのホラー、猫"', "Could not read this message; the conditions are unchanged"]
    for words in ("「条件から外した」", "「答えは読み取らなかった」", "「うまく読み取れなかった」", "「変えていない」"):
        assert words in REPLY_PROMPT["ja"]
    for words in ("dropped or changed", "no answer to the question was read", "could not be read", "all along"):
        assert words in REPLY_PROMPT["en"]
    assert "読み違え" not in REPLY_PROMPT["ja"] and "misread" not in REPLY_PROMPT["en"]


@pytest.mark.parametrize("intro", [
    "承知いたしました。避けるべき条件は 2D です。今回は合うゲームが見つかりませんでした。", "条件に合うゲームはありませんでした。",
    "合うゲームは０件です。", "該当するゲームはございません。", "条件に合うものはありません。", "I couldn't find any games.",
    "No games fit these conditions.", "Sorry, none of them match.",
])
def test_says_none_fit(intro):
    assert says_none_fit(intro)


@pytest.mark.parametrize("intro", [
    "2D は条件から外しました。上位10件をご覧ください。", "申し訳ございません、2D は条件から外しました。", "候補は1,000件以上あります。",
    "「猫」に合うタグは見つかりませんでした。協力プレイのゲームを100件見つけました。", "避けたい条件はありません。候補は50件です。",
    "I couldn't find a tag for cat. Here are 10 games.", "I've dropped 2D. There are 1000 or more games.",
    # what the facts say when no game meets every tentative condition (turn_facts "full"), which the prompt asks for
    "すべての条件に合うゲームは0件でしたが、一部だけ合うゲームを10件見つけました。", "合うゲームは 1000 件以上、一部だけ合うゲームはありません。",
    "No game meets every condition read from your text, but 10 meet some of them.",
    # about conditions, or an apology (qwen3.5:9b, on a correction)
    "新しく読み取れた条件はありませんでした。候補は1000件以上です。", "避けたい条件はありませんでした。",
    "ご指摘ありがとうございます。申し訳ありませんでした、2D を外しました。",
])
def test_says_none_fit_leaves_other_sentences(intro):
    assert not says_none_fit(intro)


def test_a_reply_saying_no_game_fits_is_dropped_while_games_are_shown():
    complete = FakeComplete({"intro": "承知いたしました。今回は合うゲームが見つかりませんでした。", "ask": "アドベンチャーは欲しいですか？"})
    # games shown: the screen's template says how many; none shown: the reply is right
    assert Explainer(complete).reply(["候補のゲーム：1000件以上"], shown=1) is None
    assert Explainer(complete).reply(["合うゲーム：0件"]) == \
        {"intro": "承知いたしました。今回は合うゲームが見つかりませんでした。", "ask": "アドベンチャーは欲しいですか？"}
    assert Explainer(complete).reply(["候補のゲーム：1000件以上"], "ja", shown=10) is None


@pytest.mark.parametrize("intro, left", [
    # written over ten games after "インディー嫌だなんて言った？": the first half answers the user
    ("インディーは引き続き希望条件として残しますね。今回は 1000 件中、条件に合うゲームが見つかりませんでした。",
     "インディーは引き続き希望条件として残しますね。"),
    ("2D のゲームを探します。協力プレイは条件のままです。", "協力プレイは条件のままです。"),
    ("申し訳ありません。合うゲームが見つかりませんでした。", None), ("2D のゲームを探しますね。", None),
    ("Indie stays as it was. Unfortunately I had trouble. I couldn't find any games.", "Indie stays as it was."),
    ("協力プレイは条件のままです。申し訳ありません、猫は使えませんでした。", "協力プレイは条件のままです。申し訳ありません、猫は使えませんでした。"),
])
def test_only_the_wrong_sentence_of_a_reply_is_left_out(intro, left):
    reply = Explainer(FakeComplete({"intro": intro, "ask": ""})).reply([], shown=10, avoided=["2D"])
    assert reply == (left and {"intro": left, "ask": None})


def test_no_game_meets_every_condition_only_when_the_facts_count_those():
    complete = FakeComplete({"intro": "インディー要素を外しました。1000 件中、すべて条件を満たすものは見つかりませんでした。", "ask": ""})
    # written over ten games that meet them all
    assert Explainer(complete).reply(["候補のゲーム：1000件以上。上位10件をカードで見せる"], shown=10)["intro"] == "インディー要素を外しました。"
    full = TURN_WORDS["ja"]["full"].format(count=0, more="")
    assert Explainer(complete).reply(["候補のゲーム：80件", full], shown=10)["intro"].endswith("見つかりませんでした。")


def test_engine_tells_the_reply_what_a_later_message_dropped_and_drops_a_contradicting_sentence(tmp_path):
    from app.api.dialogue_recommend.read_message.next_message import ContextReading
    from tests.dialogue_recommend.test_engine import FakeParse, changes

    def complete(messages, schema):
        complete.facts = messages[1]["content"]
        return {"intro": "Action を条件から外しました。合うゲームは見つかりませんでした。", "ask": "協力プレイは欲しいですか？"}

    def context(state, pending, text, lang):
        after = state.model_copy(update={"exclude": [], "asked": state.asked + ["tag:action"]})
        return ContextReading(state=after, changes=changes(removed=["tag:action"]))

    engine = DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader()),
                            lambda appids: {}, lambda text: FakeParse(), mode="tier", log_root=None,
                            explainer=Explainer(complete, top=0), context=context)
    state = ChatState(exclude=["tag:action"], turn=1, pending="tag:co_op",
                      recent=[{"user": "動きの速いのは苦手", "read": {"exclude": ["tag:action"]}, "asked": "tag:co_op"}])
    response = engine.turn(DialogueRequest(state=state, text="苦手とは言ってないけど？"))
    assert "- ユーザの言葉に合わせて避けたい条件から外した：Action（いまは条件にしていない）" in complete.facts
    assert "- 質問「Co-op」への答えは読み取らなかった" in complete.facts and "いまの避けたい条件" not in complete.facts
    assert response["turn"]["candidates"] and response["turn"]["reply"]["intro"] == "Action を条件から外しました。"


@pytest.mark.parametrize("intro, avoided", [
    ("2D のゲームで 1000 件以上見つかりました。", ["2D"]), ("2D の条件で絞り込みました。", ["2D"]),
])
def test_misstates(intro, avoided):
    assert misstates(intro, avoided)


@pytest.mark.parametrize("intro, avoided", [
    ("2D を避けたゲームが 1000 件見つかりました。", ["2D"]), ("2D 以外のゲームを探します。", ["2D"]),
    ("協力プレイできるホラーゲームを 63 件見つけました。", ["アクション"]),
])
def test_misstates_leaves_other_replies(intro, avoided):
    assert not misstates(intro, avoided)


def test_the_reply_is_written_without_the_words_the_screen_reports(tmp_path):
    """The screen says that no tag was found for "3Dゲーム": the LLM, which claimed to have understood, does not see it."""
    from tests.dialogue_recommend.test_engine import FakeParse

    def complete(messages, schema):
        complete.facts = messages[1]["content"]
        return {"intro": "候補を 30 件見つけました。", "ask": "Action は欲しいですか？"}

    engine = DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader()),
                            lambda appids: {}, lambda text: FakeParse(unmatched=["3Dゲーム"]), mode="tier", log_root=None,
                            explainer=Explainer(complete, top=0))
    response = engine.turn(DialogueRequest(text="3Dゲームはどうも苦手でね"))
    assert "3D" not in complete.facts and "候補のゲーム" in complete.facts
    assert response["turn"]["reply"]["intro"] == "候補を 30 件見つけました。"
    assert response["turn"]["user"]["unmatched"] == ["3Dゲーム"]  # the screen says so


def test_a_declined_offer_is_told_without_its_tag():
    """With "「2D」→ どちらでもいい" the reply to "いや、いいです" began "2D のパズルゲームですね"."""
    from app.api.dialogue_recommend.explain_games import turn_facts

    answer = {"question": {"key": "tag:2d", "kind": "tag", "label": "2D"}, "answer": "no_preference", "typed": True}
    user = {**TURN["user"], "text": "いや、いいです", "unmatched": []}
    lines = turn_facts({**TURN, "user": {**user, "answer": {**answer, "offer": True}}}, [], "ja")
    assert "ユーザは、いまの条件のままでいいと言った" in lines and not any("2D" in line for line in lines)
    assert any("「2D」→" in line for line in turn_facts({**TURN, "user": {**user, "answer": answer}}, [], "ja"))
    taken = {**answer, "answer": "yes", "offer": True}
    assert any("「2D」→" in line for line in turn_facts({**TURN, "user": {**user, "answer": taken}}, [], "ja"))


@pytest.mark.parametrize("written, kept", [
    ("条件を確認しました。まずは、お好みのジャンルについて教えていただけますか？", "条件を確認しました。"),
    ("There are 80 games under $6.67 now. Do you like puzzles?", "There are 80 games under $6.67 now."),
    ("予算は $5.5 以下ですね！80 件あります。", "予算は $5.5 以下ですね！80 件あります。"),
])
def test_the_intro_asks_nothing(written, kept):
    assert Explainer(FakeComplete({"intro": written, "ask": ""})).reply(["候補のゲーム：80件"], shown=10)["intro"] == kept


def test_an_intro_that_only_asks_is_no_reply():
    assert Explainer(FakeComplete({"intro": "どんなジャンルが好きですか？", "ask": ""})).reply([], shown=10) is None


def test_a_count_the_model_left_open_is_not_shown():
    from app.api.dialogue_recommend.explain_games import _true_part

    intro = "予算を$20までとしました。条件に合うゲームは、すべて合うものが〇件、一部だけ合うものが△件です。"
    assert _true_part(intro, 10, [], True) == "予算を$20までとしました。"
    assert _true_part("条件に合うゲームは 〇〇件です。", 10, [], True) == ""
    assert _true_part("合うゲームは 379 件です。", 10, [], True) == "合うゲームは 379 件です。"
