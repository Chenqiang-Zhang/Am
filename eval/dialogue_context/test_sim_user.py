"""Unit tests of the typed-dialogue simulated user (sim_user.py) and its metrics (report_dialogues.py), with a fake
engine and no LLM or graph.

    python -m pytest eval/dialogue_context/test_sim_user.py -q
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for entry in (str(HERE.parents[1]), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import subprocess  # noqa: E402

import pytest  # noqa: E402

import report_dialogues  # noqa: E402
import run_dialogues  # noqa: E402
import sim_user  # noqa: E402
from eval.crs.constraints import GameFacts  # noqa: E402
from eval.crs.simulator import Target, opening_tags  # noqa: E402
from eval.crs.utterance import TEMPLATES  # noqa: E402
from sim_user import Bank, Intent, SimulatedUser, UserProfile, run_dialogue, understanding  # noqa: E402

# the format's own example, plus three more tags
BANK_DATA = {
    "version": 1,
    "tags": {
        "tag:horror": {"label": "ホラー", "noun": ["ホラー", "ホラーゲーム"], "want_direct": ["ホラーがいい", "ホラー系やりたい"],
                       "want_indirect": ["ゾクゾクするのがやりたい", "怖いの好きなんだよね"],
                       "avoid_direct": ["ホラーは無しで", "ホラーはやりたくない"],
                       "avoid_indirect": ["怖いのは無理", "ビビりなんで怖いのはちょっと…"],
                       "either": ["ホラーはどっちでもいい", "ホラーかどうかは気にしない"]},
        "tag:puzzle": {"label": "パズル", "noun": ["パズル", "パズルゲーム"], "want_direct": ["パズルがいい", "パズルやりたい"],
                       "want_indirect": ["頭使うのが好き"], "avoid_direct": ["パズルはいらない", "パズルは無しで"],
                       "avoid_indirect": ["頭使うのは疲れるからパス"], "either": ["パズルはどっちでもいい"]},
        "tag:indie": {"label": "インディー", "noun": ["インディー", "インディーゲーム"],
                      "want_direct": ["インディーがいい", "インディーのやつがいいな"], "want_indirect": ["個人開発っぽいのが好き"],
                      "avoid_direct": ["インディーはいいや", "インディーは無しで"], "avoid_indirect": [],
                      "either": ["インディーかどうかは気にしない"]},
        "tag:action": {"label": "アクション", "noun": ["アクション", "アクションゲーム"],
                       "want_direct": ["アクションがいい", "アクションやりたい"], "want_indirect": ["爽快なのがいい"],
                       "avoid_direct": ["アクションはいらない", "アクションは無しで"], "avoid_indirect": ["忙しい操作は苦手"],
                       "either": ["アクションはどっちでもいい"]},
        "tag:dark": {"label": "ダークな雰囲気", "noun": ["ダーク", "暗い雰囲気"], "want_direct": ["ダークなのがいい", "暗い雰囲気がいい"],
                     "want_indirect": ["重い話が好き"], "avoid_direct": ["ダークなのはいらない", "暗いのは無しで"],
                     "avoid_indirect": ["明るいのがいいな"], "either": ["暗いかどうかは気にしない"]},
    },
    "answers": {"yes": ["うん、それいい", "ぜひ", "むしろ大好き"], "no": ["それはいいや", "ちょっと苦手かも", "うーん、パスで"],
                "either": ["どっちでもいい", "特にこだわりない"]},
    "price": {"yes": ["{n}ドル以下がいいな", "安い方が助かる"], "no": ["もうちょっと出してもいい", "値段は高くてもいい"],
              "either": ["お金は気にしない", "値段はどうでもいい"]},
    "studio": {"yes": ["{name}のゲーム好き"], "no": ["{name}はいいかな"], "either": ["開発元はこだわらない"]},
    "openings": {"noun_frames": {"none": ["{a}で{b}のゲームを探してる"], "similar": ["{game}みたいな感じで、{a}な{b}のやつ"]},
                 "clause_frames": {"none": ["{A}。あと{B}"], "similar": ["{game}が好きだった。{A}"]}},
    "extras": ["、あと{W}", "。それと{W}"],
    "corrections": {
        "wrong_exclude": {"rhetorical": ["え、{x}は別に嫌じゃないよ？"], "explicit": ["{x}を外さないで", "{x}は避けなくていいです"]},
        "wrong_include": {"rhetorical": ["？{x}なんて言ってないよ"], "explicit": ["{x}はいらないです", "{x}じゃなくていい"]},
        "wrong_min_price": {"rhetorical": ["？高いのがいいなんて言ってないよ"], "explicit": ["値段の下限はいらない", "安いのでもいいです"]},
        "wrong_max_price": {"rhetorical": ["？予算の話はしてないけど"], "explicit": ["予算は気にしないで"]},
        "wrong_anchor": {"rhetorical": ["？{name}のことは言ってないよ"], "explicit": ["{name}は関係ないです"]},
    },
}
BANK = Bank(BANK_DATA, "test-bank")
TARGET = Target(player_id="p-test", appid="100",
                known=frozenset({"tag:horror", "tag:puzzle", "tag:indie", "studio:valve", "price:20", "price:10"}),
                any_rank_tags=frozenset({"tag:horror", "tag:puzzle", "tag:indie", "tag:dark"}), price=9.99)
WHITELIST = ("tag:horror", "tag:puzzle", "tag:indie", "tag:dark", "tag:action", "price:20", "price:10", "price:5",
             "price:0", "studio:valve", "studio:ubisoft")
PROFILE = UserProfile("p-test", TARGET, title="Target Game")
PROFILE_SIMILAR = UserProfile("p-test", TARGET, title="Target Game", anchor="200", anchor_title="Anchor Game™",
                              relation="similar")
LABELS = {"tag:horror": "ホラー", "tag:puzzle": "パズル", "tag:indie": "インディー", "tag:dark": "ダークな雰囲気",
          "tag:action": "アクション", "price:20": "$20", "price:10": "$10", "price:5": "$5", "price:0": "$0",
          "studio:valve": "Valve", "studio:ubisoft": "Ubisoft"}
NAMES = {"200": "Anchor Game", "300": "Other Game"}
SEEDS = range(80)


def attribute(key: str) -> dict:
    return {"key": key, "kind": key.split(":")[0], "label": LABELS.get(key, key.split(":")[1])}


def response(include=(), exclude=(), anchors=(), max_price=None, min_price=None, question=None, shown=("1", "2"),
             asked=(), relation=None) -> dict:
    """What engine.turn returns, with only the parts the user reads."""
    relation = relation or ("similar" if anchors else None)
    state = {"include": list(include), "exclude": list(exclude), "anchors": list(anchors), "relation": relation,
             "max_price": max_price, "min_price": min_price, "shown": list(shown), "tentative": [],
             "asked": list(asked) + ([question] if question else [])}
    view = {"include": [attribute(k) for k in include], "exclude": [attribute(k) for k in exclude],
            "anchors": [{"appid": a, "name": NAMES.get(a, a)} for a in anchors], "relation": relation,
            "max_price": max_price, "min_price": min_price}
    return {"state": state, "turn": {"state": view, "candidates": [{"appid": a} for a in shown],
                                     "question": attribute(question) if question else None}}


class FakeEngine:
    """Scripted responses, one per turn (the last one repeats); records the state and fields it was sent."""

    def __init__(self, *script) -> None:
        self.script = list(script)
        self.calls: list[tuple] = []

    def __call__(self, state, fields) -> dict:
        self.calls.append((state, fields))
        return self.script[min(len(self.calls), len(self.script)) - 1]


def no_screen(text, question):
    raise AssertionError("the screen must not be called without a pending question")


def echo_screen(text, question):
    return {"text": text}, {"screen": "echo", "question": question["key"]}


def user(seed=0, mode="typed", profile=PROFILE, layer="none", bank=BANK) -> SimulatedUser:
    return SimulatedUser(profile, seed, mode, bank, WHITELIST, layer)


def opened(seed=0, mode="typed", profile=PROFILE, layer="none") -> SimulatedUser:
    one = user(seed, mode, profile, layer)
    one.opening()
    return one


def phrases(key: str, *lists: str) -> list[str]:
    return [p for name in lists for p in BANK_DATA["tags"][key].get(name, [])]


# ---- the opening ----

def test_opening_states_both_tags_in_noun_and_clause_frames():
    kinds = set()
    for seed in SEEDS:
        one = user(seed)
        message = one.opening()
        a, b = opening_tags(TARGET, WHITELIST, seed)
        kind = message.parts["opening"]["kind"]
        kinds.add(kind)
        names = ("noun",) if kind == "noun" else ("want_direct", "want_indirect")
        for key in (a, b):
            assert any(p in message.text for p in phrases(key, *names)), (seed, message.text, key)
        assert one.intent.snapshot()["include"] == [a, b]
        assert one.intent.anchors == [] and message.button is None
        if kind == "noun":
            assert message.parts["opening"]["frame"] in BANK_DATA["openings"]["noun_frames"]["none"] + list(TEMPLATES[None])
    assert kinds == {"noun", "clause"}


def test_opening_names_the_anchor_in_the_similar_layer():
    kinds, b_layer_frames = set(), 0
    for seed in SEEDS:
        one = user(seed, profile=PROFILE_SIMILAR, layer="similar")
        message = one.opening()
        a, b = opening_tags(TARGET, WHITELIST, seed)
        assert "Anchor Game" in message.text and "™" not in message.text
        assert one.intent.anchors == ["200"] and one.intent.relation == "similar"
        kind = message.parts["opening"]["kind"]
        kinds.add(kind)
        b_layer_frames += message.parts["opening"]["frame"] in TEMPLATES["similar"]
        if kind == "clause":  # "{game}が好きだった。{A}" has one clause: the second wish follows as an extra
            assert any(message.text.endswith(p) for p in phrases(b, "want_direct", "want_indirect")), message.text
    assert kinds == {"noun", "clause"} and b_layer_frames > 0


def test_similar_layer_needs_an_anchor():
    with pytest.raises(ValueError):
        user(0, profile=PROFILE, layer="similar")


# ---- answers ----

def answers_for(key: str, trials=SEEDS) -> list[tuple[SimulatedUser, sim_user.Message]]:
    found = []
    for seed in trials:
        one = opened(seed)
        found.append((one, one.reply(2, response(include=one.opening_keys, question=key))))
    return found


@pytest.mark.parametrize("key,answer,stance,lists", [
    ("tag:horror", "yes", "include", {"generic": "yes", "direct": "want_direct", "indirect": "want_indirect"}),
    ("tag:action", "no", "exclude", {"generic": "no", "direct": "avoid_direct", "indirect": "avoid_indirect"}),
    ("tag:dark", "no_preference", "neutral", {"generic": "either", "either": "either"}),
])
def test_tag_answers_use_generic_direct_and_indirect_phrases(key, answer, stance, lists):
    forms = set()
    for one, message in answers_for(key):
        part = message.parts["answer"]
        assert part["key"] == key and part["answer"] == answer and message.button is None
        source = BANK_DATA["answers"][lists["generic"]] if part["form"] == "generic" \
            else BANK_DATA["tags"][key][lists[part["form"]]]
        assert part["phrase"] in source and message.text.startswith(part["phrase"])
        assert one.intent.stance[key] == stance
        forms.add(part["form"])
    assert forms == set(lists)


def test_price_answers_fill_the_band():
    for one, message in answers_for("price:10"):  # 9.99 <= 10
        part = message.parts["answer"]
        assert part["answer"] == "yes" and part["phrase"] in ("10ドル以下がいいな", "安い方が助かる")
        assert one.intent.max_price == 10.0 and one.intent.min_price is None
    for one, message in answers_for("price:5"):
        assert message.parts["answer"]["answer"] == "no"
        assert message.parts["answer"]["phrase"] in BANK_DATA["price"]["no"]
        assert one.intent.min_price == 5.0 and one.intent.max_price is None
    unknown = UserProfile("p-test", Target("p-test", "100", TARGET.known - {"price:20", "price:10"},
                                           TARGET.any_rank_tags, None))
    one = SimulatedUser(unknown, 0, "typed", BANK, WHITELIST)
    one.opening()
    message = one.reply(2, response(question="price:10"))
    assert message.parts["answer"]["answer"] == "no_preference"
    assert message.parts["answer"]["phrase"] in BANK_DATA["price"]["either"]
    assert one.intent.max_price is None and one.intent.min_price is None
    free = UserProfile("p-test", Target("p-test", "100", TARGET.known | {"price:5", "price:0"}, TARGET.any_rank_tags, 0.0))
    for seed in range(10):  # "$0": a phrase without {n}
        one = SimulatedUser(free, seed, "typed", BANK, WHITELIST)
        one.opening()
        assert one.reply(2, response(question="price:0")).parts["answer"]["phrase"] == "安い方が助かる"


def test_studio_answers_name_the_studio_or_reply_generically():
    forms = set()
    for one, message in answers_for("studio:valve"):
        part = message.parts["answer"]
        assert part["answer"] == "yes"
        assert part["phrase"] in ["Valveのゲーム好き"] + BANK_DATA["answers"]["yes"]
        assert one.intent.stance["studio:valve"] == "include"
        forms.add(part["form"])
    assert forms == {"studio", "generic"}
    for one, message in answers_for("studio:ubisoft", range(20)):
        assert message.parts["answer"]["phrase"] in ["Ubisoftはいいかな"] + BANK_DATA["answers"]["no"]
        assert one.intent.stance["studio:ubisoft"] == "exclude"


def test_extra_wish_names_an_unstated_unasked_tag_of_the_target():
    extras = 0
    trials = [(seed, turn) for seed in SEEDS for turn in (2, 3, 4)]
    for seed, turn in trials:
        one = opened(seed)
        message = one.reply(turn, response(include=one.opening_keys, question="tag:dark"))
        extra = message.parts.get("extra")
        if not extra:
            continue
        extras += 1
        key = extra["key"]
        assert key in TARGET.known and key.startswith("tag:") and key in WHITELIST
        assert key not in one.opening_keys and key != "tag:dark"
        assert extra["phrase"] in phrases(key, "want_direct", "want_indirect")
        assert message.text.startswith(message.parts["answer"]["phrase"]) and extra["phrase"] in message.text
        assert one.intent.stance[key] == "include"
    assert 0.15 < extras / len(trials) < 0.35


def test_no_extra_wish_when_every_tag_is_stated_or_asked():
    for seed in SEEDS:
        one = opened(seed)
        rest = [k for k in ("tag:horror", "tag:puzzle", "tag:indie") if k not in one.opening_keys]
        for turn, key in enumerate(rest, 2):  # the screen asks about each remaining tag of the target
            one.reply(turn, response(include=one.opening_keys, question=key))
        message = one.reply(2 + len(rest), response(include=one.opening_keys, question="tag:dark"))
        assert "extra" not in message.parts


def test_extra_wish_goes_by_the_questions_seen_and_the_conditions_shown_not_the_states_asked():
    unanswered = 0
    for seed in SEEDS:
        rest = [k for k in ("tag:horror", "tag:puzzle", "tag:indie") if k not in user(seed).opening_keys]
        one, other = opened(seed), opened(seed)
        # "asked" is the version's own bookkeeping, never on the screen: it changes nothing
        assert one.reply(2, response(include=one.opening_keys, question="tag:dark", asked=rest)).text == \
            other.reply(2, response(include=other.opening_keys, question="tag:dark")).text
        # a tag the screen already shows among the conditions is not wished for again
        third = opened(seed)
        assert "extra" not in third.reply(2, response(include=list(third.opening_keys) + rest,
                                                      question="tag:dark")).parts
        # a question it saw but did not answer (it corrected a misread instead) is not wished for later
        fourth = opened(seed)
        first = fourth.reply(2, response(include=list(fourth.opening_keys) + ["tag:action"], question=rest[0]))
        unanswered += "answer" not in first.parts
        for turn in (3, 4, 5):
            later = fourth.reply(turn, response(include=fourth.opening_keys, question="tag:dark"))
            assert (later.parts.get("extra") or {}).get("key") != rest[0]
    assert unanswered > 10


def test_nothing_pending_asks_for_more():
    one = opened(3)
    message = one.reply(2, response(include=one.opening_keys))
    assert message.parts["more"] in sim_user.MORE and message.text.startswith(message.parts["more"])


# ---- corrections ----

def correction_case(kind: str, one: SimulatedUser) -> dict:
    other = next(k for k in ("tag:horror", "tag:puzzle", "tag:indie") if k not in one.opening_keys)
    cases = {
        "wrong_exclude": (dict(exclude=[other]), LABELS[other]),
        "wrong_include": (dict(include=list(one.opening_keys) + ["tag:action"]), "アクション"),
        "wrong_min_price": (dict(min_price=10.0), None),
        "wrong_max_price": (dict(max_price=5.0), None),
        "wrong_anchor": (dict(anchors=["300"]), "Other Game"),
    }
    fields, label = cases[kind]
    fields.setdefault("include", list(one.opening_keys))
    return {"response": response(**fields), "label": label, "other": other}


@pytest.mark.parametrize("kind", sim_user.CORRECTION_KINDS)
def test_each_correction_kind(kind):
    styles = set()
    for seed in SEEDS:
        one = opened(seed)
        case = correction_case(kind, one)
        message = one.reply(2, case["response"])
        part = message.parts["correction"]
        assert part["kind"] == kind and part["try"] == 1
        templates = BANK_DATA["corrections"][kind][part["style"]]
        filled = [sim_user.fill(t, {"x": case["label"] or "", "name": case["label"] or ""}) for t in templates]
        assert part["phrase"] in filled and message.text.startswith(part["phrase"])
        styles.add(part["style"])
        if kind == "wrong_exclude":
            assert one.intent.stance[case["other"]] == "not_exclude"
        elif kind == "wrong_include":
            assert one.intent.stance["tag:action"] == "not_include"
        elif kind == "wrong_min_price":
            assert one.intent.min_price is None
        elif kind == "wrong_max_price":
            assert one.intent.max_price is None and one.intent.max_loose
        else:
            assert one.intent.not_anchors == ["300"]
    assert styles == {"rhetorical", "explicit"}


def test_corrections_go_in_order_and_stop_after_two_tries():
    one = opened(0)
    other = next(k for k in ("tag:horror", "tag:puzzle", "tag:indie") if k not in one.opening_keys)
    messy = response(include=list(one.opening_keys) + ["tag:action"], exclude=[other], anchors=["300"],
                     min_price=10.0, max_price=5.0)
    order = [one.reply(turn, messy).parts.get("correction", {}).get("item") for turn in range(2, 14)]
    assert order == ["min_price", "min_price", "max_price", "max_price", f"exclude:{other}", f"exclude:{other}",
                     "anchor:300", "anchor:300", "include:tag:action", "include:tag:action", None, None]


def test_excluded_low_rank_tags_are_corrected_after_the_ones_that_rule_the_target_out():
    one = opened(0)
    other = next(k for k in ("tag:horror", "tag:puzzle", "tag:indie") if k not in one.opening_keys)
    found = one.misreads(response(include=one.opening_keys, exclude=["tag:dark", other, "tag:action"]))
    assert [m.item for m in found] == [f"exclude:{other}", "exclude:tag:dark"]  # action: the target lacks it


def test_no_correction_for_what_the_user_said_or_what_does_not_hide_the_target():
    one = opened(0)
    one.reply(2, response(include=one.opening_keys, question="tag:action"))  # "no" to action
    one.reply(3, response(include=one.opening_keys, exclude=["tag:action"], question="price:20"))  # yes: max 20
    assert one.intent.max_price == 20.0
    assert one.misreads(response(include=list(one.opening_keys) + ["tag:dark"], exclude=["tag:action"],
                                 max_price=20.0, min_price=5.0)) == []


def test_a_correction_is_followed_by_the_answer_half_the_time():
    alone = followed = 0
    for seed in SEEDS:
        one = opened(seed)
        message = one.reply(2, response(include=one.opening_keys, min_price=10.0, question="tag:dark"))
        assert message.text.startswith(message.parts["correction"]["phrase"])
        if "answer" in message.parts:
            followed += 1
            assert message.parts["answer"]["phrase"] in message.text
            assert one.intent.stance["tag:dark"] == "neutral"
        else:
            alone += 1
            assert message.text == message.parts["correction"]["phrase"] and "tag:dark" not in one.intent.stance
    assert alone > 10 and followed > 10


def test_button_mode_answers_like_the_button_and_never_corrects():
    one = opened(0, mode="button")
    message = one.reply(2, response(include=["tag:action"], min_price=10.0, question="tag:horror"))
    assert message.text is None and message.button == {"key": "tag:horror", "answer": "yes"}
    assert "correction" not in message.parts and one.intent.stance["tag:horror"] == "include"
    message = one.reply(3, response(question=None))
    assert message.text is None and message.button is None


# ---- whole dialogues ----

def test_dialogue_stops_at_the_first_list_with_the_target():
    engine = FakeEngine(response(include=["tag:horror"], question="tag:dark", shown=("1", "2")),
                        response(include=["tag:horror"], question="tag:indie", shown=("3", "100", "4")))
    record = run_dialogue(PROFILE, 0, "typed", "none", BANK, WHITELIST, engine, echo_screen)
    assert record["success_turn"] == 2 and record["success_rank"] == 2 and len(record["turns"]) == 2
    assert record["error"] is None and len(engine.calls) == 2


def test_dialogue_stops_after_five_turns():
    engine = FakeEngine(response(include=["tag:horror"], question="tag:dark"))
    record = run_dialogue(PROFILE, 0, "button", "none", BANK, WHITELIST, engine, echo_screen)
    assert record["success_turn"] is None and len(record["turns"]) == 5 and len(engine.calls) == 5


def test_typed_text_goes_through_the_screen_only_while_a_question_is_pending():
    seen = []

    def screen(text, question):
        seen.append((text, question["key"]))
        return {"answer": {"key": question["key"], "answer": "no"}, "text": "rest"}, {"screen": "fake"}

    engine = FakeEngine(response(include=["tag:horror"], question="tag:dark"), response(include=["tag:horror"]),
                        response(include=["tag:horror"], question="tag:indie"))
    record = run_dialogue(PROFILE, 1, "typed", "none", BANK, WHITELIST, engine, screen)
    turns = record["turns"]
    assert turns[0]["via"] == "text" and turns[0]["fields"] == {"text": turns[0]["text"]}
    assert engine.calls[0] == (None, {"text": turns[0]["text"]})
    assert turns[1]["via"] == "screen" and turns[1]["pending"]["key"] == "tag:dark"
    assert turns[1]["fields"] == {"answer": {"key": "tag:dark", "answer": "no"}, "text": "rest"}
    assert seen[0] == (turns[1]["text"], "tag:dark")
    assert turns[2]["via"] == "text" and turns[2]["pending"] is None  # turn 2's response asked nothing
    assert engine.calls[1][0] == response(include=["tag:horror"], question="tag:dark")["state"]


def test_button_dialogue_sends_answers_and_empty_requests():
    engine = FakeEngine(response(include=["tag:horror"], question="price:10"), response(include=["tag:horror"]),
                        response(include=["tag:horror"], question="studio:valve"))
    record = run_dialogue(PROFILE, 0, "button", "none", BANK, WHITELIST, engine, no_screen)
    fields = [turn["fields"] for turn in record["turns"]]
    assert fields[0] == {"text": record["turns"][0]["text"]}
    assert fields[1] == {"answer": {"key": "price:10", "answer": "yes"}}
    assert fields[2] == {}
    assert fields[3] == {"answer": {"key": "studio:valve", "answer": "yes"}}
    assert record["turns"][1]["intended"]["max_price"] == 10.0


def test_an_engine_error_is_recorded_not_raised():
    def broken(state, fields):
        raise RuntimeError("boom")

    record = run_dialogue(PROFILE, 0, "typed", "none", BANK, WHITELIST, broken, echo_screen)
    assert record["error"].startswith("turn 1: RuntimeError: boom") and record["turns"][0]["error"]


def script() -> FakeEngine:
    return FakeEngine(response(include=["tag:horror"], exclude=["tag:puzzle"], question="tag:dark"),
                      response(include=["tag:horror", "tag:action"], min_price=10.0, question="price:20"),
                      response(include=["tag:horror"], anchors=["300"], question="studio:valve"),
                      response(include=["tag:horror"], question="tag:indie"))


def texts(record: dict) -> list:
    return [(turn["text"], turn["fields"]) for turn in record["turns"]]


def test_same_inputs_give_the_same_texts():
    for seed in range(6):
        first = run_dialogue(PROFILE, seed, "typed", "none", BANK, WHITELIST, script(), echo_screen)
        again = run_dialogue(PROFILE, seed, "typed", "none", BANK, WHITELIST, script(), echo_screen)
        assert texts(first) == texts(again) and len(first["turns"]) == 5
        assert [t["intended"] for t in first["turns"]] == [t["intended"] for t in again["turns"]]
    runs = {tuple(map(str, texts(run_dialogue(PROFILE, seed, "typed", "none", BANK, WHITELIST, script(),
                                                echo_screen)))) for seed in range(6)}
    assert len(runs) > 1  # the seed changes the texts


def test_replay_remakes_every_message_from_the_recorded_responses():
    for seed in range(12):
        for mode, layer, profile in (("typed", "none", PROFILE), ("typed", "similar", PROFILE_SIMILAR),
                                     ("button", "none", PROFILE)):
            record = run_dialogue(profile, seed, mode, layer, BANK, WHITELIST, script(), echo_screen)
            assert sim_user.replay(record, profile, BANK, WHITELIST) == []
    tampered = run_dialogue(PROFILE, 0, "typed", "none", BANK, WHITELIST, script(), echo_screen)
    assert tampered["turns"][1]["parts"]["correction"]["item"] == "exclude:tag:puzzle"
    tampered["turns"][0]["state"]["exclude"] = []  # another response than the one the user read
    assert sim_user.replay(tampered, PROFILE, BANK, WHITELIST)[0].startswith("turn 2:")
    assert run_dialogue(PROFILE, 0, "typed", "none", BANK, WHITELIST, script(), echo_screen)["turns"][0]["view"][
        "labels"] == {"tag:horror": "ホラー", "tag:puzzle": "パズル"}


def test_a_missing_tag_entry_falls_back_to_its_name():
    bank = Bank({**BANK_DATA, "tags": {k: v for k, v in BANK_DATA["tags"].items() if k != "tag:dark"}})
    one = SimulatedUser(PROFILE, 0, "typed", bank, WHITELIST)
    one.opening()
    message = one.reply(2, response(include=one.opening_keys, question="tag:dark"))
    assert "tag:dark" in one.fallbacks
    if message.parts["answer"]["form"] == "either":
        assert message.parts["answer"]["phrase"] == "ダークな雰囲気はどっちでもいい"


def test_check_bank_lists_the_gaps():
    problems = sim_user.check_bank(BANK, WHITELIST)
    assert "answers.yes has 3 phrases (needs 12)" in problems
    assert any(p.startswith("corrections.wrong_exclude.rhetorical has 1") for p in problems)
    assert not any("whitelisted tags have no entry" in p for p in problems)


# ---- verdicts and metrics ----

def test_understanding_counts_missed_wrong_add_wrong_drop_and_price():
    intent = Intent(stance={"tag:horror": "include", "tag:action": "exclude", "tag:dark": "neutral",
                            "tag:puzzle": "not_exclude", "tag:indie": "not_include"},
                    max_price=10.0, anchors=["200"], relation="similar")
    good = {"include": ["tag:horror", "tag:puzzle"], "exclude": ["tag:action", "tag:indie"], "anchors": ["200"],
            "relation": "similar", "max_price": 10.0, "min_price": None}
    assert understanding(good, intent)["ok"]
    bad = {"include": ["tag:dark", "tag:zombies", "tag:indie"], "exclude": ["tag:horror", "tag:puzzle"],
           "anchors": ["300"], "relation": None, "max_price": None, "min_price": 5.0}
    verdict = understanding(bad, intent, ever_right={"anchor:200"})
    assert not verdict["ok"]
    assert verdict["missed"] == ["exclude:tag:action"]
    assert verdict["wrong_drop"] == ["anchor:200"]
    assert sorted(verdict["wrong_add"]) == sorted(["exclude:tag:horror", "include:tag:dark", "exclude:tag:puzzle",
                                                    "include:tag:indie", "include:tag:zombies", "anchor:300"])
    assert verdict["price"] == ["max_price:missed:10", "min_price:unstated:5"]
    dropped = understanding({**good, "include": []}, intent, ever_right={"tag:horror"})
    assert dropped["wrong_drop"] == ["include:tag:horror"] and dropped["missed"] == []
    relation = understanding({**good, "relation": "same_developer"}, intent)
    assert relation["wrong_add"] == ["relation:same_developer"]


def test_lost_and_violations():
    target = GameFacts(price=9.99, keys=frozenset({"tag:horror", "tag:puzzle"}), tag_edges=(), developers=())
    assert sim_user.lost(target, {"include": ["tag:action"], "exclude": []})["lost"] is False  # includes never lose it
    assert sim_user.lost(target, {"exclude": ["tag:puzzle"]}) == {"lost": True, "exclude": True, "budget": False}
    assert sim_user.lost(target, {"min_price": 10.0}) == {"lost": True, "exclude": False, "budget": True}
    assert sim_user.lost(target, {"max_price": 9.99})["lost"] is False
    facts = {"1": GameFacts(5.0, frozenset({"tag:action"}), (), ()), "2": GameFacts(30.0, frozenset(), (), ()),
             "3": GameFacts(None, frozenset(), (), ()), "4": GameFacts(8.0, frozenset({"tag:horror"}), (), ())}
    intent = Intent(stance={"tag:action": "exclude", "tag:horror": "include"}, max_price=10.0)
    found = sim_user.violations(["1", "2", "3", "4", "9"], facts, intent)
    assert [(v["appid"], v["keys"], v["bounds"]) for v in found] == [
        ("1", ["tag:action"], []), ("2", [], ["max_price"]), ("3", [], ["max_price"])]
    assert sim_user.violations(["1"], facts, Intent(min_price=5.0)) == []  # "no" to $5 or less: cheap is not refused
    assert sim_user.violations(["2"], facts, Intent(max_price=10.0, max_loose=True)) == []


def test_price_floor_is_optional_and_a_corrected_max_keeps_the_users_own():
    floor = Intent(min_price=5.0)
    assert [understanding({"min_price": got}, floor)["price"] for got in (None, 5.0, 20.0)] == [
        [], [], ["min_price:20_not_5"]]
    assert understanding({"min_price": 5.0}, Intent())["price"] == ["min_price:unstated:5"]
    # without a {n} phrase to restate its budget with, the user says "no budget" and its own max turns optional
    bank = Bank({**BANK_DATA, "price": {**BANK_DATA["price"], "yes": ["安い方が助かる"]}}, "no-n-bank")
    one = user(0, bank=bank)
    one.opening()
    one.reply(2, response(include=one.opening_keys, question="price:10"))  # 9.99: yes, max 10
    assert one.intent.max_price == 10.0 and not one.intent.max_loose
    message = one.reply(3, response(include=one.opening_keys, max_price=0.0, question="tag:dark"))
    assert message.parts["correction"]["kind"] == "wrong_max_price" and message.parts["correction"]["label"] == "$0"
    assert message.parts["correction"]["style"] in ("rhetorical", "explicit")
    assert one.intent.max_price == 10.0 and one.intent.max_loose
    assert [understanding({"include": list(one.opening_keys), "max_price": got}, one.intent)["price"]
            for got in (None, 10.0, 0.0)] == [[], [], ["max_price:0_not_10"]]
    one.reply(4, response(include=one.opening_keys, question="price:20"))  # yes again: required again
    assert one.intent.max_price == 10.0 and not one.intent.max_loose


def test_a_misread_max_below_a_stated_budget_is_corrected_by_restating_the_budget():
    for seed in SEEDS:
        one = opened(seed)
        one.reply(2, response(include=one.opening_keys, question="price:10"))  # 9.99: yes, max 10
        message = one.reply(3, response(include=one.opening_keys, max_price=5.0, question="tag:dark"))
        part = message.parts["correction"]
        assert part["kind"] == "wrong_max_price" and part["style"] == "restate"
        assert part["phrase"] == "10ドル以下がいいな" and message.text.startswith("10ドル以下がいいな")
        assert one.intent.max_price == 10.0 and not one.intent.max_loose  # its budget still holds
        assert [understanding({"include": list(one.opening_keys), "max_price": got}, one.intent)["price"]
                for got in (None, 10.0, 5.0)] == [["max_price:missed:10"], [], ["max_price:5_not_10"]]
    # a user that stated no max says it never set one, and any cap is then wrong
    one = opened(0)
    message = one.reply(2, response(include=one.opening_keys, max_price=5.0, question="tag:dark"))
    assert message.parts["correction"]["style"] in ("rhetorical", "explicit")
    assert message.parts["correction"]["phrase"] in sum(BANK_DATA["corrections"]["wrong_max_price"].values(), [])
    assert understanding({"include": list(one.opening_keys), "max_price": 5.0}, one.intent)["price"] == [
        "max_price:unstated:5"]


FREE_BANK = Bank({**BANK_DATA, "tags": {**BANK_DATA["tags"], "tag:free_to_play": {
    "label": "基本無料", "noun": ["基本無料", "F2P"], "want_direct": ["基本無料がいい"],
    "want_indirect": ["タダで遊べるのがいい"], "avoid_direct": ["基本無料はいや"], "avoid_indirect": [],
    "either": ["基本無料かどうかは気にしない"]}}}, "free-bank")
FREE_TARGET = Target(player_id="p-free", appid="500",
                     known=frozenset({"tag:horror", "tag:puzzle", "tag:free_to_play", "price:20", "price:10",
                                      "price:5", "price:0"}),
                     any_rank_tags=frozenset({"tag:horror", "tag:puzzle", "tag:free_to_play"}), price=0.0)


def test_free_to_play_said_as_free_accepts_a_max_price_of_zero():
    whitelist = WHITELIST + ("tag:free_to_play",)
    readings = set()
    for seed in SEEDS:
        one = SimulatedUser(UserProfile("p-free", FREE_TARGET), seed, "typed", FREE_BANK, whitelist)
        opening = one.opening()
        message = one.reply(2, response(include=one.opening_keys, question="tag:free_to_play"))
        assert one.intent.free_reading == ("タダ" in opening.text + message.text)
        readings.add(one.intent.free_reading)
        if message.parts.get("extra"):
            continue
        keys = list(one.opening_keys)
        assert understanding({"include": keys + ["tag:free_to_play"]}, one.intent)["ok"]
        as_zero = understanding({"include": keys, "max_price": 0.0}, one.intent)
        if one.intent.free_reading:
            assert as_zero["ok"]
        else:
            assert as_zero["price"] == ["max_price:unstated:0"]
            assert ("include:tag:free_to_play" in as_zero["missed"]) == ("tag:free_to_play" not in keys)
    assert readings == {True, False}
    # a free-to-play target with a price is never called "free"
    paid = UserProfile("p-free", Target(player_id="p-free", appid="501", known=FREE_TARGET.known,
                                        any_rank_tags=FREE_TARGET.any_rank_tags, price=4.99))
    for seed in SEEDS:
        one = SimulatedUser(paid, seed, "typed", FREE_BANK, whitelist)
        opening = one.opening()
        message = one.reply(2, response(include=one.opening_keys, question="tag:free_to_play"))
        assert "タダ" not in opening.text + message.text and not one.intent.free_reading
    # with a budget stated, "free" still reads right as 0, and only 0 stands in for the tag
    intent = Intent(stance={"tag:free_to_play": "include"}, max_price=10.0, free_reading=True)
    assert understanding({"max_price": 0.0}, intent)["ok"]
    assert understanding({"max_price": 10.0}, intent)["missed"] == ["include:tag:free_to_play"]


def test_reply_verdict_counts_what_the_turn_added_or_left_wrong_about_its_own_message():
    verdict = {"missed": ["include:tag:dark"], "wrong_add": [], "wrong_drop": [], "price": []}
    parts = {"answer": {"key": "tag:horror", "answer": "yes"}}
    assert sim_user.reply_verdict(verdict, {"include:tag:dark"}, parts) == {"ok": True, "errors": []}
    assert sim_user.reply_verdict(verdict, set(), parts) == {"ok": False, "errors": ["include:tag:dark"]}
    # an answer that did not take is the reply's error even if the problem was there before
    parts = {"answer": {"key": "tag:dark", "answer": "yes"}}
    assert sim_user.reply_verdict(verdict, {"include:tag:dark"}, parts)["errors"] == ["include:tag:dark"]
    # so is a price problem after a price answer, or a correction that did not take
    verdict = {"missed": [], "wrong_add": ["exclude:tag:horror"], "wrong_drop": [], "price": ["max_price:5_not_10"]}
    old = {"exclude:tag:horror", "max_price:5_not_10"}
    assert sim_user.reply_verdict(verdict, old, {"answer": {"key": "price:10", "answer": "yes"}})["errors"] == [
        "max_price:5_not_10"]
    assert sim_user.reply_verdict(verdict, old, {"correction": {"item": "exclude:tag:horror"}})["errors"] == [
        "exclude:tag:horror"]
    assert sim_user.reply_verdict(verdict, old, {"more": "ほかには？"}) == {"ok": True, "errors": []}


def dialogue(player, success_turn, turns, layer="none", seed=0, error=None) -> dict:
    return {"player": player, "layer": layer, "seed": seed, "success_turn": success_turn, "turns": turns,
            "error": error, "retries": []}


def turn(number, ok=True, lost=False, violations=0, correction=None, via="text", answer=False, seconds=1.0,
         missed=0) -> dict:
    return {"turn": number, "understanding": {"ok": ok, "missed": ["x"] * missed, "wrong_add": [], "wrong_drop": [],
                                              "price": []},
            "lost": {"lost": lost}, "violations": [{}] * violations, "via": via, "seconds": seconds,
            "fields": {"answer": {"key": "k", "answer": "no"}} if answer else {"text": "t"},
            "parts": {"correction": {"kind": correction}} if correction else {}}


def test_summarize():
    dialogues = [
        dialogue("a", 1, [turn(1)]),
        dialogue("b", 3, [turn(1, ok=False, missed=2), turn(2, lost=True, via="screen", answer=True),
                          turn(3, correction="wrong_min_price", via="screen")]),
        dialogue("c", None, [turn(1), turn(2, violations=2), turn(3), turn(4), turn(5, lost=True, seconds=3.0)]),
        dialogue("d", None, [turn(1)], error="turn 2: boom"),
    ]
    row = report_dialogues.summarize(dialogues)["overall"]
    assert (row["dialogues"], row["completed"], row["errors"], row["users"]) == (4, 3, 1, 3)
    assert [row[f"SR@{t}"] for t in range(1, 6)] == pytest.approx([1 / 3, 1 / 3, 2 / 3, 2 / 3, 2 / 3])
    assert row["AT"] == pytest.approx((1 + 3 + 5) / 3)
    assert row["lost"] == pytest.approx(2 / 3) and row["lost_at_end"] == pytest.approx(1 / 3)
    assert row["violations_mean"] == pytest.approx(2 / 3) and row["violations_share"] == pytest.approx(1 / 3)
    assert row["user_turns"] == 9 and row["understanding"] == pytest.approx(8 / 9)
    assert row["understanding_opening"] == pytest.approx(2 / 3) and row["understanding_later"] == 1.0
    assert row["missed"] == 2 and row["corrections"] == 1 and row["corrections_by_kind"]["wrong_min_price"] == 1
    assert row["screen_messages"] == 2 and row["screen_answer_share"] == 0.5
    assert row["seconds_p50"] == 1.0 and row["seconds_mean"] == pytest.approx(11 / 9)
    seeds = [dialogue("a", 1, [turn(1)], seed=0), dialogue("a", None, [turn(1)], seed=1), dialogue("b", 2, [turn(1)])]
    assert report_dialogues.summarize(seeds)["overall"]["SR@5"] == pytest.approx((0.5 + 1) / 2)  # per user, as E1
    table = report_dialogues.format_tables({"x": report_dialogues.summarize(dialogues)})
    assert "SR@5" in table and "understanding" in table


def test_reply_metrics_by_form_and_answer():
    def later(number, ok, parts):
        entry = turn(number)
        entry.update(reply={"ok": ok, "errors": [] if ok else ["x"]}, parts=parts)
        return entry

    dialogues = [dialogue("a", None, [turn(1),
                                      later(2, False, {"answer": {"key": "tag:x", "answer": "no", "form": "generic"}}),
                                      later(3, True, {"answer": {"key": "tag:y", "answer": "yes", "form": "indirect"}}),
                                      later(4, False, {"correction": {"kind": "wrong_include"},
                                                       "answer": {"key": "tag:z", "answer": "no", "form": "direct"}}),
                                      later(5, True, {"more": "ほかには？"})])]
    row = report_dialogues.summarize(dialogues)["overall"]
    assert row["reply_understanding"] == 0.5
    assert row["reply_by_form"] == {"generic": {"turns": 1, "ok": 0.0}, "indirect": {"turns": 1, "ok": 1.0},
                                    "correction": {"turns": 1, "ok": 0.0}, "more": {"turns": 1, "ok": 1.0}}
    assert row["reply_by_answer"] == {"no": {"turns": 2, "ok": 0.0}, "yes": {"turns": 1, "ok": 1.0}}
    table = report_dialogues.format_tables({"x": report_dialogues.summarize(dialogues)})
    assert "reply read right" in table and "0.00 (2)" in table


# ---- the runner's helpers ----

GUARD_SCRIPT = """
import os, sys
sys.path.insert(0, sys.argv[2])
import run_dialogues
base = sys.argv[1]
run_dialogues.guard_data(base + "/repo")
def attempt(fn):
    try:
        fn()
        return "allowed"
    except PermissionError:
        return "refused"
print(attempt(lambda: open(base + "/repo/data/nlu/x.npy").read()),
      attempt(lambda: os.symlink(base + "/repo/data/nlu/x.npy", base + "/out/x.npy")),
      attempt(lambda: open(base + "/out/x.npy").read()),
      attempt(lambda: open(base + "/out/x.npy", "w").write("no")),
      attempt(lambda: open(base + "/repo/data/new.txt", "w").write("no")),
      attempt(lambda: os.close(os.open(base + "/repo/data/new2.txt", os.O_CREAT | os.O_WRONLY))),
      attempt(lambda: os.mkdir(base + "/repo/data/sub")),
      attempt(lambda: os.rename(base + "/repo/data/nlu/x.npy", base + "/out/y.npy")),
      attempt(lambda: open(base + "/out/ok.txt", "w").write("ok")))
"""


def test_data_guard_refuses_writes_under_data_only(tmp_path):
    (tmp_path / "repo" / "data" / "nlu").mkdir(parents=True)
    (tmp_path / "repo" / "data" / "nlu" / "x.npy").write_text("cache")
    (tmp_path / "out").mkdir()
    # in a subprocess: an audit hook cannot be removed again
    done = subprocess.run([sys.executable, "-c", GUARD_SCRIPT, str(tmp_path), str(HERE)], capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["allowed", "allowed", "allowed", "refused", "refused", "refused", "refused",
                                   "refused", "allowed"]
    assert sorted(p.name for p in (tmp_path / "repo" / "data").iterdir()) == ["nlu"]
    assert (tmp_path / "repo" / "data" / "nlu" / "x.npy").read_text() == "cache"


def test_passthrough_screen_sends_the_whole_text():
    screen = run_dialogues.make_screen({"screen_path": None})
    assert screen("？苦手ですよ、遊ばないよ", attribute("price:10"))[0] == {"text": "？苦手ですよ、遊ばないよ"}


def test_engine_turn_retries_once_on_io_errors_only():
    class Request(dict):
        def __init__(self, **fields):
            super().__init__(fields)

    class Flaky:
        def __init__(self, error):
            self.error, self.calls = error, 0

        def turn(self, request):
            self.calls += 1
            if self.calls == 1:
                raise self.error
            return {"state": request["state"], "turn": {}}

    flaky = Flaky(ConnectionResetError("ollama went away"))
    turn = run_dialogues.EngineTurn(flaky, Request, "d1")
    assert turn({"include": []}, {"text": "x"})["state"] == {"include": []} and flaky.calls == 2
    assert len(turn.retries) == 1
    with pytest.raises(ValueError):
        run_dialogues.EngineTurn(Flaky(ValueError("a bug")), Request, "d2")(None, {})


def test_compare_runs_warns_about_other_users_or_banks():
    same = {"layer": "none", "population_sha256": "aaa", "bank": {"sha256": "b1"}, "seeds": 1, "users": 2}
    assert report_dialogues.compare_runs({"x": [same], "y": [dict(same)]}) == []
    warnings = report_dialogues.compare_runs({"x": [same], "y": [{**same, "population_sha256": "zzz",
                                                                   "bank": {"sha256": "b2"}}]})
    assert any("population_sha256" in w for w in warnings) and any("bank" in w for w in warnings)
    other_user = report_dialogues.compare_runs({"x": [{**same, "harness": {"sim_user.py": "s1"}}],
                                                "y": [{**same, "harness": {"sim_user.py": "s2"}}]})
    assert len(other_user) == 1 and "sim_user" in other_user[0]


def test_noun_forms_fit_the_frame():
    assert sim_user.fitting_nouns(["ホラーゲーム", "ホラー"], "{a}と{b}のゲーム", "{b}") == ["ホラー"]
    assert sim_user.fitting_nouns(["ホラーゲーム", "ホラー"], "{a}と{b}のゲーム", "{a}") == ["ホラーゲーム", "ホラー"]
    assert sim_user.fitting_nouns(["ホラーゲーム", "ホラー系"], "{a}系で{b}", "{a}") == ["ホラーゲーム"]
    assert sim_user.fitting_nouns(["ホラー系"], "{a}系で{b}", "{a}") == ["ホラー系"]  # nothing fits: all of them
    assert sim_user.fitting_nouns(["格ゲー", "格闘ゲーム", "格闘"], "{a}のゲーム", "{a}") == ["格闘"]
    # what tidy() mends when no form fits: the doubled suffix goes, other text stays
    assert [sim_user.tidy(t) for t in ("格ゲーのゲームがいい", "音ゲーゲーム探してる", "勉強系系で", "ホラーゲームと音ゲー",
                                       "ゲーム性重視のゲーム")] == [
        "格ゲーがいい", "音ゲー探してる", "勉強系で", "ホラーゲームと音ゲー", "ゲーム性重視のゲーム"]


def test_opening_has_no_doubled_suffix_but_keeps_the_anchor_title():
    data = {**BANK_DATA, "tags": {**BANK_DATA["tags"],
                                  "tag:horror": {**BANK_DATA["tags"]["tag:horror"], "noun": ["ホラゲー"]},
                                  "tag:puzzle": {**BANK_DATA["tags"]["tag:puzzle"], "noun": ["パズル系"]}},
            "openings": {"noun_frames": {"none": ["{a}系で{b}のゲーム"], "similar": ["{game}みたいな{a}系の{b}ゲーム"]},
                         "clause_frames": {"none": [], "similar": []}}}
    bank = Bank(data, "suffix-bank")
    profile = UserProfile("p-test", TARGET, title="Target Game", anchor="200", anchor_title="ゲームゲーム系系",
                          relation="similar")
    for seed in SEEDS:
        for layer, who in (("none", PROFILE), ("similar", profile)):
            text = SimulatedUser(who, seed, "typed", bank, WHITELIST, layer).opening().text
            body = text.replace("ゲームゲーム系系", "")
            assert "系系" not in body and "ゲーゲーム" not in body and "ゲーのゲーム" not in body, text
            assert layer == "none" or text.startswith("ゲームゲーム系系")


# ---- an offer to use a tag in place of words the graph has no tag for ----

def offer_response(key: str, side: str) -> dict:
    out = response(question=key)
    out["turn"]["offer"] = {"side": side, "words": "夜っぽいの"}
    return out


@pytest.mark.parametrize("key, side, reply, stance", [
    ("tag:horror", "include", "yes", "include"),  # the target has it
    ("tag:action", "include", "no", None),  # it does not: declined
    ("tag:horror", "exclude", "no", None),
    ("tag:action", "exclude", "yes", "exclude"),
])
def test_an_offer_is_agreed_to_when_it_is_true_of_the_target(key, side, reply, stance):
    button = opened(mode="button")
    message = button.reply(2, offer_response(key, side))
    assert message.button == {"key": key, "answer": reply}
    assert button.intent.stance[key] == (stance or "neutral")
    generic = set(BANK_DATA["answers"][reply])
    truth = "include" if key == "tag:horror" else "exclude"
    seen = set()
    for seed in SEEDS:
        typed = opened(seed)
        answer = typed.reply(2, offer_response(key, side)).parts["answer"]
        assert answer["offer"] == reply
        if answer["form"] == "generic":  # a plain yes or no to the offer
            assert answer["phrase"] in generic
            assert typed.intent.stance[key] == (stance or "neutral")
        else:  # what is true of the tag, in so many words
            assert typed.intent.stance[key] == truth
        seen.add(answer["form"])
    assert "generic" in seen


def test_an_offer_is_replayed_from_the_record():
    engine = FakeEngine(offer_response("tag:action", "exclude"), response(shown=("100",)))
    record = run_dialogue(PROFILE, 0, "typed", "none", BANK, WHITELIST, engine, echo_screen)
    assert record["turns"][0]["question"]["offer"] == {"side": "exclude", "words": "夜っぽいの"}
    assert sim_user.replay(record, PROFILE, BANK, WHITELIST) == []
