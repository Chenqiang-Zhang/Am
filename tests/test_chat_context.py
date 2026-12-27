"""chat_context.py: the review of a later message (its ledger, context, schema and output) and the engine's rules that
turn it into the state after the turn. No LLM: each test gives the review's output and the linker's links."""

import hashlib

import pytest

from app.api import chat_context as cc
from app.api.chat_nlu import MAX_MENTIONS
from app.api.chat_state import ChatState, RecentAnswer, RecentRead


class FakeNames:
    """Names.attribute and Names.game for a few tags, a studio and games, with (Japanese, English) labels."""

    LABELS = {"tag:2d": ("2D", "2D"), "tag:3d": ("3D", "3D"), "tag:4x": ("4X", "4X"), "tag:horror": ("ホラー", "Horror"),
              "tag:co_op": ("協力プレイ", "Co-op"), "tag:online_co_op": ("オンライン協力", "Online Co-Op"),
              "tag:puzzle": ("パズル", "Puzzle"), "tag:cute": ("かわいい", "Cute"), "tag:racing": ("レース", "Racing"),
              "studio:valve": ("Valve", "Valve")}
    GAMES = {"400": "Portal", "620": "Portal 2", "105600": "Terraria"}

    def attribute(self, key, lang="en"):
        kind, value = key.split(":", 1)
        if kind == "price":
            return {"key": key, "kind": kind, "label": f"${float(value):g}"}
        ja, en = self.LABELS[key]
        return {"key": key, "kind": kind, "label": ja if lang == "ja" else en}

    def game(self, appid):
        return {"appid": appid, "name": self.GAMES.get(appid, appid)}


NAMES = FakeNames()


def turn(user=None, read=None, button=None, asked=None):
    """A turn of ChatState.recent as the browser sends it back."""
    return {"user": user, "button": button, "read": read or {}, "asked": asked}


def history(state):
    return [recent.model_dump() for recent in state.recent]


def link(text, ids, polarity="include", english=""):
    return {"text": text, "english": english, "polarity": polarity, "ids": list(ids)}


class Linker:
    """Parser.link_mentions, with the links given (what the linker made of the review's mentions)."""

    def __init__(self, links=(), others=()):
        self.links, self.others, self.mentions = list(links), list(others), None

    def link_mentions(self, text, mentions):
        self.mentions = mentions
        include, exclude, anchors = [], [], []
        for item in self.links:
            if item["ids"] and item["ids"][0].isdigit():
                if item["polarity"] == "include":
                    anchors += item["ids"][:1]
            elif item["ids"]:
                (include if item["polarity"] == "include" else exclude).extend(item["ids"])
        return {"include": include, "exclude": [k for k in exclude if k not in include], "anchors": anchors,
                "unmatched": self.others + [item["text"] for item in self.links if not item["ids"]],
                "links": self.links, "others": self.others}


def looks(dislike="", withdraw="", wants="no"):
    """The second look's answer about one tag."""
    return {"dislike_words": dislike, "dislikes": "yes" if dislike else "no", "withdraw_words": withdraw, "wants": wants}


def read(state, message, pending=None, links=(), others=(), lang="ja", confirm=None, reply=None, **raw):
    """The reading of `message` when the review writes `raw` (a ledger item it leaves out stays as it is), the
    second look `confirm` (without it, the second look fails) and the call about an offer `reply` (without it, that
    call fails)."""
    review = {"meaning": "", "mentions": [], "relation": None, "max_price": None, "min_price": None, "currency": None,
              **({"q": "unanswered"} if pending else {}), **raw}
    return cc.ContextReader(Linker(links, others), NAMES,
                            lambda messages, schema: review if "meaning" in schema["properties"]
                            else {"reply": reply} if "reply" in schema["properties"] else confirm or {}
                            ).read(state, pending, message, lang)


# ---- the words of a message ----

def test_a_mention_is_grounded_in_its_words_their_english_or_two_letters_of_them():
    assert cc.grounded("苦手", "", "どうも苦手でして")
    assert cc.grounded("協力して", "Co op", "co opで遊びたい")  # spaces and case do not count
    assert cc.grounded("RPG", "", "ＲＰＧがいい")  # NFKC
    assert cc.grounded("グロテスク", "Gore", "グロいのはやだ")  # the model's word for the user's
    assert not cc.grounded("ホラー", "Horror", "もっと明るいのがいい")
    assert not cc.grounded("猫", "Cat", "ねこが出るやつ")


def test_a_message_names_an_item_by_a_word_of_its_label(monkeypatch):
    assert cc.names_item(["オンライン協力", "Online Co-Op"], "onlineはいらない")
    assert cc.names_item(["ホラー", "Horror"], "ホラーは苦手")
    assert not cc.names_item(["協力プレイ", "Co-op"], "coはいらない")
    # a two-letter word with a digit, as a word of its own
    assert cc.names_item(["2D", "2D"], "2Dはもういいや") and cc.names_item(["4X", "4X"], "やっぱり4xはなしで")
    assert not cc.names_item(["2D", "2D"], "12dのダイスが出てくるやつ")
    monkeypatch.setattr(cc, "NUMBER_WORD_NAMES", False)
    assert not cc.names_item(["2D", "2D"], "2Dはもういいや")


# ---- the ledger, the context and the schema ----

LONG = "パズルでホラー以外、Portalを作った会社の"


def test_the_ledger_numbers_the_conditions_in_order_with_the_turn_each_came_from():
    state = ChatState(include=["tag:puzzle", "tag:cute"], exclude=["tag:horror"], anchors=["400"],
                      relation="same_developer", max_price=10, min_price=2, recent=[
                          turn(LONG, {"include": ["tag:puzzle"], "exclude": ["tag:horror"], "anchors": ["400"],
                                      "relation": "same_developer"}, asked="tag:cute"),
                          turn(None, {"include": ["tag:cute"]}, {"key": "tag:cute", "answer": "yes"}, asked="price:10"),
                          turn("それで大丈夫", {"max_price": 10}, {"key": "price:10", "answer": "yes"}, asked="tag:co_op")])
    items = cc.ledger(state, NAMES, "ja", history(state))
    said = f"（[1]の発言「{LONG}」から）"
    assert [(item.id, item.kind, item.value, item.text) for item in items] == [
        ("c0", "include", "tag:puzzle", "「パズル」いま: 欲しい" + said),
        ("c1", "include", "tag:cute", "「かわいい」いま: 欲しい（[2]のボタンの答え）"),
        ("c2", "exclude", "tag:horror", "「ホラー」いま: 避ける" + said),
        ("c3", "anchor", "400", "基準のゲーム: Portal と同じ開発元" + said),
        ("c4", "max_price", 10.0, "予算: $10 以下（[3]の発言「それで大丈夫」を質問への答えとして）"),
        ("c5", "min_price", 2.0, "予算: $2 より上")]
    assert items[0].labels == ["パズル", "Puzzle"] and items[3].labels == ["Portal"]
    english = cc.ledger(state, NAMES, "en", history(state))
    assert english[0].text == "「Puzzle」いま: 欲しい" + said  # the prompt stays Japanese


def test_the_ledger_tells_a_reading_from_an_answer():
    state = ChatState(include=["tag:co_op", "tag:horror"], recent=[
        turn("友達と一緒にできるやつ", {"include": ["tag:co_op"]}, asked="tag:horror"),
        turn("怖いのもいける", {"include": ["tag:horror"]}, {"key": "tag:horror", "answer": "yes"}, asked="tag:puzzle")])
    items = cc.ledger(state, NAMES, "ja", history(state))
    assert items[0].text == "「協力プレイ」いま: 欲しい（[1]の発言「友達と一緒にできるやつ」から）"
    assert items[1].text == "「ホラー」いま: 欲しい（[2]の発言「怖いのもいける」を質問への答えとして）"


def test_the_context_shows_the_turns_the_ledger_the_question_and_the_message():
    state = ChatState(include=["tag:co_op"], exclude=["tag:horror"], max_price=10, recent=[
        turn("友達と一緒にできるやつ", {"include": ["tag:co_op"]}, asked="price:10"),
        turn("安めがいいな", {"max_price": 10}, {"key": "price:10", "answer": "yes"}, asked="tag:horror"),
        turn(None, {"exclude": ["tag:horror"]}, {"key": "tag:horror", "answer": "no"}, asked="tag:puzzle")])
    items = cc.ledger(state, NAMES, "ja", history(state))
    assert cc.render(history(state), items, "tag:puzzle", "頭を使うのは疲れる", NAMES, "ja") == "\n".join([
        "これまでの会話:",
        "[1] ユーザ: 「友達と一緒にできるやつ」",
        "    システムの読み取り: 欲しい: 協力プレイ",
        "    システムの質問: 予算は $10 以下がいい？",
        "[2] ユーザ: 「安めがいいな」（画面はこれを「予算は $10 以下がいい？」への「はい」として扱った）",
        "    システムの読み取り: 予算: $10 以下",
        "    システムの質問: 「ホラー」がいい？",
        "[3] ユーザ: （ボタン）「「ホラー」がいい？」に「いいえ」",
        "    システムの読み取り: 避ける: ホラー",
        "    システムの質問: 「パズル」がいい？",
        "いまの条件:",
        "c0: 「協力プレイ」いま: 欲しい（[1]の発言「友達と一緒にできるやつ」から）",
        "c1: 「ホラー」いま: 避ける（[3]のボタンの答え）",
        "c2: 予算: $10 以下（[2]の発言「安めがいいな」を質問への答えとして）",
        "質問中:",
        "q: 「パズル」がいい？（yes = 条件に入れる / no = 避ける）",
        "最新の発言: 「頭を使うのは疲れる」"])
    assert cc.render([], [], None, "何かある？", NAMES, "ja") == \
        "これまでの会話:\n（なし）\nいまの条件:\n（なし）\n最新の発言: 「何かある？」"


def test_the_context_shows_the_last_three_turns_at_most():
    text = cc.render([turn(f"{n}回目の話") for n in range(1, 5)], [], None, "次の話", NAMES, "ja")
    assert "[1]" not in text and "[2] ユーザ: 「2回目の話」" in text and "[4] ユーザ: 「4回目の話」" in text
    assert text.count("システムの読み取り: （条件なし）") == 3


def test_the_questions_line_says_what_a_yes_and_a_no_do():
    assert cc.question_text(NAMES, "tag:horror", "ja") == "「ホラー」がいい？（yes = 条件に入れる / no = 避ける）"
    assert cc.question_text(NAMES, "tag:horror", "en").startswith("「Horror」がいい？")
    assert cc.question_text(NAMES, "price:10", "ja") == "予算は $10 以下がいい？（yes = $10 以下にする / no = $10 より高いものにする）"
    assert cc.question_text(NAMES, None, "ja") == ""


def test_the_prompt_is_the_measured_one():
    """A change of the prompt needs a new run of eval/dialogue_context; then update this hash."""
    assert hashlib.sha256(cc.REVIEW_PROMPT.encode()).hexdigest() == \
        "b1a93c6531cb184430b03a9cefa54bc89a9cf62bacb7ec39a40a53dbad31ec2d"
    assert cc.REVIEW_PROMPT.index("\nq_words: ") < cc.REVIEW_PROMPT.index("\nq: ")  # the words before the answer
    assert len(cc.CONFIRM_PROMPT) == 1291
    assert hashlib.sha256(cc.CONFIRM_PROMPT.encode()).hexdigest() == \
        "49b4e3b5b668d78be95be4df1f6256663bdcca9b8f179137efd9beda30fc9fbe"
    assert hashlib.sha256(cc.OBJECTION_PROMPT.encode()).hexdigest() == \
        "fa771bdce3af90a125ff665f9bf9cb6ef91a21d17cf1c8a5576acf30d0ec2c43"
    assert hashlib.sha256(cc.REREAD_PROMPT.encode()).hexdigest() == \
        "4dcd732f20c7aabfd4cbc3302f29a4950402e024211c7573b4b9d691035ed75c"
    assert hashlib.sha256(cc.ADDRESS_PROMPT.encode()).hexdigest() == \
        "bb5b4f3e9300f34fe680819a699a00d922977a2191db5f0455ce38e2340739d8"
    assert hashlib.sha256(cc.TOPIC_PROMPT.encode()).hexdigest() == \
        "d49779e599768b8bc4e9290dd389532da107301b421a00db316509513759be91"
    assert hashlib.sha256(cc.SIDE_PROMPT.encode()).hexdigest() == \
        "b7b1391a6d9d49e4ccd3a4c08fac936e0eaf43589381d8d2a1551e1edf6f96d1"
    assert list(cc.SIDE_SCHEMA["properties"]) == ["plain", "side"]  # the plain sentence before the side


def test_the_second_look_shows_what_the_user_said_and_only_the_doubtful_conditions():
    state = ChatState(include=["tag:puzzle", "tag:horror"], max_price=5, recent=[
        turn("パズルっぽいの", {"include": ["tag:puzzle"]}, asked="tag:horror"),
        turn(None, {"include": ["tag:horror"]}, {"key": "tag:horror", "answer": "yes"}, asked="price:5"),
        turn("それで", {"max_price": 5}, {"key": "price:5", "answer": "yes"}, asked="tag:cute")])
    items = cc.ledger(state, NAMES, "ja", history(state))
    text = cc.confirm_text(history(state), items[1:], "ホラーじゃなくていいかな", NAMES, "ja")
    assert "ユーザ: 「パズルっぽいの」" in text and "ユーザ（最新の発言）: 「ホラーじゃなくていいかな」" in text
    assert "c0" not in text and "\nc1: 「ホラー」\nc2: " in text and "いま:" not in text
    schema = cc.confirm_schema(items[1:])
    assert schema["required"] == ["c1", "c2"]
    assert schema["properties"]["c1"]["required"] == ["dislike_words", "dislikes", "withdraw_words", "wants"]
    assert schema["properties"]["c2"]["required"] == ["withdraw_words", "wants"]


def test_the_schema_has_a_closed_choice_for_each_condition_with_its_present_status_first():
    items = cc.ledger(ChatState(include=["tag:co_op"], exclude=["tag:horror"], anchors=["400"], max_price=10,
                                min_price=2), NAMES, "ja", [])
    schema = cc.review_schema(items, "tag:puzzle")
    props = schema["properties"]
    assert [props[f"c{n}"]["enum"] for n in range(5)] == [
        ["want", "avoid", "drop"], ["avoid", "want", "drop"], ["keep", "drop"], ["keep", "drop"], ["keep", "drop"]]
    assert props["q"]["enum"] == ["unanswered", "want", "avoid", "either"]
    assert schema["required"] == list(props) == ["meaning", "c0", "c1", "c2", "c3", "c4", "q_words", "q",
                                                 "mentions", "relation", "max_price", "min_price", "currency"]
    assert props["mentions"]["maxItems"] == MAX_MENTIONS
    assert cc.review_schema(items, "price:10")["properties"]["q"]["enum"] == ["unanswered", "yes", "no", "either"]
    assert not {"q", "q_words"} & set(cc.review_schema([], None)["properties"])


def test_reading_the_review_keeps_what_is_well_formed():
    items = cc.ledger(ChatState(include=["tag:co_op"], exclude=["tag:horror"]), NAMES, "ja", [])
    assert cc.read_review(None, items, None) is None and cc.read_review({}, items, None) is None
    assert cc.read_review(["want"], items, None) is None
    mention = {"text": "パズル", "kind": "tag", "polarity": "include", "english": "Puzzle"}
    review = cc.read_review({"meaning": "あ" * 400, "c0": "avoid", "c1": "maybe", "q": "want",
                             "mentions": [mention, {"text": "x"}, "junk"], "relation": "friends", "max_price": -5,
                             "min_price": True, "currency": "EUR"}, items, None)
    assert len(review.meaning) == 300 and review.verdicts == {"c0": "reverse", "c1": "keep"}
    assert review.answer == "none"  # no question on screen
    assert [m.text for m in review.mentions] == ["パズル"]
    assert (review.relation, review.max_price, review.min_price, review.currency) == (None, None, None, None)
    review = cc.read_review({"q": "either", "q_words": "どっちでも", "c1": "drop", "max_price": 1500, "currency": "JPY",
                             "mentions": [mention] * (MAX_MENTIONS + 4)}, items, "tag:puzzle")
    assert (review.answer, review.quote) == ("either", "どっちでも") and review.verdicts == {"c0": "keep", "c1": "remove"}
    assert (review.max_price, review.currency, len(review.mentions)) == (1500.0, "JPY", MAX_MENTIONS)


# ---- the engine's rules (reconcile) ----

def test_conditions_the_review_keeps_stay_as_they_are():
    state = ChatState(include=["tag:co_op"], tentative=["tag:co_op"], turn=2,
                      recent=[turn("友達と一緒にできるやつ", {"include": ["tag:co_op"]}, asked="tag:horror")])
    reading = read(state, "どんなのがあるかな", pending="tag:horror", c0="want")
    assert reading.state == state and reading.fallback is None and reading.info["path"] == "review"
    assert reading.changes["removed"] == [] and reading.read == RecentRead() and reading.answered is None


TWO_MESSAGES = ChatState(include=["tag:puzzle"], exclude=["tag:horror"], recent=[
    turn("パズルっぽいの", {"include": ["tag:puzzle"]}, asked="tag:horror"),
    turn("怖いのはだめ", {"exclude": ["tag:horror"]}, {"key": "tag:horror", "answer": "no"}, asked="tag:cute")])


def test_a_condition_the_user_takes_back_is_dropped_and_not_asked_again():
    reading = read(TWO_MESSAGES, "パズルじゃなくてもいいかも", pending="tag:cute", c0="drop",
                   confirm={"c0": looks(withdraw="パズルじゃなくてもいいかも")})
    assert reading.state.include == [] and "tag:puzzle" in reading.state.asked
    assert reading.changes["removed"] == ["tag:puzzle"] and reading.changes["vetoed"] == []
    assert reading.state.turn == TWO_MESSAGES.turn  # DialogueEngine.apply counts the turn


def test_a_change_of_mind_need_not_name_the_condition_it_rules_out():
    reading = read(TWO_MESSAGES, "やっぱり思いっきり走り回りたい", pending="tag:cute", c0="drop",
                   confirm={"c0": looks(withdraw="思いっきり走り回りたい")})
    assert reading.state.include == [] and reading.changes["removed"] == ["tag:puzzle"]


def test_a_drop_the_second_look_does_not_confirm_is_vetoed():
    for confirm in ({"c0": looks(wants="yes")}, {"c0": looks()},  # still wanted; no words for it
                    {"c0": looks(withdraw="アクションがいい")}):  # words that nobody said
        reading = read(TWO_MESSAGES, "うーん、どうしようかな", pending="tag:cute", c0="drop", confirm=confirm)
        assert reading.state == TWO_MESSAGES and reading.changes["vetoed"] == ["c0"]


def test_an_earlier_message_shows_a_withdrawal_only_when_this_one_answers_nothing():
    earlier = {"c0": looks(withdraw="パズルっぽいの")}
    reading = read(TWO_MESSAGES, "え、それ関係ある？", pending="tag:cute", c0="drop", confirm=earlier)
    assert reading.changes["removed"] == ["tag:puzzle"]
    reading = read(TWO_MESSAGES, "結構好きかも", pending="tag:cute", c0="drop", q="want", q_words="結構好きかも", confirm=earlier)
    assert reading.changes["vetoed"] == ["c0"] and reading.state.include == ["tag:puzzle", "tag:cute"]
    reading = read(TWO_MESSAGES, "結構好きかも", pending="tag:cute", c1="drop", q="want", q_words="結構好きかも",
                   confirm={"c1": looks(wants="yes")})  # nor does an exclusion go
    assert reading.changes["vetoed"] == ["c1"] and reading.state.exclude == ["tag:horror"]


def test_a_quote_is_the_text_as_written_or_nearly():
    assert cc.quoted("10 ドルだと、安い", "うーん10ドルだと安いかな") and not cc.quoted("", "うーん")
    assert cc.quoted("金に糸目を付けない", "ボーナス出たし、金に糸目はつけない")
    assert not cc.quoted("マルチプレイ縛りはなしで", "こだわりはないかな、それと乗り物が動くのが楽しい")


def test_the_words_that_answer_the_question_take_nothing_else_back():
    reading = read(TWO_MESSAGES, "かわいさはどうでもいいよ", pending="tag:cute", c0="drop", q="either",
                   q_words="かわいさはどうでもいいよ", confirm={"c0": looks(withdraw="かわいさはどうでもいいよ")})
    assert reading.changes["vetoed"] == ["c0"] and reading.state.include == ["tag:puzzle"]
    state = TWO_MESSAGES
    reading = read(state, "お金は気にしない", pending="price:10", c0="drop", q="either", q_words="",
                   confirm={"c0": looks(withdraw="お金は気にしない")})  # the review gave the answer without its words
    assert reading.changes["vetoed"] == ["c0"] and reading.state.include == ["tag:puzzle"]


def test_when_the_second_look_fails_only_what_the_message_names_goes():
    reading = read(TWO_MESSAGES, "パズルはもういいや", pending="tag:cute", c0="drop", c1="want")
    assert reading.changes["removed"] == ["tag:puzzle"] and reading.changes["vetoed"] == ["c1"]
    assert reading.info["confirm_failed"] == "invalid output" and reading.fallback is None

    def complete(messages, schema):
        if "meaning" in schema["properties"]:
            return {"meaning": "", "c0": "avoid", "q": "unanswered", "mentions": []}
        raise TimeoutError("timed out")

    reading = cc.ContextReader(Linker(), NAMES, complete).read(TWO_MESSAGES, "tag:cute", "うーん", "ja")
    assert reading.state == TWO_MESSAGES and reading.info["confirm_failed"] == repr(TimeoutError("timed out"))
    assert cc.TIMINGS.get() is None


ONE_WANTED = ChatState(include=["tag:horror"], recent=[turn("ホラーで", {"include": ["tag:horror"]}, asked="tag:cute")])


def test_not_having_asked_for_it_is_no_dislike():
    message = "ホラーなんて頼んだっけ"  # the review takes it for a dislike
    for confirm in ({"c0": looks(withdraw=message)}, {"c0": looks("ホラー", message)}):  # its name alone shows none
        reading = read(ONE_WANTED, message, pending="tag:cute", c0="avoid", confirm=confirm)
        assert reading.changes["removed"] == ["tag:horror"] and reading.changes["reversed"] == []
        assert reading.state.include == [] and reading.state.exclude == []


def test_a_dislike_in_the_users_own_words_turns_a_wish_round():
    reading = read(ONE_WANTED, "ホラーは苦手なんだって", pending="tag:cute", c0="avoid",
                   confirm={"c0": looks("ホラーは苦手")})
    assert reading.changes["reversed"] == ["tag:horror"] and reading.changes["removed"] == []
    assert reading.state.include == [] and reading.state.exclude == ["tag:horror"]
    assert reading.read == RecentRead(exclude=["tag:horror"])
    misread = ChatState(include=["tag:horror"], recent=[
        turn("怖いのは夜眠れなくなる", {"include": ["tag:horror"]}, asked="tag:cute")])
    reading = read(misread, "さっき言ったよね？", pending="tag:cute", c0="avoid",
                   confirm={"c0": looks("夜眠れなくなる")})  # said in an earlier message
    assert reading.state.exclude == ["tag:horror"]
    reading = read(misread, "さっき言ったよね？", pending="tag:cute", c0="avoid",
                   confirm={"c0": looks("心臓に悪い")})  # said in none
    assert reading.state == misread


def test_a_new_exclusion_goes_only_when_the_second_look_reads_a_wish():
    links = [link("レース", ["tag:racing"], "exclude")]
    for answers, exclude in ((looks(withdraw="レースはパス", wants="yes"), []), (looks(wants="yes"), ["tag:racing"]),
                             (looks("レースはパス"), ["tag:racing"]), (looks(), ["tag:racing"])):
        reading = read(ONE_WANTED, "レースはパス", pending="tag:cute", links=links, confirm={"n0": answers})
        assert reading.state.exclude == exclude and reading.state.include == ["tag:horror"]
    assert read(ONE_WANTED, "レースはパス", pending="tag:cute", links=links).state.exclude == ["tag:racing"]  # it failed


def test_a_new_mention_turns_a_condition_round_only_if_the_review_does_too():
    reading = read(ONE_WANTED, "ホラーは苦手かも", pending="tag:cute", c0="want",
                   links=[link("ホラー", ["tag:horror"], "exclude")])
    assert reading.state.include == ["tag:horror"] and reading.state.exclude == []
    assert reading.changes["added"]["exclude"] == []


def test_a_condition_turned_to_wanted_is_tentative_and_one_turned_to_avoided_is_firm():
    state = ChatState(include=["tag:co_op"], exclude=["tag:horror"], recent=[
        turn("協力できるのでホラー以外", {"include": ["tag:co_op"], "exclude": ["tag:horror"]}, asked="tag:cute")])
    reading = read(state, "やっぱりホラーがいい、協力はなしで", pending="tag:cute", c0="avoid", c1="want",
                   links=[link("ホラー", ["tag:horror"]), link("協力", ["tag:co_op"], "exclude")],
                   confirm={"c0": looks("協力はなしで"), "c1": looks(wants="yes")})
    assert reading.state.include == ["tag:horror"] and reading.state.tentative == ["tag:horror"]
    assert reading.state.exclude == ["tag:co_op"]
    assert reading.changes["reversed"] == ["tag:co_op", "tag:horror"]
    assert reading.read == RecentRead(include=["tag:horror"], exclude=["tag:co_op"])


def test_a_mention_the_review_turns_round_need_not_be_in_the_messages_words():
    state = ChatState(exclude=["tag:horror"], recent=[turn("怖いのは勘弁", {"exclude": ["tag:horror"]}, asked="tag:puzzle")])
    reading = read(state, "やっぱり平気かも、ああいうの", pending="tag:puzzle", c0="want",
                   links=[link("ホラー", ["tag:horror"])], confirm={"c0": looks(wants="yes")})
    assert reading.changes["reversed"] == ["tag:horror"] and reading.state.include == ["tag:horror"]
    reading = read(state, "怖くても面白ければ", pending="tag:puzzle", c0="drop", confirm={"c0": looks(wants="yes")})
    assert reading.changes["removed"] == ["tag:horror"] and reading.state.include == []  # a wish needs both readings


def test_a_mention_whose_words_are_not_in_the_message_is_dropped():
    state = ChatState(recent=[turn("何か面白いの", {}, asked="tag:puzzle")])
    reading = read(state, "もっと明るい感じで", pending="tag:puzzle", others=["夏っぽい"],
                   links=[link("レース", ["tag:racing"]), link("明るい", ["tag:cute"], english="Cute")])
    assert reading.state.include == ["tag:cute"] and reading.state.tentative == ["tag:cute"]
    assert reading.changes["ungrounded"] == ["レース"]


def test_an_answer_needs_the_words_it_was_given_in():
    state = ChatState(include=["tag:co_op"], recent=[turn("協力できるの", {"include": ["tag:co_op"]}, asked="tag:cute")])
    racing = [link("レース", ["tag:racing"])]
    for words in ("", "かわいいのが好き"):  # none, or none of the message's
        reading = read(state, "レースゲームがやりたい", pending="tag:cute", q="want", q_words=words, links=racing)
        assert reading.changes["answer_vetoed"] and reading.answered is None
        assert reading.state.include == ["tag:co_op", "tag:racing"]  # the new condition stays
    # the words of another condition are no answer, unless they name the question's too
    assert read(state, "レースゲームが好き", pending="tag:cute", q="want", q_words="レースゲームが好き", links=racing).answered is None
    reading = read(state, "かわいいレースゲームが好き", pending="tag:cute", q="want", q_words="かわいいレースゲームが好き", links=racing)
    assert reading.answered == RecentAnswer(key="tag:cute", answer="yes") and "tag:cute" in reading.state.include


def test_an_answer_with_another_wish_after_it_gives_both():
    state = ChatState(recent=[turn("何か面白いの", {}, asked="tag:cute")])
    reading = read(state, "うん、それで。あとレースがいい", pending="tag:cute", q="want", q_words="うん、それで",
                   links=[link("レース", ["tag:racing"])])
    assert reading.answered == RecentAnswer(key="tag:cute", answer="yes")
    assert reading.state.include == ["tag:racing", "tag:cute"] and reading.state.tentative == ["tag:racing"]


def test_words_about_another_number_word_are_no_answer():
    state = ChatState(recent=[turn("ドット絵がいい", {}, asked="tag:2d")])
    assert read(state, "むしろ3Dはやらない", pending="tag:2d", q="avoid", q_words="むしろ3Dはやらない").answered is None
    reading = read(state, "2Dはやらない", pending="tag:2d", q="avoid", q_words="2Dはやらない")
    assert reading.answered == RecentAnswer(key="tag:2d", answer="no")


def test_the_words_of_a_new_condition_do_not_answer_the_budget_question_but_an_amount_does():
    state = ChatState(recent=[turn("何か面白いの", {}, asked="price:20")])
    assert read(state, "協力できるのがいい", pending="price:20", q="yes", q_words="協力できるのがいい",
                links=[link("協力できる", ["tag:co_op"])]).answered is None
    reading = read(state, "20ドルまでで協力できるの", pending="price:20", q="yes", q_words="20ドルまでで協力できるの",
                   links=[link("協力できる", ["tag:co_op"])])
    assert reading.answered == RecentAnswer(key="price:20", answer="yes") and reading.state.max_price == 20


def test_the_words_that_take_a_condition_back_do_not_exclude_a_tag_near_it():
    state = ChatState(include=["tag:online_co_op", "tag:cute"], recent=[
        turn("ネットで協力できるの", {"include": ["tag:online_co_op"]}, asked="tag:cute")])
    links = [link("協力", ["tag:co_op"], "exclude"), link("レース", ["tag:racing"], "exclude")]
    reading = read(state, "協力縛りはなしで、レースは嫌", c0="drop", links=links,
                   confirm={"c0": looks(withdraw="協力縛りはなしで"), "n0": looks("協力縛り"), "n1": looks("レースは嫌")})
    assert reading.changes["removed"] == ["tag:online_co_op"]
    assert reading.state.exclude == ["tag:racing"]  # another condition's words still exclude
    reading = read(state, "協力は嫌", c0="avoid", links=links[:1],  # not taken back but turned round
                   confirm={"c0": looks("協力は嫌"), "n0": looks("協力は嫌")})
    assert reading.state.exclude == ["tag:online_co_op", "tag:co_op"] and reading.state.include == ["tag:cute"]
    assert cc.same_words("協力縛り", ["協力", "Co-op"]) and not cc.same_words("レース", ["協力", "Co-op"])


def test_the_budget_goes_only_with_words_of_this_message_that_take_it_back():
    state = ChatState(max_price=5, recent=[turn("5ドルまで", {"max_price": 5}, asked="tag:cute")])
    raw = {"pending": "tag:cute", "c0": "drop", "q": "avoid", "q_words": "かわいいのは無しで"}
    for gone, wants in (("", "yes"), ("", "no"), ("5ドルまで", "no"), ("かわいいのは無しで", "no")):
        reading = read(state, "かわいいのは無しで", confirm={"c0": {"withdraw_words": gone, "wants": wants}}, **raw)
        assert reading.state.max_price == 5 and reading.changes["vetoed"] == ["c0"] and reading.answered.answer == "no"
    reading = read(state, "かわいいのは無しで、いいやつなら奮発する", **raw,
                   confirm={"c0": {"withdraw_words": "いいやつなら奮発する", "wants": "no"}})
    assert reading.state.max_price is None and reading.answered.answer == "no"


def test_a_mention_of_the_question_is_the_answer_to_it():
    state = ChatState(recent=[turn("何か面白いの", {}, asked="tag:cute")])
    reading = read(state, "かわいらしい絵柄がいいな", pending="tag:cute", links=[link("かわいらしい", ["tag:cute"])])
    assert reading.answered == RecentAnswer(key="tag:cute", answer="yes")
    assert reading.state.include == ["tag:cute"] and reading.state.tentative == []  # firm, as its button
    assert reading.changes["added"]["include"] == [] and reading.read == RecentRead(include=["tag:cute"])


@pytest.mark.parametrize("q, answer, include, exclude", [
    ("want", "yes", ["tag:cute"], []), ("avoid", "no", [], ["tag:cute"]), ("either", "no_preference", [], [])])
def test_an_answer_to_the_question_is_firm_as_its_button(q, answer, include, exclude):
    state = ChatState(recent=[turn("何か面白いの", {}, asked="tag:cute")])
    reading = read(state, "うーん、それはそうかも", pending="tag:cute", q=q, q_words="それはそうかも")
    assert reading.answered == RecentAnswer(key="tag:cute", answer=answer)
    assert (reading.state.include, reading.state.exclude, reading.state.tentative) == (include, exclude, [])
    assert reading.read == RecentRead(include=include, exclude=exclude)
    assert ("tag:cute" in reading.state.asked) == (q == "either")


@pytest.mark.parametrize("q, answer, max_price, min_price", [
    ("yes", "yes", 10.0, None), ("no", "no", None, 10.0), ("either", "no_preference", None, None)])
def test_an_answer_to_the_budget_question(q, answer, max_price, min_price):
    state = ChatState(include=["tag:co_op"], recent=[turn("協力できるの", {"include": ["tag:co_op"]}, asked="price:10")])
    reading = read(state, "そのくらいで", pending="price:10", q=q, q_words="そのくらいで")
    assert reading.answered == RecentAnswer(key="price:10", answer=answer)
    assert (reading.state.max_price, reading.state.min_price) == (max_price, min_price)
    assert reading.read == RecentRead(max_price=max_price, min_price=min_price)
    assert ("price:10" in reading.state.asked) == (q == "either")


def test_an_amount_the_message_states_wins_over_yes_or_no():
    state = ChatState(recent=[turn("何か面白いの", {}, asked="price:10")])
    reading = read(state, "15ドルまでなら", pending="price:10", q="yes", q_words="15ドルまでなら", max_price=15)
    assert reading.state.max_price == 15 and reading.read == RecentRead(max_price=15)
    assert reading.answered == RecentAnswer(key="price:10", answer="yes")


def test_prices_that_contradict_the_answer_or_each_other_change_nothing():
    state = ChatState(max_price=30, recent=[turn("30ドルまで", {"max_price": 30}, asked="price:10")])
    for words in ("10ドルまでじゃなくていい", ""):  # also when the answer itself does not count
        reading = read(state, "10ドルまでじゃなくていい", pending="price:10", q="no", q_words=words, max_price=10)
        assert (reading.state.max_price, reading.state.min_price, reading.answered) == (30, None, None)
    reading = read(state, "20ドル以上で10ドル以下", max_price=10, min_price=20)
    assert (reading.state.max_price, reading.state.min_price) == (30, None)


def test_yen_become_dollars_free_to_play_is_no_budget_and_a_new_amount_replaces_the_other_bound():
    state = ChatState(min_price=20, recent=[turn("何か面白いの", {})])
    assert read(state, "1500円くらいまで", max_price=1500, currency="JPY").state.max_price == 10.0
    reading = read(state, "やっぱり10ドルまでで", max_price=10)
    assert (reading.state.max_price, reading.state.min_price) == (10, None)
    assert read(state, "基本無料のやつがいい", max_price=0).state.max_price is None
    assert read(state, "タダで遊べるやつ", max_price=0).state.max_price == 0


def test_dropping_the_base_game_drops_its_relation():
    state = ChatState(anchors=["400"], relation="same_developer", recent=[
        turn("Portalと同じ会社のやつ", {"anchors": ["400"], "relation": "same_developer"}, asked="tag:puzzle")])
    reading = read(state, "Portalはもう関係なく探して", pending="tag:puzzle", c0="drop")
    assert reading.state.anchors == [] and reading.state.relation is None
    assert reading.changes["dropped_anchors"] == ["400"]
    reading = read(state, "別のゲームにする", pending="tag:puzzle", c0="drop",
                   confirm={"c0": {"withdraw_words": "別のゲームにする", "wants": "no"}})
    assert reading.changes["dropped_anchors"] == ["400"]
    # an answer to the question on screen says nothing about the game, whatever the second look makes of it
    for gone in ("", "うーん、パスで", "パスで"):
        reading = read(state, "うーん、パスで", pending="tag:puzzle", c0="drop", q="avoid", q_words="パスで",
                       confirm={"c0": {"withdraw_words": gone, "wants": "no"}})
        assert reading.state.anchors == ["400"] and reading.changes["vetoed"] == ["c0"]
        assert reading.answered == RecentAnswer(key="tag:puzzle", answer="no")


def test_a_new_base_game_takes_the_relation_the_message_states():
    state = ChatState(recent=[turn("何か面白いの", {}, asked="tag:puzzle")])
    reading = read(state, "Terrariaを作った会社のがいい", pending="tag:puzzle", relation="similar",
                   links=[link("Terraria", ["105600"], english="Terraria")])
    assert reading.state.anchors == ["105600"] and reading.state.relation == "same_developer"
    assert reading.state.tentative_relation
    assert reading.read == RecentRead(anchors=["105600"], relation="same_developer")


# ---- the reader ----

def test_the_reader_sends_the_prompt_and_the_context_and_keeps_each_calls_timings():
    state = ChatState(include=["tag:co_op"], recent=[turn("協力できるの", {"include": ["tag:co_op"]}, asked="tag:cute")])
    seen = []

    def complete(messages, schema):
        cc.TIMINGS.get().append({"model": "fake", "seconds": 0.1})
        seen.append((messages, schema))
        return {"meaning": "かわいいのは要らない", "c0": "want", "q_words": "かわいいのはいらない", "q": "avoid",
                "mentions": [{"text": "かわいい", "kind": "tag", "polarity": "exclude", "english": "Cute"}]}

    linker = Linker([link("かわいい", ["tag:cute"], "exclude", "Cute")])
    reading = cc.ContextReader(linker, NAMES, complete).read(state, "tag:cute", "  かわいいのはいらない ", "ja")
    items = cc.ledger(state, NAMES, "ja", history(state))
    messages, schema = seen[0]
    assert messages == [{"role": "system", "content": cc.REVIEW_PROMPT},
                        {"role": "user", "content": cc.render(history(state), items, "tag:cute", "かわいいのはいらない",
                                                              NAMES, "ja")}]
    assert schema == cc.review_schema(items, "tag:cute")
    assert [mention.text for mention in linker.mentions] == ["かわいい"]
    assert reading.info["calls"] == [{"model": "fake", "seconds": 0.1}] and cc.TIMINGS.get() is None
    assert reading.info["prompt_chars"] == sum(len(message["content"]) for message in messages)
    assert reading.info["meaning"] == "かわいいのは要らない" and reading.info["links"] == linker.links
    assert reading.answered == RecentAnswer(key="tag:cute", answer="no") and reading.state.exclude == ["tag:cute"]
    assert reading.read == RecentRead(exclude=["tag:cute"]) and reading.unmatched == []


@pytest.mark.parametrize("failure", [OSError("refused"), TimeoutError("timed out"), ValueError("not JSON")])
def test_a_review_that_fails_changes_nothing(failure):
    def complete(messages, schema):
        raise failure

    reading = cc.ContextReader(Linker(), NAMES, complete).read(ONE_WANTED, "tag:cute", "それはどうかな", "ja")
    assert reading.state is ONE_WANTED and reading.fallback == repr(failure) and reading.info["path"] == "fallback"
    assert reading.read == RecentRead() and reading.answered is None and reading.changes == {}
    assert cc.TIMINGS.get() is None


@pytest.mark.parametrize("raw", [{}, [], None, "want"])
def test_an_output_that_is_not_a_review_changes_nothing(raw):
    reading = cc.ContextReader(Linker(), NAMES, lambda messages, schema: raw).read(ONE_WANTED, None, "ふーん", "ja")
    assert reading.state is ONE_WANTED and reading.fallback == "invalid review" and reading.info["raw"] == raw


def test_a_link_call_that_fails_changes_nothing():
    class Broken(Linker):
        def link_mentions(self, text, mentions):
            raise TimeoutError("link")

    reading = cc.ContextReader(Broken(), NAMES, lambda messages, schema: {"c0": "drop"}).read(
        ONE_WANTED, None, "ホラーはもういい", "ja")
    assert reading.state is ONE_WANTED and reading.fallback == repr(TimeoutError("link"))


def test_an_output_cut_off_at_the_token_cap_is_asked_for_once_more():
    outputs = [{}, {"meaning": "", "q_words": "うん", "q": "want", "mentions": []}, {"to": "question"}]
    reading = cc.ContextReader(Linker(), NAMES, lambda messages, schema: outputs.pop(0)).read(
        ChatState(recent=[turn("何か面白いの", {}, asked="tag:cute")]), "tag:cute", "うん", "ja")
    assert reading.fallback is None and reading.answered == RecentAnswer(key="tag:cute", answer="yes") and not outputs
    calls = []
    reading = cc.ContextReader(Linker(), NAMES, lambda messages, schema: calls.append(1) or {}).read(
        ONE_WANTED, "tag:cute", "うん", "ja")
    assert len(calls) == cc.TRIES and reading.fallback and reading.state is ONE_WANTED


# ---- a reply to an offer (chat_offer.py): "no 3D tag: only the 2D games instead?" ----

def offered(side="include", key="tag:2d", include=("tag:puzzle",)):
    offer = {"key": key, "side": side, "words": "3Dゲーム"}
    return ChatState(include=list(include), pending=key, offer=offer, turn=1,
                     recent=[{"user": "3Dゲームは苦手なパズル好き", "read": {"include": list(include)}, "asked": key,
                              "offer": offer}])


def test_an_offer_is_asked_as_one_with_yes_and_no():
    state = offered()
    items = cc.ledger(state, NAMES, "ja", history(state))
    text = cc.render(history(state), items, "tag:2d", "うん", NAMES, "ja", state.offer)
    question = "「2D」のゲームだけに絞る？"
    assert f"    システムの質問: {question}\n" in text
    assert f"q: {question}（yes = 絞る / no = 断る。「3Dゲーム」に合うタグがないので、その代わり）" in text
    assert cc.review_schema(items, "tag:2d", state.offer)["properties"]["q"]["enum"] == cc.PRICE_ANSWERS
    assert cc.review_schema(items, "tag:2d")["properties"]["q"]["enum"] == cc.TAG_ANSWERS
    assert "「2D」のゲームを外す？（yes = 外す / no = 断る。" in \
        cc.question_text(NAMES, "tag:2d", "ja", offered("exclude").offer)


@pytest.mark.parametrize("side, q, words, include, exclude, answered", [
    ("include", "yes", "うん", ["tag:puzzle", "tag:2d"], [], "yes"),
    ("exclude", "yes", "うん", ["tag:puzzle"], ["tag:2d"], "no"),
    ("include", "no", "それはいいや", ["tag:puzzle"], [], "no_preference"),  # not "avoid 2D"
    ("exclude", "no", "それはいいや", ["tag:puzzle"], [], "no_preference"),
    ("include", "either", "どっちでも", ["tag:puzzle"], [], "no_preference"),
    ("include", "yes", "3Dじゃなければいいよ", ["tag:puzzle", "tag:2d"], [], "yes"),  # about the offer's own words
])
def test_a_typed_reply_to_an_offer(side, q, words, include, exclude, answered):
    reading = read(offered(side), words, "tag:2d", q=q, q_words=words)
    assert (reading.state.include, reading.state.exclude) == (include, exclude)
    assert reading.answered == RecentAnswer(key="tag:2d", answer=answered)


def test_a_declined_offer_whose_tag_the_message_also_rules_out_excludes_it():
    reading = read(offered(), "いや、2Dも苦手", "tag:2d", [link("2D", ["tag:2d"], "exclude", "2D")], q="no", q_words="いや",
                   confirm={"n0": looks("2Dも苦手")})
    assert reading.state.exclude == ["tag:2d"] and reading.state.include == ["tag:puzzle"]
    # to an ordinary question, "either" and a mention do not add up to a no
    plain = offered().model_copy(update={"offer": None})
    assert read(plain, "2Dはどっちでも", "tag:2d", [link("2D", ["tag:2d"], "exclude", "2D")], q="either",
                q_words="どっちでも").state.exclude == []


@pytest.mark.parametrize("side, reply, include, exclude", [
    ("include", "accept", ["tag:puzzle", "tag:2d"], []), ("exclude", "accept", ["tag:puzzle"], ["tag:2d"]),
    ("include", "decline", ["tag:puzzle"], []), ("exclude", "decline", ["tag:puzzle"], []),
    ("include", "other", ["tag:puzzle"], []),
])
def test_whether_an_offer_is_taken_is_judged_apart_from_the_review(side, reply, include, exclude):
    # the review says the opposite, and copied the question for the answer's words
    reading = read(offered(side), "…", "tag:2d", reply=reply, q="no" if reply == "accept" else "yes",
                   q_words="「2D」のゲームだけに絞る？")
    assert (reading.state.include, reading.state.exclude) == (include, exclude)
    assert reading.info["offer_reply"] == reply
    assert (reading.answered is None) == (reply == "other")


def test_a_reply_that_takes_the_offer_may_add_a_wish_and_withdraws_nothing():
    links = [link("ホラー", ["tag:horror"], english="Horror")]
    state = read(offered(), "はい、あとホラーもいいな", "tag:2d", links, reply="accept", q="unanswered").state
    assert set(state.include) == {"tag:puzzle", "tag:2d", "tag:horror"}
    # "いや、いいです" declines the offer: its words do not take the puzzle games back
    declined = read(offered(), "いや、いいです", "tag:2d", reply="decline", c0="drop",
                    confirm={"c0": looks(withdraw="いや、いいです")})
    assert declined.state.include == ["tag:puzzle"] and declined.state.exclude == []


def test_the_question_apart_shows_only_the_words_the_offer_and_the_reply():
    seen = []

    def complete(messages, schema):
        seen.append((messages, schema))
        return {"reply": "accept"} if "reply" in schema["properties"] else {"meaning": "", "q": "unanswered", "mentions": []}

    state = offered()
    cc.ContextReader(Linker(), NAMES, complete).read(state, "tag:2d", "うん", "ja")
    (apart,) = [messages for messages, schema in seen if "reply" in schema["properties"]]
    assert apart[1]["content"].splitlines() == [
        "ユーザの前の発言にあった言葉: 「3Dゲーム」", "システムの提案（その言葉の代わり）: 「「2D」のゲームだけに絞る？」", "ユーザの返事: 「うん」"]
    seen.clear()  # an ordinary question has no such call
    cc.ContextReader(Linker(), NAMES, complete).read(state.model_copy(update={"offer": None}), "tag:2d", "うん", "ja")
    assert not [1 for _, schema in seen if "reply" in schema["properties"]]


# ---- the prices a message states ----

@pytest.mark.parametrize("message, given, kept", [
    # the review converts yen itself, and calls the result yen or gets it wrong
    ("1000円以下だと嬉しい", {"max_price": 6.7, "currency": "JPY"}, (None, 6.67)),
    ("安いのがいい、１，０００円以下", {"max_price": 580, "currency": "JPY"}, (None, 6.67)),
    ("2000円くらいまでで", {"max_price": 14, "currency": "USD"}, (None, 13.33)),
    ("1000円以下", {"max_price": 1000, "currency": "JPY"}, (None, 6.67)),
    ("500円から1500円くらい", {"max_price": 1500, "min_price": 500, "currency": "JPY"}, (3.33, 10.0)),
    ("15ドルまで", {"max_price": 15, "currency": "USD"}, (None, 15.0)),
    # not written as a number with its unit: the review's reading stands
    ("千円以下のやつ", {"max_price": 1000, "currency": "JPY"}, (None, 6.67)),
    ("ワンコインで買えるやつ", {"max_price": 500, "currency": "JPY"}, (None, 3.33)),
    ("無料のやつがいい", {"max_price": 0, "currency": "USD"}, (None, 0.0)),
    # the amount of a question the user passed over, which the message does not speak of
    ("うん、それでお願い", {"max_price": 5, "currency": "USD"}, (None, None)),
    ("2Dも苦手なんだよなあ", {"max_price": 5, "min_price": 0, "currency": "USD"}, (None, None)),
    ("さっきの予算でいいよ", {"max_price": 5, "currency": "USD"}, (None, 5.0)),
])
def test_a_price_is_the_messages_own(message, given, kept):
    state = ChatState(include=["tag:puzzle"], asked=["price:5", "tag:cute"], pending="tag:cute", turn=2,
                      recent=[turn("パズルがいい", {"include": ["tag:puzzle"]}, asked="price:5"),
                              turn("3Dは苦手", asked="tag:cute")])
    after = read(state, message, "tag:cute", **given).state
    assert (after.min_price, after.max_price) == kept


def test_a_budget_the_review_repeats_is_not_taken_for_the_messages_amount():
    state = ChatState(max_price=10, turn=1, recent=[turn("10ドルまで", {"max_price": 10})])
    for message in ("5ドル超えてもいいです", "1000円超えてもいいです"):
        assert read(state, message, max_price=10, currency="USD").state.max_price == 10


def test_the_price_question_on_screen_may_name_the_amount():
    state = ChatState(asked=["price:5"], pending="price:5", turn=1, recent=[turn("パズルがいい", asked="price:5")])
    assert read(state, "それでいいよ", "price:5", q="yes", q_words="それでいいよ", max_price=5, currency="USD").state.max_price == 5


# ---- the reread: the user's own words again, one message at a time ----

def reread(state, message, stances, pending=None, links=(), confirm=None, objects=None, sides=None, to=None,
           about=None, **raw):
    """`read`, with the reread's answers: {message: {label: stance}} ("none" for the rest), whether the message
    objects to the reading ("yes" / "no"; without it, that call fails), and the side it speaks on: {label: side}, or
    {(label, message): side} for one message (that call fails for the rest); `to`: whom it speaks to while a question
    is on the screen, `about`: what it is about (without them, those calls fail). Also gives what was asked of the reread: [(message, labels)]."""
    review = {"meaning": "", "mentions": [], "relation": None, "max_price": None, "min_price": None, "currency": None,
              **({"q": "unanswered"} if pending else {}), **raw}
    asked = []
    addressed.clear()

    def complete(messages, schema):
        if "meaning" in schema["properties"]:
            return review
        if messages[0]["content"] == cc.OBJECTION_PROMPT:
            return {"objects": objects} if objects else {}
        if messages[0]["content"] == cc.ADDRESS_PROMPT:
            addressed.append(messages[1]["content"])
            return {"to": to} if to else {}
        if messages[0]["content"] == cc.TOPIC_PROMPT:
            return {"about": about} if about else {}
        if messages[0]["content"] == cc.SIDE_PROMPT:
            thing, said = (line.split("「", 1)[1][:-1] for line in messages[1]["content"].split("\n"))
            side = (sides or {}).get((thing, said), (sides or {}).get(thing))
            return {"plain": "", "side": side} if side else {}
        if messages[0]["content"] != cc.REREAD_PROMPT:
            return confirm or {}
        said, _, *lines = messages[1]["content"].split("\n")
        said, labels = said[len("発言: 「"):-1], [line.split(": ", 1)[1].split("（")[0] for line in lines]
        asked.append((said, labels))
        return {f"p{i}": {"words": "", "stance": stances.get(said, {}).get(label, "none")}
                for i, label in enumerate(labels)}

    return cc.ContextReader(Linker(links), NAMES, complete).read(state, pending, message, "ja"), asked


addressed: list[str] = []  # what the last `reread` asked with ADDRESS_PROMPT


MISREAD = ChatState(include=["tag:horror", "tag:puzzle"], recent=[
    turn("怖くないパズル", {"include": ["tag:horror", "tag:puzzle"]}, asked="tag:co_op")])


def test_a_protest_turns_round_what_the_users_words_say_the_opposite_of():
    said = {"怖くないパズル": {"ホラー": "avoid", "パズル": "want"}}
    # the second look alone would only drop it: the protest names nothing
    reading, asked = reread(MISREAD, "怖くないって書いたよね？", said, pending="tag:co_op", c0="avoid",
                            confirm={"c0": looks(withdraw="怖くないって書いたよね")})
    assert (reading.state.include, reading.state.exclude) == (["tag:puzzle"], ["tag:horror"])
    assert reading.changes["reversed"] == ["tag:horror"] and asked == [("怖くないパズル", ["ホラー", "パズル"])]


def test_what_was_read_right_from_the_same_words_stays():
    said = {"怖くないパズル": {"ホラー": "avoid", "パズル": "want"}}
    reading, _ = reread(MISREAD, "怖くないって書いたよね？", said, pending="tag:co_op", c0="avoid", c1="drop",
                        confirm={"c1": looks(withdraw="怖くないって書いたよね")})
    assert (reading.state.include, reading.state.exclude) == (["tag:puzzle"], ["tag:horror"])
    # without a misreading it is the second look's: the user takes it back
    reading, _ = reread(MISREAD, "そういうのはもういいや", {"怖くないパズル": {"ホラー": "want", "パズル": "want"}},
                        pending="tag:co_op", c1="drop", confirm={"c1": looks(withdraw="もういいや")})
    assert reading.state.include == ["tag:horror"]


def test_a_protest_taken_for_nothing_or_for_a_no_to_the_question_is_seen():
    said = {"怖くないパズル": {"ホラー": "avoid", "パズル": "want"}}
    for raw in ({}, {"q": "avoid", "q_words": "無理って言ったじゃん"}):
        reading, _ = reread(MISREAD, "いやいや、無理って言ったじゃん", said, pending="tag:co_op", objects="yes", **raw)
        assert (reading.state.include, reading.state.exclude) == (["tag:puzzle"], ["tag:horror"])  # no co-op in it
        # nothing says that it is a protest, so one wrong reread must not turn a right condition round
        for objects in ("no", None):
            reading, _ = reread(MISREAD, "へえ、そうなんだ", said, pending="tag:co_op", objects=objects)
            assert (reading.state.include, reading.state.exclude) == (["tag:horror", "tag:puzzle"], [])
    # a no that names what was asked is an answer, and nothing is read again
    reading, asked = reread(MISREAD, "協力はなしで", said, pending="tag:co_op", q="avoid", q_words="協力はなしで")
    assert reading.state.exclude == ["tag:co_op"] and asked == []
    # nor is it for an answer about the budget, which seldom names the amount
    reading, asked = reread(MISREAD, "値段は高くてもいい", said, pending="price:10", q="no", q_words="値段は高くてもいい")
    assert reading.state.include == ["tag:horror", "tag:puzzle"] and asked == []


def test_a_condition_is_held_against_every_message_it_was_read_from():
    state = ChatState(include=["tag:horror"], recent=[
        turn("怖いの大好き", {"include": ["tag:horror"]}, asked="tag:co_op"),
        turn("2Dがいいなんて言ってない", {"include": ["tag:horror"]}, asked="tag:cute")])
    first, later = "怖いの大好き", "2Dがいいなんて言ってない"
    reading, asked = reread(state, "え？", {first: {"ホラー": "want"}, later: {"ホラー": "avoid"}}, pending="tag:cute",
                            c0="avoid", confirm={"c0": looks(wants="yes")})
    assert reading.state.include == ["tag:horror"] and [text for text, _ in asked] == [later, first]
    reading, _ = reread(state, "え？", {first: {"ホラー": "avoid"}}, pending="tag:cute", c0="avoid",
                        confirm={"c0": looks(wants="yes")})
    assert reading.state.exclude == ["tag:horror"]
    # a button is the user's word, whatever was typed before it
    pressed = ChatState(include=["tag:horror"], recent=[
        turn(first, {"include": ["tag:horror"]}, asked="tag:horror"),
        turn(None, {"include": ["tag:horror"]}, {"key": "tag:horror", "answer": "yes"}, asked="tag:cute")])
    assert cc.ledger(pressed, NAMES, "ja", history(pressed))[0].origin == ()


def test_a_condition_the_words_never_spoke_of_goes_when_the_user_objects_to_it_by_name():
    state = ChatState(include=["tag:cute", "tag:puzzle"], recent=[
        turn("かわいいキャラが出るの", {"include": ["tag:cute", "tag:puzzle"]}, asked="tag:co_op")])
    said = {"かわいいキャラが出るの": {"かわいい": "want"}}
    reading, _ = reread(state, "え、パズル？", said, pending="tag:co_op", c1="avoid", confirm={"c1": looks(wants="yes")})
    assert (reading.state.include, reading.state.exclude) == (["tag:cute"], [])
    # a second look that saw a dislike still turns it round, and a failed reread settles nothing
    reading, _ = reread(state, "パズルは苦手なんだって", said, pending="tag:co_op", c1="avoid",
                        confirm={"c1": looks("パズルは苦手")})
    assert reading.state.exclude == ["tag:puzzle"]


def test_a_new_wish_is_not_kept_as_an_exclusion():
    state = ChatState(include=["tag:co_op"], recent=[turn("協力できるの", {"include": ["tag:co_op"]}, asked="tag:cute")])
    message = "やっぱりホラーがいい"
    said = {"協力できるの": {"協力プレイ": "want"}, message: {"ホラー": "want"}}
    reading, _ = reread(state, message, said, pending="tag:cute", c0="drop",
                        links=[link("ホラー", ["tag:horror"], "exclude", "Horror")],
                        confirm={"c0": looks(withdraw=message)})
    assert (reading.state.include, reading.state.exclude) == (["tag:horror"], [])
    said[message] = {"ホラー": "avoid"}
    reading, _ = reread(state, message, said, pending="tag:cute",
                        links=[link("ホラー", ["tag:horror"], "exclude", "Horror")],
                        confirm={"n0": looks("ホラー")})
    assert (reading.state.include, reading.state.exclude) == (["tag:co_op"], ["tag:horror"])


def test_a_base_game_the_words_wanted_none_of_goes_and_is_not_excluded():
    state = ChatState(anchors=["400"], recent=[turn("Portalは合わなかった", {"anchors": ["400"]}, asked="tag:cute")])
    reading, _ = reread(state, "合わなかったって言ったのに", {"Portalは合わなかった": {"Portal": "avoid"}},
                        pending="tag:cute", confirm={"c0": looks(withdraw="合わなかったって言ったのに")})
    assert reading.state.anchors == [] and reading.state.exclude == []


def test_a_base_game_goes_only_when_the_second_look_agrees():
    state = ChatState(anchors=["400"], recent=[turn("Portalっぽいの", {"anchors": ["400"]}, asked="tag:cute")])
    said = {"Portalっぽいの": {"Portal": "avoid"}}  # a wrong reread
    reading, _ = reread(state, "パズルじゃないの？", said, pending="tag:cute", c0="drop",
                        confirm={"c0": looks(wants="yes")})
    assert reading.state.anchors == ["400"]
    # the protest was taken for an answer: the words of the earlier message still count
    bored = ChatState(anchors=["400"], recent=[turn("Portalは飽きた", {"anchors": ["400"]}, asked="tag:cute")])
    reading, _ = reread(bored, "飽きたって言ってるのに", {"Portalは飽きた": {"Portal": "avoid"}}, pending="tag:cute", c0="drop",
                        q="avoid", q_words="飽きたって言ってるのに", confirm={"c0": looks(withdraw="Portalは飽きた")})
    assert reading.state.anchors == [] and reading.state.exclude == []


def test_the_words_of_a_protest_do_not_put_the_misreading_back():
    state = ChatState(exclude=["tag:horror"], recent=[
        turn("ホラーみたいなのない？", {"exclude": ["tag:horror"]}, asked="tag:cute")])
    reading, _ = reread(state, "え、ホラーは別に嫌じゃないよ？", {"ホラーみたいなのない？": {"ホラー": "want"}},
                        pending="tag:cute", c0="drop", links=[link("ホラー", ["tag:horror"], "exclude")])
    assert (reading.state.include, reading.state.exclude) == (["tag:horror"], [])


def test_a_protest_that_names_the_condition_is_no_restatement_of_it():
    wrongly_out = ChatState(exclude=["tag:horror"], recent=[
        turn("ホラーみたいなのない？", {"exclude": ["tag:horror"]}, asked="tag:cute")])
    said = {"ホラーみたいなのない？": {"ホラー": "want"}}
    message, again = "ホラー嫌だなんて言った？", [link("ホラー", ["tag:horror"], "exclude")]
    reading, _ = reread(wrongly_out, message, said, pending="tag:cute", links=again, objects="yes")
    assert (reading.state.include, reading.state.exclude) == (["tag:horror"], [])
    # and the one turned round is not turned back by the same words read once more ("怖いのが好きだなんて言った？")
    message, again = "ホラーが好きだなんて言った？", [link("ホラー", ["tag:horror"], "exclude")]
    said = {"怖くないパズル": {"ホラー": "avoid", "パズル": "want"}, message: {"ホラー": "want"}}
    reading, _ = reread(MISREAD, message, said, pending="tag:co_op", c0="avoid", links=again)
    assert (reading.state.include, reading.state.exclude) == (["tag:puzzle"], ["tag:horror"])
    # a right exclusion said once more stays: its first words agree with it
    reading, _ = reread(ChatState(exclude=["tag:horror"], recent=[
        turn("ホラー以外で", {"exclude": ["tag:horror"]}, asked="tag:cute")]), "ホラーはダメって言ったよね",
        {"ホラー以外で": {"ホラー": "avoid"}}, pending="tag:cute", links=[link("ホラー", ["tag:horror"], "exclude")],
        objects="yes")
    assert reading.state.exclude == ["tag:horror"]


RIGHT = ChatState(include=["tag:horror", "tag:puzzle"], recent=[
    turn("ホラーなパズル", {"include": ["tag:horror", "tag:puzzle"]}, asked="tag:cute")])
RIGHT_WORDS = {"ホラーなパズル": {"ホラー": "want", "パズル": "want"}}


def test_a_protest_that_agrees_with_a_condition_leaves_it_as_it_is():
    message = "ホラー嫌だなんて言った？"
    took_back = {"c0": looks(withdraw=message)}  # the review and the second look go by the word 嫌

    def after(**given):
        return reread(RIGHT, message, RIGHT_WORDS, pending="tag:cute", c0="avoid", confirm=took_back,
                      **{"sides": {"ホラー": "for"}, "objects": "yes", **given})[0]

    reading = after(links=[link("ホラー", ["tag:horror", "tag:online_co_op"], "exclude")])
    assert (reading.state.include, reading.state.exclude) == (["tag:horror", "tag:puzzle"], [])  # no online co-op
    assert reading.changes["kept"] == ["tag:horror"] and reading.changes["removed"] == []
    assert reading.changes["added"] == {"include": [], "exclude": [], "anchors": []}
    # both are needed: words for it that object to nothing can be a goodbye ("好きだけど今日は別のがいい")
    for given in ({"objects": "no"}, {"objects": None}, {"sides": {"ホラー": "against"}}, {"sides": {}}):
        reading = after(**given)
        assert reading.state.include == ["tag:puzzle"] and reading.changes["kept"] == []
        assert reading.changes["removed"] == ["tag:horror"]

    # the same for what is avoided, and for a base game
    avoided = ChatState(exclude=["tag:horror"], anchors=["400"], recent=[
        turn("Portalみたいで怖くないの", {"exclude": ["tag:horror"], "anchors": ["400"]}, asked="tag:cute")])
    said = {"Portalみたいで怖くないの": {"ホラー": "avoid", "Portal": "want"}}
    reading, _ = reread(avoided, "ホラーが好きなんて言った？", said, pending="tag:cute", c0="want", objects="yes",
                        sides={"ホラー": "against"}, links=[link("ホラー", ["tag:horror"], "include")])
    assert reading.state.exclude == ["tag:horror"] and reading.changes["kept"] == ["tag:horror"]
    reading, _ = reread(avoided, "Portal嫌いだなんて言った？", said, pending="tag:cute", c1="drop", objects="yes",
                        sides={"Portal": "for"})
    assert reading.state.anchors == ["400"]


def test_a_condition_the_words_never_spoke_of_is_not_kept_by_a_protest():
    state = ChatState(include=["tag:cute"], exclude=["tag:2d"], recent=[
        turn("かわいいの、3Dは苦手", {"include": ["tag:cute"], "exclude": ["tag:2d"]}, asked="tag:co_op")])
    # the reread takes 3D for 2D too, and alone "2Dは苦手だってば" speaks against 2D
    said = {"かわいいの、3Dは苦手": {"かわいい": "want", "2D": "avoid"}}
    reading, _ = reread(state, "2Dなんて言ってない", said, pending="tag:co_op", c1="drop", objects="yes",
                        sides={"2D": "against"}, confirm={"c1": looks(wants="yes")})
    assert (reading.state.include, reading.state.exclude) == (["tag:cute"], [])
    # an amount of money is no other number of 2D
    assert cc._other_number(["2D", "2D"], "3Dは苦手") and not cc._other_number(["2D", "2D"], "2Dか3Dの")
    assert not cc._other_number(["2D", "2D"], "平面ので1000円以下") and not cc._other_number(["Portal 2"], "3人で遊べる")


def test_what_the_message_does_not_speak_of_stays_beside_what_it_does():
    message = "ホラー嫌だなんて言った？"
    reading, _ = reread(RIGHT, message, RIGHT_WORDS, pending="tag:cute", c0="avoid", c1="drop", objects="yes",
                        sides={"ホラー": "for"}, confirm={"c1": looks(withdraw=message)})
    assert reading.state.include == ["tag:horror", "tag:puzzle"] and reading.changes["kept"] == ["tag:horror"]
    # a change of mind about the one: the other goes too only when the message speaks against it
    message = "ホラーはもういいや"
    both = {"c0": looks(withdraw=message), "c1": looks(withdraw=message)}
    for side, left in (("none", ["tag:puzzle"]), ("against", [])):
        reading, _ = reread(RIGHT, message, RIGHT_WORDS, pending="tag:cute", c0="drop", c1="drop", confirm=both,
                            sides={"ホラー": "against", "パズル": side})
        assert reading.state.include == left


def test_a_condition_the_review_leaves_goes_when_the_message_speaks_against_it():
    message = "ホラーやめてかわいいのにして"
    for wants, left in (("no", ["tag:puzzle"]), ("yes", ["tag:horror", "tag:puzzle"])):  # the second look decides
        reading, _ = reread(RIGHT, message, RIGHT_WORDS, pending="tag:co_op", sides={"ホラー": "against"},
                            links=[link("ホラー", ["tag:horror"], "exclude"), link("かわいい", ["tag:cute"])],
                            confirm={"c0": looks(withdraw="ホラーやめて", wants=wants)})
        assert reading.state.include == left + ["tag:cute"]
    # a base game would go without a second look, so the review must say it
    state = ChatState(anchors=["400"], recent=[turn("Portalっぽいの", {"anchors": ["400"]}, asked="tag:cute")])
    reading, _ = reread(state, "Portalはもう持ってるから似たやつで", {}, pending="tag:cute", sides={"Portal": "against"})
    assert reading.state.anchors == ["400"]


def test_a_condition_the_message_speaks_for_is_told_as_kept():
    message = "ホラー好きなんだけど？"  # the review leaves it: the reply must not say that it was added
    for side, kept in (("for", ["tag:horror"]), ("none", []), (None, [])):
        reading, _ = reread(RIGHT, message, RIGHT_WORDS, pending="tag:cute", sides={"ホラー": side} if side else {})
        assert reading.state.include == ["tag:horror", "tag:puzzle"] and reading.changes["kept"] == kept


def test_the_answer_beside_a_protest_counts_unless_its_words_are_the_protest():
    given = dict(pending="tag:cute", c0="avoid", objects="yes", sides={"ホラー": "for"},
                 confirm={"c0": looks(withdraw="ホラーじゃないと嫌")})
    reading, _ = reread(RIGHT, "うん。ホラー嫌だなんて言ってないけど", RIGHT_WORDS, q="want", q_words="うん", **given)
    assert reading.state.include == ["tag:horror", "tag:puzzle", "tag:cute"]
    message = "ホラー嫌だなんて言った？"
    reading, _ = reread(RIGHT, message, RIGHT_WORDS, q="avoid", q_words=message, **given)
    assert (reading.state.include, reading.state.exclude) == (["tag:horror", "tag:puzzle"], [])


def test_a_protest_is_no_answer_to_the_question_on_screen():
    words = {"怖くないパズル": {"ホラー": "avoid", "パズル": "want"}}
    protest = "え、逆なんだけど"  # the review took it for a no to the budget: "more than $10"
    for amounts in ({}, {"min_price": 10}, {"max_price": 10}):
        reading, _ = reread(MISREAD, protest, words, pending="price:10", to="reading", objects="yes", about="none",
                            sides={("ホラー", "怖くないパズル"): "against"}, q="no", q_words=protest, **amounts)
        assert reading.state.min_price is None and reading.state.max_price is None and reading.answered is None
        # and heard as a protest, it puts the misread condition right
        assert reading.state.exclude == ["tag:horror"] and reading.state.include == ["tag:puzzle"]
    assert addressed == ["ユーザの前の発言: 「怖くないパズル」\nシステムの受け取り方: 欲しい: ホラー、パズル\n"
                         "システムの質問: 「予算は $10 以下でいいですか？」\nユーザの最新の発言: 「え、逆なんだけど」"]
    # the review drops what was right: the misread one turns round all the same, and the other stays
    reading, _ = reread(MISREAD, protest, words, pending="price:10", to="reading", objects="yes", about="none",
                        sides={("ホラー", "怖くないパズル"): "against"}, q="no", q_words=protest, c1="drop",
                        confirm={"c1": {"wants": "no", "withdraw_words": protest, "want_words": ""}})
    assert reading.state.exclude == ["tag:horror"] and reading.state.include == ["tag:puzzle"]
    # about a condition that is right: only the asked thing goes from what the review linked
    reading, _ = reread(RIGHT, "怖いのがいいなんて言ってないけど", RIGHT_WORDS, pending="tag:cute", to="other", objects="yes",
                        about="c0", links=[link("怖いの", ["tag:cute"], "exclude", "Cute")], q="avoid",
                        q_words="怖いのがいいなんて言ってないけど")
    assert reading.state.exclude == [] and reading.answered is None


def test_an_answer_that_sounds_like_a_protest_counts():
    message = "それはちょっと"
    for to, objects, about in (("question", "yes", "c0"), ("both", "yes", "c0"), ("reading", "no", "c0"),
                               ("other", None, "c0"), (None, "yes", "c0"), ("reading", "yes", None),
                               ("reading", "yes", "q"), ("other", "yes", "none")):
        reading, _ = reread(RIGHT, message, RIGHT_WORDS, pending="tag:cute", to=to, objects=objects, about=about,
                            q="avoid", q_words=message)
        assert reading.state.exclude == ["tag:cute"], (to, objects, about)
    # not asked when the words name the question
    for pending, message, answer in (("tag:cute", "かわいいのはちょっと", "avoid"), ("price:10", "10ドルより高くていい", "no")):
        reading, _ = reread(RIGHT, message, RIGHT_WORDS, pending=pending, to="reading", objects="yes", about="c0",
                            q=answer, q_words=message)
        assert addressed == [] and reading.answered.answer == "no"


def test_a_protest_shaped_answer_must_go_the_way_the_message_does():
    message = "そう書いたよね？"  # "I wrote so": a wish said once more, which the review took for a no
    for q, side, include, exclude in (("avoid", "for", [], []), ("avoid", "against", [], ["tag:cute"]),
                                      ("want", "for", ["tag:cute"], []), ("want", "against", [], [])):
        reading, _ = reread(RIGHT, message, RIGHT_WORDS, pending="tag:cute", to="reading", objects="yes", about="q",
                            sides={("かわいい", message): side}, q=q, q_words=message)
        assert reading.state.exclude == exclude and reading.state.include == [*RIGHT.include, *include], (q, side)
    # which side is unsure of a budget: a no that points out a misreading is none
    for q, to, prices in (("no", "reading", (None, None)), ("no", "other", (None, 10)), ("yes", "reading", (10, None))):
        reading, _ = reread(RIGHT, message, RIGHT_WORDS, pending="price:10", to=to, objects="yes", about="q", q=q,
                            q_words=message)
        assert (reading.state.max_price, reading.state.min_price) == prices, (q, to)


def test_an_answer_beside_a_protest_counts():
    words = {"怖くないパズル": {"ホラー": "avoid", "パズル": "want"}}
    message = "いらない。あと怖くないって書いたけど"
    for to, exclude in (("both", ["tag:horror", "tag:cute"]), (None, ["tag:horror"])):
        reading, _ = reread(MISREAD, message, words, pending="tag:cute", to=to, c0="avoid", q="avoid", q_words="いらない",
                            sides={("ホラー", "怖くないパズル"): "against"})
        assert sorted(reading.state.exclude) == sorted(exclude) and reading.state.include == ["tag:puzzle"], to


def test_a_protest_takes_back_only_what_it_is_about():
    state = ChatState(include=["tag:horror", "tag:puzzle"], max_price=20.0, recent=[
        turn("怖くないの", {"include": ["tag:horror"]}, asked="tag:co_op"),
        turn("パズルがいい", {"include": ["tag:puzzle"]}, asked="tag:cute")])
    words = {"怖くないの": {"ホラー": "avoid"}, "パズルがいい": {"パズル": "want"}}
    message = "え、逆なんだけど"
    gone = {"wants": "no", "withdraw_words": message, "want_words": ""}
    reading, _ = reread(state, message, words, pending="tag:cute", to="reading", objects="yes", about="none",
                        sides={("ホラー", "怖くないの"): "against"}, c1="drop", c2="drop", q="avoid", q_words=message,
                        confirm={"c1": gone, "c2": gone})
    assert reading.state.include == ["tag:puzzle"] and reading.state.exclude == ["tag:horror"]
    assert reading.state.max_price == 20


def test_a_repeated_answer_counts_beside_a_misread_condition():
    words = {"怖くないパズル": {"ホラー": "avoid", "パズル": "want"}}
    message = "え、かわいくなくていいって書いたんだけど"
    reading, _ = reread(MISREAD, message, words, pending="tag:cute", to="reading", objects="yes", about="q", q="avoid",
                        q_words=message, sides={("ホラー", "怖くないパズル"): "against", ("かわいい", message): "against"})
    assert reading.answered == RecentAnswer(key="tag:cute", answer="no") and "tag:cute" in reading.state.exclude


def test_an_amount_that_a_protest_writes_is_kept():
    message = "いや、20までって書いたよね？"  # no word about price, and not the $10 of the question
    reading, _ = reread(RIGHT, message, RIGHT_WORDS, pending="price:10", to="reading", objects="yes", about="q", q="no",
                        q_words=message, max_price=20)
    assert reading.state.max_price == 20 and reading.state.min_price is None


def test_the_question_whom_a_message_speaks_to_shows_the_budget():
    state = RIGHT.model_copy(update={"max_price": 10.0})
    text = cc.address_text([], cc.ledger(state, NAMES, "ja", []), NAMES, "tag:cute", "え、逆なんだけど")
    assert "システムの受け取り方: 欲しい: ホラー、パズル / 予算: $10 以下\n" in text and "「「かわいい」のゲームがいいですか？」" in text


PROTEST = "ホラー嫌だなんて言った？"
PUT_RIGHT = ChatState(include=["tag:horror", "tag:puzzle"], recent=[
    turn("ホラーなパズル", {"include": ["tag:puzzle"], "exclude": ["tag:horror"]}, asked="tag:cute"),
    turn(PROTEST, {"include": ["tag:horror"]}, asked="tag:co_op")])


def test_a_condition_put_right_by_a_protest_stays_put_right():
    words = {**RIGHT_WORDS, PROTEST: {"ホラー": "avoid"}}  # alone, the protest reads like the dislike it denies
    # another protest, or small talk: nothing about horror
    reading, _ = reread(PUT_RIGHT, "パズル嫌いって言ったっけ？", words, objects="yes", sides={("ホラー", PROTEST): "for"})
    assert reading.state.include == ["tag:horror", "tag:puzzle"] and reading.state.exclude == []
    # both answers say that the user dislikes it: it had been misread
    for sides in ({("ホラー", PROTEST): "against"}, {("ホラー", PROTEST): "none"}, {}):
        reading, _ = reread(PUT_RIGHT, "え、なんで？", words, objects="yes", sides=sides)
        assert reading.state.exclude == ["tag:horror"]


def test_an_earlier_protest_shows_no_dislike_to_the_second_look():
    words = {**RIGHT_WORDS, PROTEST: {"ホラー": "avoid"}}
    for quotes in ({"dislike_words": PROTEST, "dislikes": "yes", "withdraw_words": ""},
                   {"dislike_words": "", "dislikes": "no", "withdraw_words": PROTEST}):
        confirm = {"c0": {**quotes, "wants": "no"}}
        reading, _ = reread(PUT_RIGHT, "なんか違うな", words, c0="drop", confirm=confirm, sides={("ホラー", PROTEST): "for"})
        assert reading.state.include == ["tag:horror", "tag:puzzle"] and reading.state.exclude == []
    # words of the new message still count
    confirm = {"c0": {"dislike_words": "怖いのは疲れる", "dislikes": "yes", "withdraw_words": "", "wants": "no"}}
    reading, _ = reread(PUT_RIGHT, "怖いのは疲れる", words, c0="avoid", confirm=confirm, sides={("ホラー", PROTEST): "for"})
    assert reading.state.exclude == ["tag:horror"]


def test_an_exclusion_stays_when_the_second_look_agrees_with_it():
    # "ホラー嫌いって言ったよね？", once put into a plain sentence the wrong way round
    state = ChatState(exclude=["tag:horror"], recent=[turn("怖いのは無理", {"exclude": ["tag:horror"]}, asked="tag:cute")])
    words = {"怖いのは無理": {"ホラー": "avoid"}}
    confirm = {"c0": {"dislike_words": "ホラー", "dislikes": "yes", "withdraw_words": "", "wants": "no"}}
    reading, _ = reread(state, "ホラー嫌いって言ったよね？", words, c0="avoid", confirm=confirm, sides={"ホラー": "for"})
    assert reading.state.exclude == ["tag:horror"]


def test_words_about_another_condition_take_nothing_back():
    # the message that racing was read from is no longer among the recent ones
    state = ChatState(include=["tag:racing"], exclude=["tag:horror"], recent=[
        turn("ホラーは苦手なんだよね", {"exclude": ["tag:horror"]}, asked="tag:cute"), turn("もっと新しいのがいい", {})])
    for quotes in ({"dislike_words": "", "dislikes": "no", "withdraw_words": "ホラーは苦手なんだよね"},
                   {"dislike_words": "ホラーは苦手なんだよね", "dislikes": "yes", "withdraw_words": ""}):
        reading, _ = reread(state, "ホラー嫌いって言ったよね？", {}, c0="drop", c1="avoid",
                            confirm={"c0": {**quotes, "wants": "no"}}, sides={"ホラー": "against"})
        assert reading.state.include == ["tag:racing"] and reading.state.exclude == ["tag:horror"]
    # the user's newest words still take it back
    confirm = {"c0": {"dislike_words": "", "dislikes": "no", "withdraw_words": "もうなんでもいい", "wants": "no"}}
    reading, _ = reread(state, "もうなんでもいいよ", {}, c0="drop", c1="avoid", confirm=confirm)
    assert reading.state.include == []


def test_a_protest_is_no_wish_for_what_it_denies():
    # include: the words never spoke of horror; the reread takes "ホラーが好きなんて言った？" alone for a wish
    state = ChatState(include=["tag:puzzle", "tag:horror"], recent=[
        turn("パズルがいい", {"include": ["tag:puzzle", "tag:horror"]}, asked="tag:cute")])
    message = "ホラーが好きなんて言った？"
    said = {"パズルがいい": {"パズル": "want"}, message: {"ホラー": "want"}}
    given = dict(pending="tag:cute", c1="avoid", links=[link("ホラー", ["tag:horror"], "exclude")],
                 confirm={"c1": looks(withdraw=message)})
    reading, _ = reread(state, message, said, sides={"ホラー": "against"}, **given)
    assert reading.state.include == ["tag:puzzle"]
    reading, _ = reread(state, message, said, **given)  # that call fails: as the reread says
    assert reading.state.include == ["tag:puzzle", "tag:horror"]


def test_whether_a_message_speaks_of_a_condition():
    item = cc.Item("c0", "include", "tag:co_op", "", ["協力プレイ", "Co-op"])
    assert cc.speaks_of(item, "協力プレイ嫌いなんて言った？", [], []) and cc.speaks_of(item, "協力できないやつ？", [], [])
    assert cc.speaks_of(item, "友達とやるの嫌だとでも？", [link("友達とやる", ["tag:co_op"])], [])
    assert not cc.speaks_of(item, "もうちょっと出してもいい", [], [])
    # the name inside that of another tag, mentioned or asked about
    assert not cc.speaks_of(item, "オンライン協力プレイは嫌", [link("オンライン協力プレイ", ["tag:online_co_op"])], [])
    assert not cc.speaks_of(cc.Item("c0", "include", "tag:rpg", "", ["RPG", "RPG"]), "JRPGは嫌", [], ["JRPG", "JRPG"])


def test_two_tags_of_one_name_are_one_condition(monkeypatch):
    labels = {**FakeNames.LABELS, "tag:singleplayer": ("シングルプレイ", "Singleplayer"),
              "tag:single_player": ("シングルプレイ", "Single-player")}
    monkeypatch.setattr(FakeNames, "LABELS", labels)
    linked = {"include": ["tag:single_player"], "exclude": ["tag:horror"], "anchors": [], "unmatched": [], "others": [],
              "links": [link("一人用", ["tag:single_player"])]}
    put = cc.one_name(linked, ["tag:singleplayer"], NAMES)
    assert put["include"] == ["tag:singleplayer"] and put["links"][0]["ids"] == ["tag:singleplayer"]
    assert put["exclude"] == ["tag:horror"] and cc.one_name(linked, ["tag:puzzle"], NAMES) == linked
    # so a wish for the one takes the exclusion of the other back
    reading, _ = reread(ChatState(exclude=["tag:singleplayer"]), "一人用がいい", {"一人用がいい": {"シングルプレイ": "want"}},
                        c0="want", links=[link("一人用", ["tag:single_player"], english="Single-player")])
    assert reading.state.include == ["tag:singleplayer"] and reading.state.exclude == []
