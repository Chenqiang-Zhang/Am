"""next_message.py: the review of a later message (its ledger, context, schema and output) and the engine's rules that
turn it into the state after the turn. No LLM: each test gives the review's output and the linker's links."""

import hashlib

import pytest

from app.api.dialogue_recommend.read_message import next_message as cc
from app.api.dialogue_recommend.read_message.first_message import MAX_MENTIONS
from app.api.dialogue_recommend.conversation_state import ChatState, RecentAnswer, RecentRead, TurnUpdate, apply_update


class FakeNames:
    """Names.attribute and Names.game for a few tags, a studio and games, with (Japanese, English) labels."""

    LABELS = {"tag:2d": ("2D", "2D"), "tag:3d": ("3D", "3D"), "tag:4x": ("4X", "4X"), "tag:horror": ("ホラー", "Horror"),
              "tag:co_op": ("協力プレイ", "Co-op"), "tag:online_co_op": ("オンライン協力", "Online Co-Op"),
              "tag:puzzle": ("パズル", "Puzzle"), "tag:cute": ("かわいい", "Cute"), "tag:racing": ("レース", "Racing"),
              "tag:singleplayer": ("シングルプレイ", "Singleplayer"), "studio:valve": ("Valve", "Valve")}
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
    assert hashlib.sha256(cc.MONEY_PROMPT.encode()).hexdigest() == \
        "37ff27752931e87bde7161e29dabe6c318c057d43037dbfe6a5b8de5b074be5b"
    assert hashlib.sha256(cc.AMOUNT_PROMPT.encode()).hexdigest() == \
        "ad34e20c8e9a160d9497d575fa9dbbe195cffa6151b31dde47dbabc032655f54"
    assert hashlib.sha256(cc.LIMIT_PROMPT.encode()).hexdigest() == \
        "d2ffc504487830f46ee138ea87a7b6e20d7914098c604c4027595c3132d7fc33"
    assert hashlib.sha256(cc.TONE_PROMPT.encode()).hexdigest() == \
        "d589ddd20da42e2374a41d4344d070615684824bba36cf02a39e3239ec99e37c"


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


def test_a_new_wish_takes_back_what_it_rules_out_also_as_the_answer_to_the_question():
    # "やっぱり一人で遊びたい", asked about multiplayer after co-op: the review takes the whole message as the no
    message = "やっぱり一人で遊びたい"
    wish = [link("一人で遊びたい", ["tag:singleplayer"], english="Single-player")]
    reading = read(TWO_MESSAGES, message, pending="tag:cute", links=wish, c0="drop", q="avoid", q_words=message,
                   confirm={"c0": looks(withdraw=message)})
    assert reading.changes["removed"] == ["tag:puzzle"] and reading.state.include == ["tag:singleplayer"]
    assert reading.state.exclude == ["tag:horror"]
    # still wanted beside the new wish, or other words of the answer: it stays
    for confirm in ({"c0": looks(wants="yes")}, {"c0": looks(withdraw="かわいいのは別に")}):
        reading = read(TWO_MESSAGES, "かわいいのは別に、一人で遊びたい", pending="tag:cute", links=wish, c0="drop",
                       q="avoid", q_words="かわいいのは別に、一人で遊びたい", confirm=confirm)
        assert reading.changes["vetoed"] == ["c0"] and "tag:puzzle" in reading.state.include
    # a wish beside the answer
    message = "値段は忘れて、一人で遊べるのある？"
    reading = read(TWO_MESSAGES, message, pending="price:10", links=[link("一人で遊べる", ["tag:singleplayer"])], c0="drop",
                   q="either", q_words="値段は忘れて", confirm={"c0": looks(withdraw=message)})
    assert reading.changes["vetoed"] == ["c0"] and reading.state.include == ["tag:puzzle", "tag:singleplayer"]
    # an exclusion is no wish
    reading = read(TWO_MESSAGES, "一人は嫌", pending="tag:cute", links=[link("一人", ["tag:singleplayer"], "exclude")],
                   c0="drop", q="avoid", q_words="一人は嫌", confirm={"c0": looks(withdraw="一人は嫌")})
    assert reading.changes["vetoed"] == ["c0"]


def test_an_exclusion_the_message_does_not_speak_of_does_not_become_a_wish():
    state = ChatState(exclude=["tag:horror", "tag:racing"], recent=[
        turn("ホラー以外で", {"exclude": ["tag:horror"]}), turn("レースもやめて", {"exclude": ["tag:racing"]})])
    for message in ("レースはやっぱりいてもいい", "レースは許せる"):  # the review means that horror stays, and the second look agrees
        reading = read(state, message, links=[link("レース", ["tag:racing"], english="Racing")], c0="want", c1="drop",
                       confirm={"c0": looks(wants="yes"), "c1": looks(withdraw=message)})
        assert reading.state.exclude == ["tag:horror"] and "tag:horror" not in reading.state.include
    # the only one, in other words
    state = ChatState(exclude=["tag:horror"], recent=[turn("ホラー以外で", {"exclude": ["tag:horror"]})])
    reading = read(state, "やっぱり怖いのもやりたい", c0="want", confirm={"c0": looks(wants="yes")})
    assert reading.state.include == ["tag:horror"]


@pytest.mark.parametrize("message, wanted", [("やっぱりホラーでもいいよ", []), ("怖くてもいいや", []), ("ホラーもやってみたい", ["tag:horror"])])
def test_what_is_fine_after_all_is_not_yet_a_wish(message, wanted):
    state = ChatState(exclude=["tag:horror"], recent=[turn("ホラーは苦手", {"exclude": ["tag:horror"]})])

    def complete(messages, schema):  # every call hears a wish
        keys = schema["properties"]
        if "meaning" in keys:
            return {"meaning": "", "c0": "want", "relation": None, "max_price": None, "min_price": None, "currency": None,
                    "mentions": [{"text": "ホラー", "kind": "tag", "polarity": "include", "english": "Horror"}]}
        if "p0" in keys:
            stance = "avoid" if "苦手" in messages[-1]["content"] else "want"
            return {"p0": {"words": "ホラー", "stance": stance}}
        return {"plain": "ホラーがいい", "side": "for"} if "side" in keys else {}

    links = [link("怖くてもいいや" if "怖" in message else "ホラー", ["tag:horror"], english="Horror")]
    reading = cc.ContextReader(Linker(links, ()), NAMES, complete).read(state, None, message, "ja")
    assert reading.state.exclude == [] and reading.state.include == wanted


@pytest.mark.parametrize("words, message, said", [
    ("3D", "3Dでもいいよ", True), ("ホラー", "ホラーゲームもありかな", True), ("協力", "協力もありにして", True),
    ("協力もありにして", "協力もありにして", True), ("協力", "協力プレイ、でもいい話がいい", False),
    ("ホラー", "ホラーじゃなくてもいいや", False), ("ホラー", "ホラーでもいいなんて言ってない", False),
    ("ホラー", "ホラーもありません", False), ("ホラー", "ホラーも欲しくない", False), ("ホラー", "ホラーも大丈夫じゃない", False),
    ("ゾンビ", "ゾンビはやっぱりいてもいい", True), ("戦争", "戦争ものはあってもいいかな", True), ("戦争", "戦争があってもいいや", True),
    ("ホラー", "ホラーは出てきても平気", True), ("戦争", "戦争はなくてもいい", False), ("戦争", "戦争があってもいいなんて言ってない", False),
    ("グロくてもいいや", "グロくてもいいや", True), ("難し", "難しくてもいいよ", True), ("難しくなくてもいい", "難しくなくてもいい", False),
    ("ホラーじゃなくてもいい", "ホラーじゃなくてもいい", False),
    ("アニメ調", "アニメ調でもそうじゃなくてもいいってこと", False), ("ホラー", "ホラーはもういいや", False), ("", "でもいいよ", False)])
def test_what_a_message_says_is_fine_too(words, message, said):
    assert cc.fine_too(words, message) is said


def test_a_wish_added_with_mo_takes_no_other_wish_back():
    also = [link("レース", ["tag:racing"], english="Racing")]
    for gone in ("パズルっぽいの", "レースもありにして"):  # of the earlier message, and of this one
        reading = read(TWO_MESSAGES, "レースもありにして", links=also, c0="drop", confirm={"c0": looks(withdraw=gone)})
        assert reading.state.include == ["tag:puzzle", "tag:racing"] and reading.changes["vetoed"] == ["c0"]
    message = "パズルはやめて、レースもありにして"  # but one that the message names goes
    reading = read(TWO_MESSAGES, message, links=also, c0="drop", confirm={"c0": looks(withdraw="パズルはやめて")})
    assert reading.state.include == ["tag:racing"]


def test_an_exclusion_that_is_fine_after_all_goes_without_asking_the_llm():
    state = ChatState(include=["tag:2d"], exclude=["tag:3d"], recent=[
        turn("3Dゲームが苦手です", {"exclude": ["tag:3d"]}, asked="tag:2d"), turn("はい", {"include": ["tag:2d"]})])
    reading = read(state, "3Dでもいいよ", c0="drop", c1="drop", confirm={"c0": looks(), "c1": looks()})
    assert reading.state.include == [] and reading.state.exclude == []  # nor is it held to 2D any longer
    assert "confirm" not in reading.info and "sides" not in reading.info
    reading = read(state, "3Dはやっぱり無理", c1="drop", confirm={"c1": looks()})
    assert reading.state.exclude == ["tag:3d"]


def test_when_the_second_look_fails_only_what_the_message_names_goes():
    reading = read(TWO_MESSAGES, "パズルはもういいや", pending="tag:cute", c0="drop", c1="drop")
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


# ---- a reply to an offer (offer_tag.py): "no 3D tag: only the 2D games instead?" ----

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
           about=None, money=None, limit=None, amount=None, tone=None, decided_by=None, dear=None, **raw):
    """`read`, with the reread's answers: {message: {label: stance}} ("none" for the rest), whether the message
    objects to the reading ("yes" / "no"; without it, that call fails), and the side it speaks on: {label: side}, or
    {(label, message): side} for one message (that call fails for the rest); `to`: whom it speaks to while a question
    is on the screen, `about`: what it is about, `money`: which way it leans on money ({message: way} for an earlier one
    as well), `limit`: which limit its amount is, `amount`: what it says of that amount, `tone`: whether it complains
    about the budget (all three can be {message: ...} as well), `decided_by`: who made its amount the budget, `dear`: whether
    the user would buy dear games; without them, those calls fail. Also gives what was asked of the reread:
    [(message, labels)]."""
    review = {"meaning": "", "mentions": [], "relation": None, "max_price": None, "min_price": None, "currency": None,
              **({"q": "unanswered"} if pending else {}), **raw}
    asked = []
    addressed.clear()
    leaning.clear()
    limits.clear()
    tones.clear()
    topics.clear()
    amounts.clear()
    checks.clear()
    reviews.clear()

    def complete(messages, schema):
        said = messages[1]["content"].rsplit("「", 1)[1][:-1] if "「" in messages[1]["content"] else ""
        of = lambda given: given.get(said) if isinstance(given, dict) else given  # noqa: E731
        if "meaning" in schema["properties"]:
            reviews.append(messages[1]["content"])
            return review
        if messages[0]["content"] == cc.OBJECTION_PROMPT:
            return {"objects": objects} if objects else {}
        if messages[0]["content"] == cc.ADDRESS_PROMPT:
            addressed.append(messages[1]["content"])
            return {"to": to} if to else {}
        if messages[0]["content"] == cc.TOPIC_PROMPT:
            topics.append(messages[1]["content"])
            return {"about": about} if about else {}
        if messages[0]["content"] == cc.MONEY_PROMPT:
            name, = schema["properties"]
            leaning.append((messages[1]["content"], schema["properties"][name]["enum"]))
            return {name: of(money)} if of(money) else {}
        if messages[0]["content"] == cc.TONE_PROMPT:
            tones.append(messages[1]["content"])
            return {"tone": of(tone)} if of(tone) else {}
        if messages[0]["content"] == cc.LIMIT_PROMPT:
            limits.append(messages[1]["content"])
            return {"limit": of(limit)} if of(limit) else {}
        if messages[0]["content"] == cc.AMOUNT_PROMPT:
            amounts.append(messages[1]["content"])
            return {"amount": of(amount)} if of(amount) else {}
        if messages[0]["content"] in (cc.DECIDED_PROMPT, cc.DEAR_PROMPT):
            name, = schema["properties"]
            checks.append((name, messages[1]["content"]))
            answer = {"decided_by": decided_by, "dear": dear}[name]
            return {name: answer} if answer else {}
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
leaning: list[tuple[str, list[str]]] = []  # and with MONEY_PROMPT, with the choices it gave
limits: list[str] = []  # and with LIMIT_PROMPT
tones: list[str] = []  # and with TONE_PROMPT
topics: list[str] = []  # and with TOPIC_PROMPT
amounts: list[str] = []  # and with AMOUNT_PROMPT
checks: list[tuple[str, str]] = []  # and with DECIDED_PROMPT and DEAR_PROMPT
reviews: list[str] = []  # and with REVIEW_PROMPT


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


# ---- the budget ----

CHEAP = {"安めのパズル": {"安いゲーム": "want"}}


def asked_budget(first="安めのパズル", amount=10, **state):
    return ChatState(include=["tag:puzzle"], asked=[f"price:{amount}"], **state, recent=[
        turn(first, {"include": ["tag:puzzle"], **state}, asked=f"price:{amount}")])


def budget(reading):
    return reading.state.max_price, reading.state.min_price


def test_a_wish_for_cheap_games_is_a_yes_to_the_budget_question():
    # the review hears a no in all of these, which would hide the cheap games
    for message in ("安いのって何回言わせるの", "高っ", "もっと下げて"):
        reading, _ = reread(asked_budget(), message, {}, pending="price:10", q="no", q_words=message, money="less")
        assert budget(reading) == (10, None) and reading.answered == RecentAnswer(key="price:10", answer="yes")
    assert leaning == [("ユーザの前の発言: 「安めのパズル」\nシステムの質問: 「予算は $10 以下でいいですか？」\nユーザの最新の発言: 「もっと下げて」",
                        ["less", "more", "any", "ok", "other"])]
    # also when it did not hear an answer, or copied no words for it, and a lower amount it understood stays
    reading, _ = reread(asked_budget(), "財布に優しいやつでお願いしたよね？", {}, pending="price:10", money="less", about="q")
    assert budget(reading) == (10, None)
    reading, _ = reread(asked_budget(), "ワンコインくらいなら", {}, pending="price:10", q="no", max_price=500, currency="JPY",
                        money="less")
    assert budget(reading) == (3.33, None)


def test_cheap_games_are_hidden_only_when_both_readings_say_so():
    message = "安物は探してない"
    given = dict(pending="price:10", q_words=message, to="question")
    assert budget(reread(asked_budget(), message, {}, q="no", money="more", **given)[0]) == (None, 10)
    for q in ("yes", "either"):  # one of them only: no limit at all
        reading, _ = reread(asked_budget(), message, {}, q=q, money="more", max_price=10, **given)
        assert budget(reading) == (None, None) and reading.answered.answer == "no_preference"
    assert budget(reread(asked_budget(), "気にしない", {}, q="no", money="any", **given)[0]) == (None, None)
    assert budget(reread(asked_budget(), "大丈夫", {}, q="no", money="ok", **given)[0]) == (10, None)
    # a plain no says nothing about money, and neither does a call that fails: as the review has it
    for money in ("other", None):
        assert budget(reread(asked_budget(), "いいえ", {}, q="no", money=money, pending="price:10", q_words="いいえ",
                             to="question")[0]) == (None, 10)


def test_a_message_about_another_condition_sets_no_budget():
    state = ChatState(include=["tag:puzzle"], exclude=["tag:horror"], recent=[
        turn("怖いのは無理、パズルで", {"include": ["tag:puzzle"], "exclude": ["tag:horror"]}, asked="price:10")])
    said = {"怖いのは無理、パズルで": {"ホラー": "avoid", "パズル": "want"}}
    reading, _ = reread(state, "怖いの本当に無理だからね？", said, pending="price:10", money="less", about="c1")
    assert budget(reading) == (None, None) and reading.answered is None
    # a protest that names nothing
    reading, _ = reread(state, "無理って言ったじゃん", said, pending="price:10", money="less", about="none", to="reading",
                        objects="yes")
    assert budget(reading) == (None, None) and reading.answered is None
    # one about a misread condition, beside an answer that has no words about money
    reading, _ = reread(ChatState(include=["tag:horror", "tag:puzzle"], recent=[
        turn("怖いのは無理、パズルで", {"include": ["tag:horror", "tag:puzzle"]}, asked="price:10")]), "は？無理って言ったよね", said,
        pending="price:10", q="no", q_words="無理って言ったよね", money="less", to="other", objects="yes", about="none")
    assert budget(reading) == (None, None) and reading.state.exclude == ["tag:horror"]


def test_a_sure_answer_about_money_is_no_protest():
    # both readings hear the answer: whom the message speaks to is not asked, nor does a misread condition undo it
    first = "怖いのは無理、パズルで"
    state = ChatState(include=["tag:horror", "tag:puzzle"], recent=[
        turn(first, {"include": ["tag:horror", "tag:puzzle"]}, asked="price:10")])
    reading, _ = reread(state, "だから金ないって言ってるじゃん、無理", {first: {"ホラー": "avoid", "パズル": "want"}},
                        pending="price:10", q="yes", q_words="無理", money="less", to="reading", objects="yes", about="none")
    assert budget(reading) == (10, None) and reading.answered.answer == "yes" and addressed == []


def test_an_answer_the_review_did_not_hear_takes_no_words_away_from_the_rest():
    # "頭使うのはもういいや" takes puzzles back; the filled-in yes must not claim the whole message
    message = "頭使うのはもういいや。5ドルまでで何かない？"
    reading, _ = reread(asked_budget(), message, {}, pending="price:10", c0="drop", max_price=5, limit="at_most",
                        confirm={"c0": looks(withdraw="頭使うのはもういいや")})
    assert reading.state.include == [] and budget(reading) == (5, None)
    # nor does it hide a protest about a misread condition
    reading, _ = reread(ChatState(include=["tag:horror", "tag:puzzle"], recent=[
        turn("怖いのは無理、パズルで", {"include": ["tag:horror", "tag:puzzle"]}, asked="price:10")]),
        "え、無理って言ったのに。あと5ドルまでで", {"怖いのは無理、パズルで": {"ホラー": "avoid", "パズル": "want"}}, pending="price:10",
        max_price=5, limit="at_most", objects="yes")
    assert reading.state.exclude == ["tag:horror"] and budget(reading) == (5, None)


def test_a_wish_for_cheap_games_is_no_yes_to_free_games():
    message = "無料じゃなくてもいいけど、安いのがいい"
    for state in ({}, {"max_price": 5}):
        for q in ("no", "either", "unanswered"):
            reading, _ = reread(asked_budget(amount=0, **state), message, {}, pending="price:0", q=q, q_words=message,
                                money="less", about="q", limit="none")
            assert budget(reading) == (state.get("max_price"), None)
    reading, _ = reread(asked_budget(amount=0), "大丈夫です", {}, pending="price:0", q="no", q_words="大丈夫です", money="ok")
    assert budget(reading) == (None, None)
    reading, _ = reread(asked_budget(amount=0), "うん、お金ないし", {}, pending="price:0", q="yes", q_words="うん", money="less")
    assert budget(reading) == (0, None)


def test_a_lower_limit_stays_when_the_message_was_a_protest_about_something_else():
    first = "怖いのは無理、10ドル以上のパズルで"
    state = ChatState(include=["tag:puzzle"], exclude=["tag:horror"], min_price=10, recent=[
        turn(first, {"include": ["tag:puzzle"], "exclude": ["tag:horror"], "min_price": 10}, asked="price:20")])
    reading, _ = reread(state, "怖いの本当に無理だからね？", {first: {"ホラー": "avoid", "パズル": "want"}}, pending="price:20", q="no",
                        q_words="無理だからね", money="less", to="reading", objects="yes", about="none")
    assert budget(reading) == (None, 10) and reading.answered is None and reading.changes["cleared"] == []


def test_an_amount_that_is_not_in_the_message_is_none():
    # "評価高いのを優先して" came back as $0 to $10, which hides the free games, and one about music as 0 to 0 yen
    reading, _ = reread(asked_budget(max_price=10), "評価高いのを優先して", {}, pending="tag:cute", max_price=10, min_price=0,
                        money="other")
    assert budget(reading) == (10, None)
    puzzle = ChatState(include=["tag:puzzle"], recent=[turn("パズル", {"include": ["tag:puzzle"]}, asked="tag:cute")])
    for message, given in (("評価高いのを優先して", dict(max_price=10, min_price=0)), ("安っぽいのは嫌", dict(min_price=20)),
                           ("音楽がいいゲームがやりたい", dict(max_price=0, min_price=0, currency="JPY"))):
        assert budget(reread(puzzle, message, {}, pending="tag:cute", **given)[0]) == (None, None)
    # one amount written, two read
    reading, _ = reread(asked_budget(), "15ドルまでなら", {}, pending="price:10", q="no", max_price=15, min_price=10,
                        limit="at_most")
    assert budget(reading) == (15, None)
    # "もっと下げて" to "$10 or less?": the $0 of "$0 to $10" is no lower amount to pay
    reading, _ = reread(asked_budget(), "もっと下げて", {}, pending="price:10", q="no", q_words="もっと下げて", max_price=10,
                        min_price=0, money="less")
    assert budget(reading) == (10, None)


def test_a_no_that_came_with_an_amount_not_about_paying_sets_no_lower_limit():
    for message, given, money in (("友達は60ドルのやつ買ってた", 60, "other"), ("100時間とかは無理かな", 20, "other"),
                                  ("100時間とかは無理かな", 20, None)):
        reading, _ = reread(asked_budget(amount=20), message, {}, pending="price:20", q="no", q_words="無理かな",
                            max_price=given, limit="none", money=money, to="question")
        assert budget(reading) == (None, None) and reading.answered is None


def test_a_yes_to_the_budget_question_needs_the_message_to_be_about_it():
    # words about money are heard also when the message is about nothing that is listed
    reading, _ = reread(asked_budget("パズル"), "金欠なんだよね", {}, pending="price:10", money="less", about="none")
    assert budget(reading) == (10, None)
    for about, after in (("q", (10, None)), ("none", (None, None)), ("c0", (None, None)), (None, (None, None))):
        reading, _ = reread(asked_budget("パズル"), "いいね、2番目の面白そう", {}, pending="price:10", money="ok", about=about)
        assert budget(reading) == after


def test_an_amount_is_the_most_or_the_least_to_pay():
    # the review gives both as the most
    # the least only when the second question says so too: "5ドルですら悩む" and "40ドルでも出すよ" come back as "at_least"
    for limit, amount, after in (("at_most", None, (15, None)), ("at_least", "minimum", (None, 15)),
                                 ("at_least", "too_little", (None, 15)), ("at_least", "too_much", (15, None)),
                                 ("at_least", "can_pay", (15, None)), ("at_least", None, (15, None)),
                                 (None, None, (15, None))):
        given = dict(max_price=15, limit=limit, amount=amount)
        assert budget(reread(asked_budget(amount=5), "15ドル以上で", {}, pending="price:5", **given)[0]) == after
        assert budget(reread(asked_budget(), "15ドル以上で", {}, **given)[0]) == after
    # "20ドル以上でもいいよ" to "$20 or less?" sets no limit
    reading, _ = reread(asked_budget(amount=20), "20ドル以上でもいいよ", {}, pending="price:20", q="yes", q_words="20ドル以上でも",
                        max_price=20, limit="at_least", amount="can_pay")
    assert budget(reading) == (None, None) and reading.answered.answer == "no_preference"
    # of several amounts, the question names the one that the review read
    reading, _ = reread(asked_budget(amount=5), "5ドルじゃ足りない、30ドルまで", {}, pending="price:5", q="no", max_price=30,
                        limit="at_most")
    assert budget(reading) == (30, None) and limits == ["発言: 「5ドルじゃ足りない、30ドルまで」\n金額: 30ドル"]
    # the least to pay, below the asked amount: no yes to "$20 or less?"
    reading, _ = reread(asked_budget(amount=20), "15ドル以上なら", {}, pending="price:20", q="yes", q_words="以上なら",
                        max_price=15, limit="at_least", amount="minimum")
    assert budget(reading) == (None, 15) and reading.answered is None
    # the asked amount itself: a yes or a no, whatever the review heard
    reading, _ = reread(asked_budget(), "10ドルは高いな", {}, pending="price:10", q="no", q_words="10ドル", max_price=10,
                        limit="at_most")
    assert budget(reading) == (10, None) and reading.answered.answer == "yes"
    reading, _ = reread(asked_budget(), "10ドルじゃ足りない", {}, pending="price:10", q="no", q_words="10ドル", max_price=10,
                        limit="at_least", amount="too_little")
    assert budget(reading) == (None, 10) and reading.answered.answer == "no"
    # words that state no amount: which way they lean
    reading, _ = reread(asked_budget(amount=5), "普段は基本無料のしか触らない", {}, pending="price:5", q="no", q_words="基本無料",
                        max_price=0, limit="none", money="less")
    assert budget(reading) == (5, None)
    # nor is an amount that is not about paying a budget
    for pending in ("price:20", "tag:cute"):
        reading, _ = reread(asked_budget(amount=20), "友達は60ドルのやつ買ってた", {}, pending=pending, max_price=60, limit="none",
                            money="other")
        assert budget(reading) == (None, None)
    # two amounts are left to the review, also when it took them for a yes to the lower one
    for more in ({}, dict(pending="price:10", q="yes", q_words="10ドルから20ドル")):
        reading, _ = reread(asked_budget(), "10ドルから20ドル", {}, max_price=20, min_price=10, limit="at_least", **more)
        assert budget(reading) == (20, 10) and limits == []
    # the digit of "3D" is none, a number word before a currency is one
    assert not cc.WRITTEN_AMOUNT.search("3dゲームで") and cc.WRITTEN_AMOUNT.search("20まで")
    assert cc.WRITTEN_AMOUNT.search("fifteen bucks tops") and not cc.WRITTEN_AMOUNT.search("ten hours of play")


def test_a_lower_limit_nobody_asked_for_goes_and_turns_round_on_a_wish_for_cheap_games():
    message = "なんで高いのばっかり？"
    for raw in (dict(about="c1"), dict(c1="drop")):  # the message is about it, or the review drops it
        reading, _ = reread(asked_budget(min_price=10), message, CHEAP, pending="tag:cute", money="less", **raw)
        assert budget(reading) == (10, None) and reading.changes["cleared"] == ["min_price"]
        reading, _ = reread(asked_budget("パズル", min_price=10), message, {}, pending="tag:cute", money="less", **raw)
        assert budget(reading) == (None, None)
    assert leaning[0][1] == ["less", "more", "any", "other"]  # no "ok" without a budget question
    # beside an upper limit, which stays as it is when the review only says both again
    reading, _ = reread(asked_budget(min_price=5, max_price=20), message, CHEAP, pending="tag:cute", money="less",
                        about="c2", max_price=20, min_price=5)
    assert budget(reading) == (20, None)
    # about another condition, or about nothing
    for about in ("c0", "q", "none", None):
        reading, _ = reread(asked_budget(min_price=10), message, CHEAP, pending="tag:cute", money="less", about=about)
        assert budget(reading) == (None, 10)
    # an amount with it: "だから安いのだって！20ドルまで". Beside a lower limit the user asked for it is a range
    for first, after in (("安めのパズル", (20, None)), ("10ドル以上のパズル", (20, 10))):
        reading, _ = reread(asked_budget(first, min_price=10), "だから安いのだって！20ドルまで", CHEAP, pending="tag:cute",
                            max_price=20, limit="at_most")
        assert budget(reading) == after
    # the next budget question on screen
    reading, _ = reread(asked_budget(amount=20, min_price=10), message, CHEAP, pending="price:20", q="no",
                        q_words=message, money="less")
    assert budget(reading) == (20, None)
    reading, _ = reread(asked_budget("パズル", 20, min_price=10), "高いのがいいなんて言ってない", {}, pending="price:20",
                        money="less", about="q")
    assert budget(reading) == (None, None) and reading.answered is None
    # the lower limit said again is no lower amount to pay
    reading, _ = reread(asked_budget(min_price=5), "高っ", CHEAP | {"高っ": {"安いゲーム": "want"}}, pending="price:10", q="no",
                        q_words="高っ", max_price=10, min_price=5, money="less")
    assert budget(reading) == (10, None)
    # when it is not about the question, the limit stays, and does not go up to the asked amount either
    for about in ("none", "c0", None):
        reading, _ = reread(asked_budget("パズル", 20, min_price=10), "だから高いのはいらないって", {}, pending="price:20", q="no",
                            q_words="いらないって", money="less", about=about, to="question")
        assert budget(reading) == (None, 10) and reading.answered is None
    # a message without a wish for less or for any price leaves it alone, unless the review drops it
    for raw, after in (({}, (None, 10)), (dict(c1="drop"), (None, None))):
        reading, _ = reread(asked_budget("10ドル以上のパズル", min_price=10), "値段はなんでもいい", {}, pending="tag:cute",
                            money="any", about="c1", **raw)
        assert budget(reading) == after


def test_a_lower_limit_from_a_button_never_becomes_the_upper_one():
    for amount, after in ((0, (None, 0)), (5, (None, None))):  # a no to free games hides no cheap one
        state = ChatState(include=["tag:puzzle"], min_price=amount, asked=[f"price:{amount}", "tag:cute"], recent=[
            turn("安めのパズル", {"include": ["tag:puzzle"]}, asked=f"price:{amount}"),
            turn(None, {"min_price": amount}, {"key": f"price:{amount}", "answer": "no"}, asked="tag:cute")])
        reading, _ = reread(state, "なんで高いのばっかり？", CHEAP, pending="tag:cute", money="less", about="c1")
        assert budget(reading) == after


def test_a_lower_limit_stays_when_the_next_budget_question_got_a_protest_for_an_answer():
    first = "怖いのは無理、安めのパズルで"
    state = ChatState(include=["tag:horror", "tag:puzzle"], min_price=10, asked=["price:10", "price:20"], recent=[
        turn(first, {"include": ["tag:horror", "tag:puzzle"], "min_price": 10}, asked="price:20")])
    reading, _ = reread(state, "は？無理って言ったよね", {first: {"ホラー": "avoid", "パズル": "want", "安いゲーム": "want"}},
                        pending="price:20", q="no", q_words="無理", money="less", about="none", to="reading",
                        objects="yes", confirm={"c2": looks(withdraw="無理って言ったよね")})
    assert budget(reading) == (None, 10) and reading.answered is None
    assert (reading.state.include, reading.state.exclude) == (["tag:puzzle"], ["tag:horror"])


def test_an_upper_limit_goes_when_the_user_can_pay_more():
    message = "もうちょい高くてもいける"
    reading, _ = reread(asked_budget(max_price=10), message, {}, pending="tag:cute", max_price=20, money="more",
                        about="c1")
    assert budget(reading) == (None, None)  # no amount was given
    reading, _ = reread(asked_budget(max_price=10), "こだわりない", {}, pending="tag:cute", c1="drop", money="any", about="q")
    assert budget(reading) == (10, None)  # that was the answer about cute games
    # without a change of the budget in the review, and when the upper limit is only said again, nothing is asked
    for raw in ({}, dict(max_price=10)):
        reading, _ = reread(asked_budget(max_price=10), message, {}, pending="tag:cute", money="more", about="c1",
                            **raw)
        assert budget(reading) == (10, None) and leaning == []
    # nor does it go when the review keeps it and only drops the lower one
    reading, _ = reread(asked_budget(min_price=5, max_price=20), message, {}, pending="tag:cute", c2="drop",
                        money="more", about="c1")
    assert reading.state.max_price == 20


def test_a_first_message_can_name_the_least_to_pay():
    parsed = TurnUpdate(include=["tag:rpg"], max_price=10)
    answers = {"at_least": (None, 10), "at_most": (10, None), "none": (10, None), "": (10, None)}
    for limit, after in answers.items():
        put = cc.with_limit("10ドル以上のRPG", parsed, lambda messages, schema: {"limit": limit, "amount": "minimum"})
        assert (put.max_price, put.min_price, put.include) == (*after, ["tag:rpg"])
    # "40ドルでも出すから長く遊べるRPG"
    put = cc.with_limit("10ドルでも出すからRPG", parsed, lambda messages, schema: {"limit": "at_least", "amount": "can_pay"})
    assert (put.max_price, put.min_price) == (10, None)
    never = lambda messages, schema: pytest.fail("no amount to ask about")  # noqa: E731
    # a range has both, whatever the parser read
    put = cc.with_limit("10ドル以上30ドル以下のRPG", TurnUpdate(include=["tag:rpg"], max_price=30), never)
    assert (put.min_price, put.max_price, put.include) == (10, 30, ["tag:rpg"])
    # "安めのパズル" came back as 500 yen, "金欠だけど長く遊べるやつ" as 0: the next question can ask for the amount
    for made_up in (10, 0):
        put = cc.with_limit("安いRPG", TurnUpdate(include=["tag:rpg"], max_price=made_up), never)
        assert (put.max_price, put.include) == (None, ["tag:rpg"])
    assert cc.with_limit("無料のRPG", TurnUpdate(max_price=0), never).max_price == 0
    assert cc.with_limit("10ドルのRPG", TurnUpdate(include=["tag:rpg"]), never).max_price is None

    def down(messages, schema):
        raise OSError
    assert cc.with_limit("10ドル以上のRPG", parsed, down) == parsed
    assert apply_update(ChatState(), TurnUpdate(min_price=10)).min_price == 10


@pytest.mark.parametrize("message, stated", [
    ("10ドルから30ドルのホラー", (10, 30)), ("5ドル以上、20ドル以下のパズル", (5, 20)), ("10～30ドルで", (10, 30)),
    ("1,500円から3000円", (10, 20)), ("$10-$30 RPG", (10, 30)), ("between 5 and 15 dollars", (5, 15)),
    ("10ドル以下", None), ("10ドルから", None), ("30ドルから10ドル", None), ("2人から4人で遊べる", None), ("2Dから3D", None),
    ("10ドルじゃなくて20ドルまで", None), ("10ドルから20ドルに上げたい", None), ("2人から4人で遊べる10ドル以下", None)])
def test_a_price_range(message, stated):
    assert cc.price_range(message) == stated


@pytest.mark.parametrize("message, free", [
    ("無料のゲーム", True), ("タダで遊べるやつ", True), ("無料がいい", True), ("基本無料のゲーム", False), ("無料じゃなくてもいい", False),
    ("無料のもの以外", False), ("無料以外で", False), ("無料でなくても", False), ("無料は嫌", False)])
def test_a_wish_for_free_games_is_a_budget_also_when_the_parser_leaves_it_out(message, free):
    never = lambda messages, schema: pytest.fail("nothing to ask")  # noqa: E731
    assert cc.with_limit(message, TurnUpdate(), never).max_price == (0 if free else None)


@pytest.mark.parametrize("message, answer, least", [("お金払ってもいいよ", "either", None), ("高くてもいい", "either", None),
                                                    ("お金払ってもいいなんて言ってない", "no", 10), ("いや", "no", 10)])
def test_paying_is_fine_hides_no_cheap_games(message, answer, least):
    reading = read(ChatState(recent=[turn("RPG", {}, asked="price:10")]), message, pending="price:10", q="no", q_words=message)
    assert reading.changes["answer"] == answer and reading.state.min_price == least


def test_all_but_a_studio_that_was_wanted_avoids_it():
    state = ChatState(include=["studio:valve"], recent=[turn("Valveのゲームがいい", {"include": ["studio:valve"]})])
    for message, avoided in (("Valve以外にして", ["studio:valve"]), ("Valve以外でもいいや", [])):
        reading = read(state, message, links=[link("Valve", ["studio:valve"], "exclude", "Valve")], c0="avoid",
                       confirm={"c0": looks(withdraw=message)})
        assert reading.state.include == [] and reading.state.exclude == avoided


def test_no_need_of_a_thing_is_no_dislike():
    assert cc.states_dislike("ホラー", "ホラーはいや") and cc.states_dislike("Valve", "Valve以外で")
    assert not cc.states_dislike("ホラー", "ホラーはいいや") and not cc.states_dislike("Valve", "Valve以外でもいい")


@pytest.mark.parametrize("message, over", [
    ("最初からやり直したい", True), ("やっぱり最初からやり直して！", True), ("条件を全部リセットして", True), ("リセット", True),
    ("start over please", True), ("最初からやり直せるゲーム", False), ("死ぬと最初からやり直しになるのは嫌", False),
    ("リセットしないで", False), ("最初から強いやつ", False)])
def test_starting_over(message, over):
    assert bool(cc.START_OVER.fullmatch(cc._plain(message))) is over


def test_starting_over_drops_every_condition_without_the_llm():
    state = ChatState(include=["tag:puzzle"], exclude=["tag:horror"], anchors=["400"], relation="similar", max_price=10,
                      rejected=["620"], asked=["tag:cute"], turn=3, recent=[turn("パズル", {"include": ["tag:puzzle"]})])
    never = lambda messages, schema: pytest.fail("not asked")  # noqa: E731
    reading = cc.ContextReader(Linker((), ()), NAMES, never).read(state, "tag:cute", "最初からやり直したい", "ja")
    assert reading.state == ChatState(rejected=["620"], turn=3)
    assert reading.changes["removed"] == ["tag:puzzle", "tag:horror"] and reading.changes["dropped_anchors"] == ["400"]
    assert reading.changes["cleared"] == ["max_price"] and reading.fallback is None


# ---- a complaint about the budget ----

PRICE_QUESTIONS = ["price:20", "price:10", "price:5", "price:0"]
NOT_ASKED_FOR = "10ドル以下なんて頼んだっけ？"


def limited(first, second=None, button=False, asked="price:5", read_first=None, **price):
    """A budget that the first message set or, with a second one or a button, the answer to a question about it."""
    (kind, amount), = price.items()
    key = f"price:{amount:g}"
    turns = [turn(first, {"include": ["tag:puzzle"], **(read_first or {})}, asked=key)]
    if button:
        turns.append(turn(None, {kind: amount}, {"key": key, "answer": "yes" if kind == "max_price" else "no"}, asked=asked))
    elif second:
        turns.append(turn(second, {kind: amount}, {"key": key, "answer": "yes" if kind == "max_price" else "no"}, asked=asked))
    else:
        turns = [turn(first, {"include": ["tag:puzzle"], kind: amount}, asked=asked)]
    return ChatState(include=["tag:puzzle"], asked=list(dict.fromkeys([key, asked])), recent=turns, **price)


def complain(state, message, stances=None, pending="price:5", money=None, **given):
    """With "うーん、どうだろう" and other words that were no yes to a budget question read as such."""
    ways = {**NO_YES, **money} if isinstance(money, dict) else {**NO_YES, message: money}
    return reread(state, message, stances or {}, pending=pending, money=ways,
                  **{"tone": "complains", "about": "q" if pending.startswith("price:") else "c1", **given})[0]


NO_YES = {"うーん、どうだろう": "other", "うーん": "other", "寒いな今日": "other"}


def test_a_limit_nobody_asked_for_goes_when_the_user_complains():
    # "うーん、どうだろう" to "$10 or less?" was taken for a yes; a complaint reads as a wish for either side
    state = limited("のんびりできるパズル", "うーん、どうだろう", max_price=10)
    for money in ("less", "more", "any", "ok", "other", None):
        for q in ("yes", "no", "either", "unanswered"):
            reading = complain(state, NOT_ASKED_FOR, q=q, q_words=NOT_ASKED_FOR if q != "unanswered" else "", max_price=10,
                               money=money)
            assert budget(reading) == (None, None) and reading.changes["cleared"] and reading.answered is None
    # neither does another budget question follow it
    assert reading.state.asked == ["price:10", "price:5", "price:20", "price:0"]
    assert tones == [f"ユーザの前の発言: 「うーん、どうだろう」\nシステムがいま持っている条件: 予算: $10 以下\n"
                     f"システムの質問: 「予算は $5 以下でいいですか？」\nユーザの最新の発言: 「{NOT_ASKED_FOR}」"]
    # the amounts of the limit and of the question are no new ones, and its words take nothing else back
    for amount in (10, 5):
        assert budget(complain(state, NOT_ASKED_FOR, max_price=amount, amount="at_most")) == (None, None)
        assert budget(complain(state, NOT_ASKED_FOR, max_price=amount * 150, currency="JPY", amount="at_most")) == (None, None)
    message = "10ドル以下なんて頼んでないし、頭使うのはもういいや"
    reading = complain(state, message, c0="drop", confirm={"c0": looks(withdraw="頭使うのはもういいや")})
    assert budget(reading) == (None, None) and reading.state.include == []
    # with a question about a tag on screen, also when the review makes nothing of the message
    state = limited("のんびりできるパズル", "うーん、どうだろう", asked="tag:cute", max_price=10)
    for raw in ({}, {"c1": "drop"}, {"max_price": 10}):
        reading = complain(state, NOT_ASKED_FOR, pending="tag:cute", **raw)
        assert budget(reading) == (None, None) and reading.answered is None
        assert set(PRICE_QUESTIONS) <= set(reading.state.asked)


def test_a_number_that_is_no_amount_asks_for_no_limit():
    message = "5人って言ったの、人数だよ"
    first = "5人でできるパズル"
    for limit, after in (("none", None), ("at_most", 5), (None, 5)):  # a call that fails changes nothing
        assert budget(complain(limited(first, asked="tag:cute", max_price=5), message, pending="tag:cute", limit={first: limit})) \
            == (after, None)
        assert limits == [f"発言: 「{first}」"]
    assert budget(complain(limited("5ドルでできるパズル", asked="tag:cute", max_price=5), message, pending="tag:cute")) == (5, None)
    assert limits == []


def test_a_number_without_a_currency_can_be_the_users_own_limit():
    # "15で" to "$20 or less?"; "3000以下のパズル"
    message, answer = "15までって言ったじゃん、高いの出さないで", "15で"
    state = limited("パズル", asked="tag:cute", max_price=15)
    state = later(state, turn(answer, {"max_price": 15}, {"key": "price:20", "answer": "yes"}, asked="tag:cute"), since=1)
    for first in (state, *(limited(text, asked="tag:cute", max_price=20) for text in ("3000以下のパズル", "puzzle under 20"))):
        for money in ("less", "more", "other"):
            reading = complain(first, message if first is state else "予算はもう言ったよね", pending="tag:cute", money=money, limit="at_most")
            assert budget(reading) == (first.max_price, None)
    # amounts in words need no such look
    for text in ("千円以下のパズル", "ワンコインのパズル"):
        assert budget(complain(limited(text, asked="tag:cute", max_price=5), "予算もう言ったよね", pending="tag:cute", money="other")) == (5, None)
        assert limits == []


def test_a_limit_the_user_asked_for_stays_whatever_the_complaint():
    dear = "誰が3000円も出すって言った？"
    for first, stances in (("10ドル以下のパズル", {}), ("安めのパズル", CHEAP)):
        for money in ("less", "more", "any", None):
            reading = complain(limited(first, max_price=10), dear, stances, money=money, c1="drop", max_price=3000,
                               currency="JPY", amount="too_much", confirm={"c1": looks(withdraw=dear)})
            assert budget(reading) == (10, None) and reading.answered is None
        # the lower question is not answered by a complaint either
        reading = complain(limited(first, max_price=10), "予算もう言ったよね？", stances, q="yes", q_words="言ったよね", money="ok")
        assert budget(reading) == (10, None)
        reading = complain(limited(first, asked="tag:cute", max_price=10), "予算もう言ったよね？", stances, pending="tag:cute",
                           c1="drop", confirm={"c1": looks(withdraw="予算もう言ったよね")})
        assert budget(reading) == (10, None)
    # the message that set a higher limit does not ask for this one: back to that
    state = limited("20ドル以下のパズル", "うーん、どうだろう", read_first={"max_price": 20}, max_price=10)
    assert budget(complain(state, NOT_ASKED_FOR)) == (20, None)
    state = limited("5ドル以下のパズル", "うーん、どうだろう", read_first={"max_price": 5}, max_price=10)
    assert budget(complain(state, NOT_ASKED_FOR)) == (None, None)


def test_a_complaint_can_name_another_limit():
    message = "15ドルまでって言ったじゃん"
    for first, amount, after in (("のんびりできるパズル", "at_most", 15), ("のんびりできるパズル", "can_pay", None),
                                 ("10ドル以下のパズル", "at_most", 15), ("10ドル以下のパズル", "can_pay", 15),
                                 ("10ドル以下のパズル", "too_much", 10), ("10ドル以下のパズル", None, 10)):
        reading = complain(limited(first, "うーん", max_price=10) if first[0] == "の" else limited(first, max_price=10), message,
                           max_price=15, amount=amount, money="more")
        assert budget(reading) == (after, None), (first, amount)
    reading = complain(limited("10ドル以下のパズル", max_price=10), "2000円までって言ったじゃん", max_price=2000, currency="JPY",
                       amount="at_most")
    assert budget(reading) == (13.33, None)
    # with a question about a tag that the message answers as well
    reading = complain(limited("10ドル以下のパズル", max_price=10, asked="tag:cute"), "うん。あと15ドルまでって言ったよね", max_price=15,
                       pending="tag:cute", q="yes", q_words="うん", amount="at_most", money="more")
    assert budget(reading) == (15, None) and "tag:cute" in reading.state.include
    # of two amounts, the one that is meant is named
    for text, amount, currency, name in (("10ドルじゃなくて20ドルまでって言ったじゃん", 20, "USD", "20ドル"),
                                         ("1500円じゃなくて3000円までって言ったじゃん", 3000, "JPY", "3000円")):
        for first in ("10ドル以下のパズル", "のんびりできるパズル"):
            state = limited(first, *(["うーん"] if first[0] == "の" else []), max_price=10)
            assert budget(complain(state, "20ドルまでって言ったじゃん", max_price=20, amount="at_most")) == (20, None)
            assert amounts == ["発言: 「20ドルまでって言ったじゃん」"]
            assert budget(complain(state, text, max_price=amount, currency=currency, amount="at_most")) == (20, None)
            assert amounts == [f"発言: 「{text}」\n金額: {name}"]
    # the review converts yen badly by itself
    reading = complain(limited("10ドル以下のパズル", max_price=10), "2000円までって言ったじゃん", max_price=18, amount="at_most")
    assert budget(reading) == (13.33, None)


def test_a_limit_the_user_agreed_to_goes_unless_dear_games_are_the_complaint():
    yes = "うん、それで"
    for given in (dict(button=True), dict(second=yes)):
        def said(message, money, **raw):
            state = limited("のんびりできるパズル", asked="tag:cute", max_price=10, **given)
            ways = [budget(complain(state, message, pending="tag:cute", money={message: money, yes: way}, **raw))
                    for way in ("ok", "less")]
            assert ways[0] == ways[1]
            return ways[0]

        assert said("高いのばっかりじゃん", "less") == (10, None)
        assert said("安いのがいいなんて言ってない", "more", c1="drop") == (None, None)
        assert said("いつ予算の話した？", "other") == (None, None)
        # the amounts: what is said of the one that is set, and of a higher one
        assert said("10ドルまでって言ったよね？", "other", amount="at_most") == (10, None)
        assert said("10ドルまでなんて言ってないよ", "other", amount="too_much") == (None, None)
        assert said("誰が2000円も出すって言った？", "more", max_price=2000, currency="JPY", amount="too_much") == (10, None)
        assert said("5ドルじゃ何も買えないよね？", "more", max_price=5, amount="too_much") == (None, None)
        assert said("500円じゃ何も買えないよね？", "more", max_price=500, currency="JPY", amount="too_much") == (None, None)
        assert said("1500円までなんて言ってないよ", "other", max_price=1500, currency="JPY", amount="too_much") == (None, None)
    # a yes that says nothing of money when it is asked about alone was none
    state = limited("のんびりできるパズル", "うーん、どうだろう", asked="tag:cute", max_price=10)
    for way, after in (("other", None), ("more", None), (None, 10)):  # a call that fails changes nothing
        reading = complain(state, "高いのばっかりじゃん", pending="tag:cute", money={"高いのばっかりじゃん": "less", "うーん、どうだろう": way})
        assert budget(reading) == (after, None)
    # nor were words that the review took the budget from, with another question on screen
    other = state.model_copy(update={"recent": [state.recent[0], state.recent[1].model_copy(update={"button": None})]})
    reading = complain(other, "高いのばっかりじゃん", pending="tag:cute", money={"高いのばっかりじゃん": "less", "うーん、どうだろう": "ok"})
    assert budget(reading) == (None, None)
    complain(state, "高いのばっかりじゃん", pending="tag:cute", money="less")
    assert leaning[-1][0] == "ユーザの前の発言: 「のんびりできるパズル」\nシステムの質問: 「予算は $10 以下でいいですか？」\n" \
                             "ユーザの最新の発言: 「うーん、どうだろう」"


def test_a_complaint_to_the_budget_question_hides_no_cheap_game():
    message = "なんで安いのに絞るの？"
    for to in ("reading", "other", None):
        reading = complain(asked_budget("パズル"), message, pending="price:10", q="no", q_words=message, money="more", to=to)
        assert budget(reading) == (None, None) and reading.answered is None
    # and its words take no other condition back
    reading = complain(asked_budget("パズル"), message, pending="price:10", q="no", q_words=message, c0="drop", money="more", to="other",
                       confirm={"c0": looks(withdraw=message)})
    assert budget(reading) == (None, None) and reading.state.include == ["tag:puzzle"]
    # words that speak to the question are its answer
    for to in ("question", "both"):
        reading = complain(asked_budget("パズル"), message, pending="price:10", q="no", q_words=message, money="more", to=to)
        assert budget(reading) == (None, 10)
    assert (len(leaning), len(topics)) == (1, 1)  # asked once, for both steps
    # not caring about the price is no answer that needs the question again
    reading = complain(asked_budget("パズル"), message, pending="price:10", q="either", q_words=message, money="any", to="question")
    assert budget(reading) == (None, None) and set(PRICE_QUESTIONS) <= set(reading.state.asked)
    # an earlier wish for cheap games agrees to no amount: "そこまで安いのに絞れとは言ってないよ"
    for q in ("no", "unanswered"):
        reading = complain(asked_budget(), message, CHEAP, pending="price:10", q=q, q_words=message if q == "no" else "", money="more",
                           to="reading")
        assert budget(reading) == (None, None) and reading.answered is None
    # with "安いのって何回言わせるの" it is as without a complaint
    assert budget(complain(asked_budget("パズル"), message, pending="price:10", q="no", q_words=message, money="less")) == (10, None)
    # a yes needs no such look, and another amount is read as one
    complain(asked_budget("パズル"), "うん", pending="price:10", q="yes", q_words="うん", money="ok")
    assert tones == []
    reading = complain(asked_budget("パズル"), "15ドルまで出すって言ったじゃん", pending="price:10", max_price=15, limit="at_most", money="more")
    assert budget(reading) == (15, None)


def test_a_lower_limit_nobody_asked_for_goes_on_a_complaint():
    message = "高いのがいいなんて言ってない"
    for pending in ("price:20", "tag:cute"):
        state = limited("のんびりできるパズル", "寒いな今日", asked=pending, min_price=10)
        reading = complain(state, message, pending=pending, money="less", **({"q": "no", "q_words": message} if pending[0] == "p" else {}))
        assert budget(reading) == (None, None)
        reading = complain(state, message, pending=pending, money="more")
        assert budget(reading) == (None, None)
        # unless the user's own words rule cheap games out
        first = "安物じゃないパズル"
        reading = complain(limited(first, asked=pending, min_price=10), message, {first: {"安いゲーム": "avoid"}}, pending=pending, money="more")
        assert budget(reading) == (None, 10)
    # an earlier wish for cheap ones speaks against it
    state = limited("安めのパズル", "寒いな今日", asked="price:20", min_price=10)
    assert budget(complain(state, message, CHEAP, pending="price:20", money="more")) == (None, None)
    assert budget(complain(state, "なんで高いのばっかり出てくるの", CHEAP, pending="tag:cute", money="less")) == (10, None)
    # a no to free games is no limit to complain about
    state = limited("のんびりできるパズル", button=True, asked="tag:cute", min_price=0)
    assert budget(complain(state, message, pending="tag:cute", money="less")) == (None, 0) and tones == []


def test_a_lower_limit_the_user_chose_stays_when_cheap_games_are_the_complaint():
    message, no = "なんで安いのばっかり出すの", "もっと出せるよ"
    for given in (dict(button=True), dict(second=no)):
        for pending in ("price:20", "tag:cute"):
            state = limited("のんびりできるパズル", asked=pending, min_price=10, **given)
            for money, after in (("more", 10), ("less", None), ("any", None), ("other", None)):
                reading = complain(state, message, pending=pending, money={message: money, no: "more"})
                assert budget(reading) == (None, after), (given, pending, money)
    # a no that leans to no dearer games was none, and a call that fails removes nothing
    for way, after in (("other", None), ("less", None), (None, 10)):
        assert budget(complain(state, message, pending="tag:cute", money={message: "more", no: way})) == (None, after)


def test_a_limit_the_user_took_back_is_not_their_own():
    never_mind, message = "やっぱり値段は気にしない", "値段は気にしないって言ったよね？"
    tone = {never_mind: "changes", message: "complains", "ふーん": "other"}
    given = dict(pending="tag:cute", c1="drop", confirm={"c1": looks(withdraw=message)}, tone=tone)
    for first, stances in (("10ドル以下のパズル", {}), ("安めのパズル", CHEAP)):
        state = limited(first, asked="tag:horror", max_price=10)
        for money, after in (("any", None), ("more", None), ("less", 10)):
            assert budget(complain(later(state, turn(never_mind), turn("ふーん")), message, stances, money=money, **given)) == (after, None)
            assert budget(complain(later(state, turn("ふーん")), message, stances, money=money, **given)) == (10, None)
    assert tones[1] == "ユーザの前の発言: 「安めのパズル」\nシステムがいま持っている条件: 予算: $10 以下\nユーザの最新の発言: 「ふーん」" \
        if len(tones) > 1 else money == "less"
    # that is enough, also when the review leaves the limit alone
    state = later(limited("10ドル以下のパズル", asked="tag:horror", max_price=10), turn(never_mind))
    assert budget(complain(state, message, money="any", pending="tag:cute", tone=tone)) == (None, None)
    # nor do the words that set it, though they change the user's mind, or a wish for cheap games after them
    for turns, stances in (([turn("やっぱり10ドル以下で", {"max_price": 10})], {}),
                           ([turn(never_mind), turn("やっぱり安めがいい")], {**CHEAP, "やっぱり安めがいい": {"安いゲーム": "want"}})):
        state = later(limited("安めのパズル", asked="tag:horror", max_price=10), *turns)
        reading = complain(state, message, stances, money="any", pending="tag:cute",
                           tone={**tone, "やっぱり10ドル以下で": "changes", "やっぱり安めがいい": "changes"})
        assert budget(reading) == (10, None)
    # words before the limit do not take it back
    state = later(limited("パズル", asked="tag:horror", max_price=10), turn(never_mind), turn("10ドル以下で", {"max_price": 10}), since=1)
    assert budget(complain(state, message, money="any", **given)) == (10, None)


def test_a_wish_for_cheap_games_asks_for_no_amount():
    state = limited("安めのパズル", "うーん、どうだろう", max_price=5, asked="tag:cute")
    for message, raw, money, after in (("5ドル以下なんて頼んだっけ？", {"max_price": 5}, "more", None),
                                       ("5ドル以下なんて頼んだっけ？", {"max_price": 5}, "other", None),
                                       ("5ドル以下って言ったよね？", {"max_price": 5}, "less", 5),
                                       ("予算もう言ったよね？", {}, "more", 5)):
        assert budget(complain(state, message, CHEAP, pending="tag:cute", money=money, **raw)) == (after, None), (message, money)


def test_the_limit_before_one_nobody_asked_for_comes_back():
    misread = turn("うーん、どうだろう", {"max_price": 10}, {"key": "price:10", "answer": "yes"}, asked="tag:cute")
    never_mind = "やっぱり値段は気にしない"
    lower, pressed = turn("やっぱり20ドル以下で", {"max_price": 20}), turn(None, {"max_price": 20}, {"key": "price:20", "answer": "yes"})
    dear = limited("30ドル以下のパズル", max_price=30)
    tone = {NOT_ASKED_FOR: "complains", never_mind: "changes", "ふーん": "other"}
    for turns, after in (([], 30), ([lower], 20), ([pressed], 20), ([turn("ふーん")], 30), ([turn(never_mind)], None),
                         ([turn(never_mind), lower], 20), ([lower, turn(never_mind)], None),
                         ([turn("5ドル以下で", {"max_price": 5})], None)):
        for pending in ("price:5", "tag:cute"):
            reading = complain(later(dear, *turns, misread, max_price=10), NOT_ASKED_FOR, pending=pending, tone=tone, max_price=10)
            assert budget(reading) == (after, None), (len(turns), after)
            # the message does not say that amount
            assert reading.changes["cleared"] == ["max_price"] and reading.changes["max_price"] is None
            assert reading.read.max_price is None and reading.answered is None
    # two that nobody asked for
    twice = later(limited("パズル", "うーん", asked="price:10", max_price=20), misread, max_price=10)
    assert budget(complain(twice, NOT_ASKED_FOR, pending="tag:cute", tone=tone, max_price=10)) == (None, None)
    # buttons say nothing of taking it back
    assert budget(complain(later(dear, ACTION, misread, max_price=10), NOT_ASKED_FOR, pending="tag:cute", tone=tone, max_price=10)) \
        == (30, None)
    assert all("None" not in text for text in tones)
    # beside a lower limit, and one that goes with it
    state = later(dear, turn("5ドルより上", {"min_price": 5}), misread, max_price=10, min_price=5)
    assert budget(complain(state, NOT_ASKED_FOR, pending="tag:cute", tone=tone, about="c1", max_price=10)) == (30, 5)
    state = later(dear, turn("寒いな今日", {"min_price": 35}), misread, max_price=10, min_price=35)
    assert budget(complain(state, NOT_ASKED_FOR, pending="price:5", tone=tone, max_price=10)) == (30, None)
    # not below a lower limit
    state = later(dear, turn("35ドルより上", {"min_price": 35}), misread, max_price=10, min_price=35)
    assert budget(complain(state, NOT_ASKED_FOR, pending="tag:cute", tone=tone, about="c1", max_price=10)) == (None, 35)
    # one that the user agreed to stays, not the higher one before it
    state = later(dear, turn(None, {"max_price": 10}, {"key": "price:10", "answer": "yes"}, asked="tag:cute"), max_price=10)
    assert budget(complain(state, "高いのばっかりじゃん", pending="tag:cute", money="less")) == (10, None)


def test_a_complaint_about_something_else_leaves_the_budget():
    message = "怖いの無理なんだってば"
    state = limited("のんびりできるパズル", "うーん、どうだろう", max_price=10)
    for about, money in (("c0", "other"), ("c0", None), ("none", "more"), (None, "other")):
        assert budget(complain(state, message, about=about, money=money)) == (10, None), (about, money)
        assert len(topics) == 1  # asked once, for all steps
    assert budget(complain(state, message, about="c0", money="any")) == (None, None)  # its words are about money
    state = limited("のんびりできるパズル", "うーん、どうだろう", asked="tag:cute", max_price=10)
    assert budget(complain(state, message, pending="tag:cute", about="none", money="other")) == (10, None)
    assert budget(complain(state, message, pending="tag:cute", about="none", money="more")) == (None, None)
    # not asked when no budget is in play, or when the message changes something else or answers the question
    complain(asked_budget("パズル", amount=10), message, pending="tag:cute")
    assert tones == []
    for raw in ({"c0": "drop"}, {"q": "want", "q_words": message}, {"links": [link(message, ["tag:horror"], "exclude")]}):
        complain(state, message, pending="tag:cute", **raw)
        assert tones == [], raw


def test_a_change_of_mind_about_the_budget_is_no_complaint():
    message = "やっぱりお金は気にしない"
    for tone in ("changes", "other", None):
        reading = complain(limited("10ドル以下のパズル", max_price=10), message, tone=tone, c1="drop", q="either", q_words=message,
                           money="any", confirm={"c1": looks(withdraw=message)})
        assert budget(reading) == (None, None) and reading.state.asked == ["price:10", "price:5"]
    # nor a protest about how the system took it: whom it speaks to is asked only when the tone does not say
    for tone, to_ask in (("changes", 0), ("other", 1)):
        complain(limited("10ドル以下のパズル", max_price=10), "逆だわ、高くてもいい", tone=tone, c1="drop", q="no", q_words="逆だわ",
                 money="more", confirm={"c1": looks(withdraw="逆だわ")})
        assert len(addressed) == to_ask


def test_a_yes_to_a_lower_budget_does_not_lift_the_limit():
    # "むしろ" sounds like a wish for dearer games, and the review heard the yes
    message = "あ、そのくらいだとむしろ助かる！"
    reading, _ = reread(limited("20ドル以下のパズル", asked="price:10", max_price=20), message, {}, pending="price:10", q="yes",
                        q_words=message, c1="drop", max_price=10, money="more", tone="other", to="question",
                        confirm={"c1": looks(withdraw="むしろ")})
    assert budget(reading) == (10, None) and reading.answered.answer == "yes"
    # without the yes the user can pay more
    reading, _ = reread(limited("20ドル以下のパズル", asked="price:10", max_price=20), "もっと出せる", {}, pending="price:10",
                        c1="drop", money="more", about="q", tone="other")
    assert budget(reading) == (None, None)


def later(state, *turns, since=0, **changes):
    """The state after more turns, with the turns from `since` on."""
    state = state.model_dump()
    return ChatState(**{**state, **changes, "recent": [*state["recent"], *turns][since:]})


ACTION = turn(None, {"include": ["tag:horror"]}, {"key": "tag:horror", "answer": "yes"}, asked="tag:cute")


def test_where_the_budget_came_from_is_looked_for_in_all_the_turns_that_are_kept():
    dear, yes = "高いのばっかりじゃん、予算どこいった", "うん、それで"
    given = dict(pending="tag:cute", c1="drop", confirm={"c1": looks(withdraw=dear)})
    for n in (1, 3, 5):
        for state in (limited("10ドル以下のパズル", asked="tag:horror", max_price=10),
                      limited("のんびりできるパズル", button=True, asked="tag:horror", max_price=10),
                      limited("のんびりできるパズル", yes, asked="tag:horror", max_price=10)):
            assert budget(complain(later(state, *[ACTION] * n), dear, money={dear: "less", yes: "ok"}, **given)) == (10, None)
        reading = complain(later(limited("安めのパズル", asked="tag:horror", max_price=10), turn("ふーん"), *[ACTION] * n), dear, CHEAP,
                           money="more", **given)
        assert budget(reading) == (10, None)
        state = later(limited("のんびりできるパズル", "うーん、どうだろう", asked="tag:horror", max_price=10), *[ACTION] * n)
        assert budget(complain(state, NOT_ASKED_FOR, pending="tag:cute")) == (None, None)
        # the LLM sees the last three turns, as ever
        for text in (*tones, *reviews):
            assert ("どうだろう" in text) == (n < 3) and "のんびり" not in text or n == 1
    # a turn that is gone tells nothing of who asked for it: the message is read as before
    state = limited("10ドル以下のパズル", asked="tag:horror", max_price=10)
    state = later(state, *[ACTION] * 3, since=1)
    for money in ("less", "other", None):
        assert budget(complain(state, dear, pending="tag:cute", money=money)) == (10, None)
    state = limited("安物じゃないパズル", asked="tag:horror", min_price=10)
    state = later(state, *[ACTION] * 3, since=1)
    for money in ("more", "other"):
        assert budget(complain(state, "安いのは嫌って言ったよね", pending="tag:cute", money=money)) == (None, 10)
    # the latest turn that set it counts
    state = later(limited("のんびりできるパズル", "うーん、どうだろう", asked="price:10", max_price=10),
                  turn(None, {"max_price": 10}, {"key": "price:10", "answer": "yes"}, asked="tag:cute"))
    assert budget(complain(state, dear, money="less", **given)) == (10, None)


def test_a_call_that_fails_removes_no_limit():
    state = limited("安いパズルがいい", asked="tag:cute", max_price=10)
    for state in (state, later(limited("安いパズルがいい", asked="tag:cute", max_price=10), turn("ふーん")),
                  limited("ふーん", "安いパズルがいい", asked="tag:cute", max_price=10)):
        reading = complain(state, "高いのは嫌だって言ったよね", {"安いパズルがいい": {"安いゲーム": None}}, pending="tag:cute", money="other")
        assert budget(reading) == (10, None)


def test_a_complaint_reads_only_the_amounts_it_writes():
    for raw in (dict(max_price=0, min_price=0, currency="JPY"), dict(max_price=5)):  # the review makes some up
        reading = complain(limited("20ドル以下のパズル", max_price=20, asked="tag:cute"), "高いのは嫌だって言ったじゃん", pending="tag:cute",
                           amount="at_most", money="less", **raw)
        assert budget(reading) == (20, None)
    # yen as the message has them, whatever the review made of them
    for amount, currency in ((6.7, "JPY"), (580, "JPY"), (1000, None), (1000, "JPY")):
        reading = complain(limited("1000円以下のパズル", max_price=6.67), "1000円までって言ったじゃん", amount="at_most", money="less",
                           max_price=amount, currency=currency)
        assert budget(reading) == (6.67, None)
    reading = complain(limited("のんびりできるパズル", button=True, max_price=10), "誰が3000円も出すって言った？", money="more",
                       amount="too_much", max_price=20, currency="JPY")
    assert budget(reading) == (10, None)
    # other ways to write the user's own limit
    for first in ("10$以下のパズル", "puzzle, 1500 yen or less", "puzzle under ¥1500", "10 USD max, puzzle"):
        assert budget(complain(limited(first, max_price=10), "予算はもう言ったよね", money="other")) == (10, None), first


def test_a_complaint_about_the_lower_budget_hides_no_cheap_game():
    message = "5ドルじゃ何も買えないって言ってるじゃん"
    reading = complain(limited("10ドル以下のパズル", max_price=10), message, q="no", q_words=message, max_price=5, amount="too_much",
                       money="more", to="question")
    assert budget(reading) == (10, None)
    message = "安すぎて何も買えないって言ってるじゃん"
    reading = complain(limited("10ドル以下のパズル", max_price=10), message, q="no", q_words=message, money="more", to="question")
    assert budget(reading) == (10, None) and addressed == []


def test_an_answer_about_a_tag_stands_beside_a_complaint_about_the_budget():
    message = f"どっちでもいい。{NOT_ASKED_FOR}"
    reading = complain(limited("のんびりできるパズル", "うーん、どうだろう", max_price=10, asked="tag:cute"), message, pending="tag:cute",
                       q="either", q_words="どっちでもいい", max_price=10)
    assert budget(reading) == (None, None) and reading.answered.answer == "no_preference"
    # and a yes to a tag does not keep a limit that the user would go above
    message = "うん、もっと出せるよ"
    reading = complain(limited("10ドル以下のパズル", max_price=10, asked="tag:cute"), message, pending="tag:cute", q="yes", q_words="うん",
                       c1="drop", money="more", tone="changes", confirm={"c1": looks(withdraw=message)})
    assert budget(reading) == (None, None) and "tag:cute" in reading.state.include


def test_an_amount_named_before_is_not_the_complaints():
    # the review takes the amount over from the conversation: "10ドル以下なんて頼んだっけ？" came back as 30, "15ドルまで" as 20
    misread = turn("うーん、どうだろう", {"max_price": 10}, {"key": "price:10", "answer": "yes"}, asked="tag:cute")
    state = later(limited("30ドル以下のパズル", max_price=30), turn("やっぱり20ドル以下で", {"max_price": 20}), misread, max_price=10)
    cheap = {"30ドル以下のパズル": {"安いゲーム": "want"}, "やっぱり20ドル以下で": {"安いゲーム": "want"}}
    for money in ("less", "more"):
        reading = complain(state, NOT_ASKED_FOR, cheap, pending="tag:cute", max_price=30, amount="at_most", money=money)
        assert budget(reading) == (20, None)
    state = limited("のんびりできるパズル", button=True, max_price=10)
    for message, raw, after in (("15ドルまでって言ったじゃん", dict(max_price=20), 15), ("15ドルまでって言ったじゃん", dict(max_price=15), 15),
                                ("15.50ドルまでって言ったじゃん", dict(max_price=20), 15.5),
                                ("予算1,500円までって言ったじゃん", dict(max_price=1500, currency="JPY"), 10),
                                ("1,800円までって言ったじゃん", dict(max_price=30), 12),
                                ("5人で15って言ったじゃん", dict(max_price=20), None), ("20って書いたの誰？", dict(max_price=60), None),
                                ("ワンコインまでって言ったじゃん", dict(max_price=3.33), 3.33),
                                ("15までって言ったじゃん", dict(max_price=15), 15),
                                ("無料じゃなくて5ドルまでって言ったじゃん", dict(max_price=5), 5),
                                ("5人で15ドルまでって言ったじゃん", dict(max_price=30), 15), ("$15 max, I said", dict(max_price=30), 15),
                                ("3000円なんて言ってないよ", dict(max_price=60, min_price=50), 20)):
        assert budget(complain(state, message, pending="tag:cute", money="more", amount="at_most", **raw)) == (after, None), (message, raw)
    # both amounts are known: nothing new is named
    message = "5ドル以下も10ドル以下も頼んでないよ"
    reading = complain(limited("のんびりできるパズル", "うーん", max_price=10), message, max_price=10, min_price=5, money="more")
    assert budget(reading) == (None, None)
    # nor is a free game what the user wants when the yes to it was misread
    state = limited("のんびりできるパズル", "うーん、どうだろう", asked="tag:cute", max_price=0)
    assert budget(complain(state, "無料がいいなんて言ってないよ", pending="tag:cute", max_price=0, money="more")) == (None, None)
    # "free" is an amount of 0, whatever the review makes of it
    reading = complain(asked_budget("パズル"), "無料がいいなんて言ってないよ", pending="price:0", q="no", max_price=20, limit="at_least",
                       amount="too_little", money="more", to="reading")
    assert budget(reading) == (None, None) and reading.answered is None


def test_amounts_are_read_however_they_are_written():
    for message, amount, given in (("I said $15, right?", 15, [(15, "15ドル")]), ("who said $25, or $30.", 25, [(25, "25ドル")]),
                                   ("$1,500.50, seriously?", 1500.5, [(1500.5, "1500.50ドル")]), ("$ 15. max", 20, [(15, "15ドル")]),
                                   # of two that are close, the one that is meant
                                   ("20ドルじゃなくて25ドルまで", 25, [(25, "25ドル")]), ("2500円じゃなくて3000円まで", 20, [(20, "3000円")]),
                                   ("under 20, not 25", 25, [(25, "25ドル")]),
                                   # thousands, amounts in words, and "free" beside them
                                   ("1万円まで", 66.67, [(66.67, "10000円")]), ("3千円まで", 20, [(20, "3000円")]),
                                   ("無料ばっかりだけど、千円まで出せる", 6.67, [(6.67, "")]), ("無料じゃなくてワンコインまで", 3.33, [(3.33, "")]),
                                   ("無料がいいなんて言ってない", 20, [(0, "")]), ("5人で千円まで", 6.67, [(6.67, "")]),
                                   ("無料で5人用なんて言ってない", 20, []), ("under ¥1500", 10, [(10, "1500円")]), ("under ¥1500", 40, [(10, "1500円")]),
                                   ("１５ドルまでって言った", 15, [(15, "15ドル")]), ("1.5.2ドル, 3,,4ドル", 9, []),
                                   ("$, $. ¥,", 9, []), ("値段の話はしてない", 9, []), ("", 9, []),
                                   ("2,000円,って言った", 13.33, [(13.33, "2000円")])):
        assert cc._complained_amounts(cc.Review(max_price=amount), message) == given, message
        assert cc._complained_amounts(cc.Review(), message) == []


def test_a_limit_that_was_dropped_is_not_the_users_own_any_more():
    # by a message that was read so, or by the button that drops the budget
    dear = limited("20ドル以下のパズル", max_price=20, asked="tag:horror")
    dropped = turn("もっと出せるよ", {"dropped": ["max_price"]}, asked="price:10")
    tone = {"もっと出せるって言ったよね？": "complains", NOT_ASKED_FOR: "complains", "もっと出せるよ": "other"}
    for amount in (20, 10):
        misread = turn("うーん、どうだろう", {"max_price": amount}, {"key": f"price:{amount}", "answer": "yes"}, asked="tag:cute")
        state = later(dear, dropped, misread, max_price=amount)
        for message, money in (("もっと出せるって言ったよね？", "more"), (NOT_ASKED_FOR, "less")):
            assert budget(complain(state, message, pending="tag:cute", money=money, tone=tone)) == (None, None), (amount, message)
        # one that was named again since then is
        state = later(dear, dropped, turn("やっぱり20ドル以下で", {"max_price": 20}), misread, max_price=amount)
        assert budget(complain(state, NOT_ASKED_FOR, pending="tag:cute", money="less", tone=tone)) == (20, None)
    # the other limit is not touched by it
    state = later(limited("10ドルより上のパズル", min_price=10, asked="tag:horror"), dropped)
    assert budget(complain(state, "安いのはいらないって", pending="tag:cute", money="more")) == (None, 10)
    # each turn says what it dropped, and a limit that came back was not
    state = limited("のんびりできるパズル", "うーん、どうだろう", asked="tag:cute", max_price=10)
    assert complain(state, NOT_ASKED_FOR, pending="tag:cute").read.dropped == ["max_price"]
    state = later(dear, turn("うーん、どうだろう", {"max_price": 10}, {"key": "price:10", "answer": "yes"}, asked="tag:cute"), max_price=10)
    reading = complain(state, NOT_ASKED_FOR, pending="tag:cute", tone=tone)
    assert budget(reading) == (20, None) and reading.read.dropped == []
    assert complain(state, "ふーん", pending="tag:cute", tone="other").read.dropped == []


def test_a_complaint_that_says_which_games_it_wants_is_read_as_that():
    # the first message was read the wrong way round, or only in part
    message = "20ドル以上って言ったじゃん！"
    state = limited("20ドル以上のパズル", max_price=20, asked="tag:cute")
    for raw in (dict(min_price=20), dict(max_price=20)):
        reading = complain(state, message, pending="tag:cute", limit="at_least", amount="minimum", money="more", **raw)
        assert budget(reading) == (None, 20)
    # a rhetorical question sounds the same: the first message decides
    message = "10ドルより高くていいなんて言った？"
    for state in (limited("10ドル以下のパズル", max_price=10, asked="tag:cute"),
                  later(limited("20ドル以上のパズル", max_price=20, asked="tag:horror"), turn("10ドルまで", {"max_price": 10}), max_price=10)):
        reading = complain(state, message, pending="tag:cute", max_price=10, money="more", amount="minimum",
                           limit={message: "at_least", "20ドル以上のパズル": "at_least", "10ドルまで": "at_most"})
        assert budget(reading) == (10, None)
    # with only a lower limit there is none to put right
    reading = complain(limited("10ドル以上のパズル", min_price=10, asked="tag:cute"), "10ドル以上って言ったよね", pending="tag:cute",
                       min_price=10, amount="minimum", limit="at_least", money="more")
    assert budget(reading) == (None, 10)
    state = limited("10ドルから20ドルのパズル", max_price=20, asked="tag:cute")
    reading = complain(state, "10ドルから20ドルって言ったじゃん", pending="tag:cute", max_price=20, min_price=10, amount="can_pay", money="more")
    assert budget(reading) == (20, 10)
    # the amount on screen: "$10 or less?"
    message = "だから10ドルまでって言ったじゃん"
    for money in ("ok", "less"):
        for q in ("yes", "unanswered"):
            given = dict(pending="price:10", q=q, q_words=message if q == "yes" else "", max_price=10, limit="at_most", amount="at_most",
                         money=money)
            assert budget(complain(asked_budget("パズル"), message, **given)) == (10, None)
        state = limited("20ドル以下のパズル", max_price=20, asked="price:10")
        assert budget(complain(state, message, **{**given, "q": "yes", "q_words": message})) == (10, None)


def test_an_amount_that_was_only_mentioned_is_not_the_users_own_limit():
    first, message = "前に5ドルで買ったPortalみたいなパズル", "5ドル以下なんて頼んでないけど"
    state = limited(first, max_price=5, asked="tag:cute")
    for limit, said, after in (("none", "other", None), ("at_least", "too_little", None), ("at_most", "at_most", 5), (None, None, 5),
                               ("none", "at_most", 5), ("at_most", "other", 5)):  # both questions must say so
        reading = complain(state, message, pending="tag:cute", max_price=5, money="more", limit={first: limit},
                           amount={first: said, message: "too_little"})
        assert budget(reading) == (after, None), (limit, said)
    # asked only when the complaint speaks against that amount
    assert budget(complain(state, "予算もう言ったよね", pending="tag:cute", money="less", limit="none")) == (5, None) and limits == []
    state = limited("10ドル以上のパズル", min_price=10, asked="tag:cute")
    for limit, after in (("at_least", 10), ("at_most", None)):
        reading = complain(state, "10ドル以上なんて言ってない", pending="tag:cute", max_price=10, money="other", amount="other",
                           limit={"10ドル以上のパズル": limit})
        assert budget(reading) == (None, after)


def test_an_annoyed_yes_to_the_lower_budget_is_a_yes():
    message = "だから5ドル以下がいいって言ってるじゃん"
    state = limited("10ドル以下のパズル", max_price=10)
    given = dict(q="yes", q_words=message, max_price=5, limit="at_most")
    reading = complain(state, message, money="less", **given)
    assert budget(reading) == (5, None) and reading.answered.answer == "yes"
    # only when all of it says so
    for other in (dict(money="more"), dict(money="less", max_price=10), dict(money="less", q="no")):
        assert budget(complain(state, message, **{**given, **other})) == (10, None), other
    assert budget(complain(state, "予算オーバーしてるよ", money="less", **{**given, "q_words": "予算オーバーしてるよ"})) == (10, None)


def test_a_complaint_is_about_one_of_two_limits():
    message = "5ドルより高いのなんて頼んでないけど"
    state = limited("のんびりできるパズル", button=True, asked="price:5", max_price=20)
    state = later(state, turn("寒いな今日", {"min_price": 5}, {"key": "price:5", "answer": "no"}, asked="tag:cute"),
                  min_price=5)
    assert budget(complain(state, message, pending="tag:cute", about="c2", money="other")) == (20, None)
    assert budget(complain(state, message, pending="tag:cute", about="c1", money="more")) == (None, 5)
    # what the review changes tells it while a budget question is on screen
    assert budget(complain(state, message, pending="price:10", c2="drop", money="more")) == (20, None)
    cheap = later(state, turn("安めがいい"))  # and that is no yes to the question
    assert budget(complain(cheap, message, {"安めがいい": {"安いゲーム": "want"}}, pending="price:10", c2="drop", money="more")) == (20, None)
    assert budget(complain(state, message, pending="price:10", money="more")) == (None, None)
    # and the amount on screen, when the user agreed to the other
    message = "5ドル以下なんて言ってないよ"
    state = limited("のんびりできるパズル", button=True, max_price=10)
    assert budget(complain(state, message, max_price=5, amount="too_much", money="more")) == (10, None)


def test_a_budget_named_after_a_complaint_counts():
    state = complain(limited("のんびりできるパズル", "うーん、どうだろう", asked="tag:cute", max_price=10), NOT_ASKED_FOR, pending="tag:cute").state
    assert state.max_price is None and set(PRICE_QUESTIONS) <= set(state.asked)
    reading, _ = reread(state, "20 dollars max is fine", {}, pending="tag:cute", max_price=20, limit="at_most")
    assert budget(reading) == (20, None)


# ---- irony: the change that a message seems to make is asked about before it is made ----

APPARENTLY = "勝手に10ドル以下にされてて草"


def test_an_amount_that_the_system_put_there_sets_no_budget():
    given = dict(max_price=10, limit="at_most", tone="other")
    for by, most in (("self", 10), (None, 10), ("system", None), ("other", None)):
        reading, _ = reread(asked_budget("パズル", amount=20), APPARENTLY, {}, pending="tag:cute", decided_by=by, **given)
        assert budget(reading) == (most, None) and checks == [("decided_by", f"発言: 「{APPARENTLY}」")]
        # after such a complaint the budget is not asked about; small talk about a price is none
        assert ("price:5" in reading.state.asked) == (by == "system")
        assert (reading.info.get("not_meant"), reading.changes["kept_budget"]) == \
            (("system", True) if by == "system" else (None, False))
    # a question about that amount is not answered with it, whatever the review heard
    for q in ("yes", "no", "unanswered"):
        for by, answered in (("system", None), ("self", "yes")):
            reading, _ = reread(asked_budget("パズル"), APPARENTLY, {}, pending="price:10", decided_by=by, q=q,
                                q_words=APPARENTLY if q != "unanswered" else "", **given)
            assert budget(reading) == ((10, None) if by == "self" else (None, None)), (q, by)
            assert (reading.answered and reading.answered.answer) == answered
    # with no question on the screen, or one about a tag, nobody is asked whom it speaks to
    for state, pending in ((ChatState(include=["tag:puzzle"], recent=[turn("パズル", {"include": ["tag:puzzle"]})]), None),
                           (asked_budget("パズル", amount=20), "tag:cute")):
        reading, _ = reread(state, APPARENTLY, {}, pending=pending, decided_by="system", to="question", **given)
        assert budget(reading) == (None, None) and addressed == []


def test_an_amount_that_is_no_budget_is_left_out_and_the_rest_decides():
    message = "うん、それで。友達は60ドルのやつ買ってたけど"
    given = dict(pending="price:10", q="yes", q_words="うん、それで", max_price=60, limit="at_most", tone="other", decided_by="other")
    reading, _ = reread(asked_budget("パズル"), message, {}, money="ok", **given)
    assert budget(reading) == (10, None) and reading.answered.answer == "yes" and not reading.changes["kept_budget"]
    # a wrong lower limit goes: "60ドルとか誰が買うの" writes an amount, and asks for cheap games all the same
    message = "高いのばっかり出さないで、60ドルとか誰が買うの"
    given = dict(pending="tag:cute", c1="drop", money="less", about="c1", tone="other", decided_by="other", limit="at_most",
                 confirm={"c1": looks(withdraw=message)})
    for amounts_read in ({}, {"max_price": 60}):
        reading = complain(limited("安めのパズル", "寒いな今日", asked="tag:cute", min_price=10), message, CHEAP, **given, **amounts_read)
        assert budget(reading) == (10, None), amounts_read
    # an upper one stays when the rest says nothing of it, and the budget can still be asked about
    message = "友達が別ゲーに2万円溶かしてて笑う"
    for state in (limited("20ドル以下のパズル", asked="tag:cute", max_price=20),
                  limited("のんびりできるパズル", "うーん", asked="tag:cute", max_price=20)):
        reading = complain(state, message, **{**given, "money": "other", "max_price": 133})
        assert budget(reading) == (20, None) and "price:5" not in reading.state.asked


def test_irony_hides_no_cheap_games():
    # "10ドル以下しか買えない人に見えます？" and "金持ちに見えるんだ、へえ" are no wish for dear games only
    message = "10ドル以下しか買えない人に見えます？"
    given = dict(max_price=10, q="no", q_words=message, limit="at_least", amount="too_little", decided_by="system", tone="other")
    for pending, tos in (("tag:cute", ("question", "reading", None)), ("price:10", ("reading", "other", None))):
        for to in tos:
            reading, _ = reread(asked_budget("パズル"), message, {}, pending=pending, to=to, **given)
            assert budget(reading) == (None, None), (pending, to)
    # an answer about the asked amount hides them only when it is too little to the user
    message = "10ドル以下のってチープなの多いイメージだからパスで"
    for amount, to, least in (("too_little", "question", 10), ("too_little", "both", 10), ("too_little", "reading", None),
                              ("too_much", "question", None), ("other", "question", None), (None, "question", None)):
        reading, _ = reread(asked_budget("パズル"), message, {}, pending="price:10", q="no", q_words=message, money="more",
                            tone="other", decided_by="system", to=to, amount=amount)
        assert budget(reading) == (None, least), (amount, to)
    message = "金持ちに見えるんだ、へえ"
    given = dict(q="no", q_words=message, money="more", tone="other", about="q", to="question")
    for dear, least in (("no", None), ("never_said", None), ("yes", 10), ("unsaid", 10), (None, 10)):
        reading, _ = reread(asked_budget("パズル"), message, {}, pending="price:10", dear=dear, **given)
        assert budget(reading) == (None, least) and (reading.answered.answer == "no") == (least == 10), dear
        reading = complain(limited("20ドル以下のパズル", asked="price:10", max_price=20), message, pending="price:10", dear=dear, **given)
        assert budget(reading) == (20, least), dear
    # also when no wish is heard in it at all; a plain "いいえ" to a budget wants no dear games either, and is a no
    for money in ("other", None):
        for words, dear, least in ((message, "never_said", None), ("いいえ", "no", 10)):
            reading, _ = reread(asked_budget("パズル"), words, {}, pending="price:10", q="no", q_words=words, money=money, dear=dear)
            assert budget(reading) == (None, least) and [name for name, _ in checks] == ["dear"]
    # "無料のゲームがいいですか？" with a no hides nothing
    reread(asked_budget("パズル", amount=0), message, {}, pending="price:0", q="no", q_words=message, money="more", dear="never_said")
    assert checks == []
    # a dislike of cheap games is a "no" too: it counts when it says that the amount is too little
    message = "10ドルって、安かろう悪かろうだよ"
    for amount, least in (("too_little", 10), ("too_much", None), (None, None)):
        reading, _ = reread(asked_budget("パズル"), message, {}, pending="price:10", dear="no", decided_by="self", amount=amount,
                            q="no", q_words=message, money="more", tone="other", about="q", to="question")
        assert budget(reading) == (None, least), amount
    # nor is a limit asked about that the user's words ask for twice
    reading, _ = reread(asked_budget("パズル", amount=20), "15ドル以上で", {}, pending="tag:cute", min_price=15, limit="at_least",
                        amount="minimum", dear="no", decided_by="system")
    assert budget(reading) == (None, 15) and checks == []


def test_the_amounts_are_compared_as_the_state_will_get_them():
    # yen that the review gives without a currency are no raise
    message = "やっぱり1000円までしか出せない"
    for amount, currency in ((1000, None), (1000, "USD"), (1000, "JPY"), (6.5, None)):
        reading = complain(limited("20ドル以下のパズル", asked="tag:cute", max_price=20), message, pending="tag:cute", max_price=amount,
                           currency=currency, limit="at_most", tone="changes", decided_by="self", dear="no")
        assert budget(reading) == (6.67, None) and [name for name, _ in checks] == ["decided_by"], (amount, currency)


def test_a_higher_limit_in_plain_words_counts_although_dearer_games_are_too_dear():
    message = "やっぱり20ドルまでにして、それ以上は出せない"
    for amount, dear, most in (("at_most", "no", 20), ("at_most", "never_said", 10), ("can_pay", "no", 10), ("too_much", "no", 10),
                               (None, "no", 10), ("can_pay", "yes", 20)):
        for tone in ("changes", "other"):
            reading = complain(limited("10ドル以下のパズル", asked="tag:cute", max_price=10), message, pending="tag:cute", c1="drop",
                               max_price=20, limit="at_most", amount=amount, tone=tone, decided_by="self", dear=dear,
                               confirm={"c1": looks(withdraw=message)})
            assert budget(reading) == (most, None), (amount, dear)


def test_a_complaint_sets_no_amount_that_the_user_does_not_mean():
    own = limited("20ドル以下のパズル", asked="tag:cute", max_price=20)
    pressed = limited("のんびりできるパズル", button=True, asked="tag:cute", max_price=20)
    for state in (own, pressed):
        for by, most in (("self", 10), (None, 10), ("system", 20), ("other", 20)):
            reading = complain(state, APPARENTLY, pending="tag:cute", max_price=10, amount="at_most", money="less", decided_by=by)
            assert budget(reading) == (most, None), by
        for amount in ("can_pay", "at_most", "too_much"):
            reading = complain(state, "いつから60ドルも出せる人になったの私", pending="tag:cute", max_price=60, amount=amount,
                               money="less", decided_by="system")
            assert budget(reading) == (20, None), amount
    # "1万円までって言ったじゃん" is asked no more than that: the question on dear games takes it for a "never said"
    complain(own, "1万円までって言ったじゃん", pending="tag:cute", max_price=66.67, amount="at_most", decided_by="self", dear="never_said")
    assert [name for name, _ in checks] == ["decided_by"]


def test_a_limit_the_user_agreed_to_stays_when_irony_is_about_a_higher_amount():
    message = "20ドル出せる身分に見えるんだ、へえ"
    for state in (limited("のんびりできるパズル", button=True, asked="tag:cute", max_price=10),
                  limited("のんびりできるパズル", "うん、それで", asked="tag:cute", max_price=10)):
        for amount in ("too_much", "at_most", "can_pay", "other", None):
            reading = complain(state, message, pending="tag:cute", max_price=20, limit="at_most", tone="other", amount=amount,
                               money={message: "more", "うん、それで": "ok"}, decided_by="system")
            assert budget(reading) == (10, None) and reading.changes["kept_budget"], amount


def test_irony_is_no_change_of_mind_to_a_later_complaint_either():
    message = "高いのでもいいって言ったっけ"
    state = later(limited("10ドル以下のパズル", asked="tag:cute", max_price=10), turn(message, asked="tag:cute"))
    cheap = "なんで安いのばっかり出てくるの"
    for dear, most in (("never_said", 10), ("no", None), ("yes", None), (None, None)):
        reading = complain(state, cheap, pending="tag:cute", c1="drop", money="more", tone={message: "changes", cheap: "complains"},
                           dear=dear)
        assert budget(reading) == (most, None), dear


def test_an_answer_that_repeats_the_asked_amount_stays_an_answer():
    # the amount is the system's, and the user says what they think of it
    message = "10ドルはちょっと高いかなぁ"
    for to, most in (("question", 10), ("both", 10), ("reading", None), ("other", None), (None, None)):
        reading, _ = reread(asked_budget("パズル"), message, {}, pending="price:10", q="no", q_words=message, max_price=10,
                            limit="at_most", tone="other", decided_by="system", to=to)
        assert budget(reading) == (most, None) and len(addressed) == 1
        # another amount than the question's is none
        reading, _ = reread(asked_budget("パズル", amount=20), APPARENTLY, {}, pending="price:20", q="yes", q_words=APPARENTLY,
                            max_price=10, limit="at_most", tone="other", decided_by="system", to=to)
        assert budget(reading) == (None, None) and addressed == []


def test_who_decided_the_amount_is_asked_only_when_it_would_change_the_budget():
    # it is the limit that is set, or the message writes none
    reread(limited("10ドル以下のパズル", asked="tag:cute", max_price=10), "10ドルまでね", {}, pending="tag:cute", max_price=10,
           limit="at_most", decided_by="system")
    assert checks == []
    reading, _ = reread(asked_budget("パズル"), "うん", {}, pending="price:10", q="yes", q_words="うん", money="ok", decided_by="system")
    assert checks == [] and budget(reading) == (10, None)
    for message, asks in (("うん、3人で遊べるの", 0), ("うん、2番目のは10分で飽きた", 1), ("うん、10で", 1), ("うん、千円くらい", 1)):
        reread(asked_budget("パズル"), message, {}, pending="price:10", q="yes", q_words="うん", money="ok", decided_by="self")
        assert len(checks) == asks, message
    # an amount that is not about paying: the budget comes from what the rest says
    reading, _ = reread(asked_budget("パズル", amount=5), "普段は基本無料のしか触ってない", {}, pending="price:5", q="no",
                        q_words="基本無料のしか触ってない", max_price=0, limit="none", money="less", decided_by="other", about="q")
    assert checks == [] and budget(reading) == (5, None)


def test_a_limit_is_not_lifted_by_words_that_mean_the_opposite():
    message = "高いのでもいいって言ったっけ"
    given = dict(pending="tag:cute", c1="drop", money="more", about="c1", confirm={"c1": looks(withdraw=message)})
    own = limited("10ドル以下のパズル", asked="tag:cute", max_price=10)
    pressed = limited("のんびりできるパズル", button=True, asked="tag:cute", max_price=10)
    for state in (own, pressed):
        for tone in ("changes", "other"):
            for dear, most in (("never_said", 10), ("yes", None), ("unsaid", None), (None, None),
                               ("no", None if tone == "changes" else 10)):  # two hear a change of mind: "聞かなかったことにして"
                reading = complain(state, message, tone=tone, dear=dear, **given)
                assert budget(reading) == (most, None), (tone, dear)
                assert checks == [("dear", f"発言: 「{message}」")]
                assert (reading.read.dropped == ["max_price"]) == (most is None)
    # a limit that nobody asked for goes all the same
    state = limited("のんびりできるパズル", "うーん、どうだろう", asked="tag:cute", max_price=10)
    assert budget(complain(state, message, tone="changes", dear="never_said", **given)) == (None, None)
    # not asked when the message is not heard as a wish for dearer games; "10ドル" names the limit it takes back
    for money in ("less", "other"):
        complain(own, "10ドル以下っていうの、もういいや", tone="changes", dear="no", decided_by="system", **{**given, "money": money})
        assert checks == []


def test_a_limit_is_not_raised_by_the_price_of_a_game_that_is_too_dear():
    message = "60ドルか、安いもんだね（白目）"
    given = dict(pending="tag:cute", c1="drop", max_price=60, limit="at_most", tone="other",
                 confirm={"c1": looks(withdraw=message)})
    state = limited("10ドル以下のパズル", asked="tag:cute", max_price=10)
    for by, dear, most in (("self", "yes", 60), ("self", "no", 10), ("self", "never_said", 10), ("system", "yes", 10),
                           ("other", "yes", 10), (None, None, 60)):
        assert budget(complain(state, message, decided_by=by, dear=dear, **given)) == (most, None), (by, dear)
    # nor by a yes to a higher one ("20ドル出せる身分に見えるんだ")
    message = "20ドル出せる身分に見えるんだ、へえ"
    state = limited("10ドル以下のパズル", asked="price:20", max_price=10)
    for dear, most in (("yes", 20), ("no", 10)):
        reading = complain(state, message, pending="price:20", q="yes", q_words=message, max_price=20, limit="at_most", tone="other",
                           decided_by="self", dear=dear)
        assert budget(reading) == (most, None) and (reading.answered is None) == (dear == "no")


def test_irony_about_a_lower_limit_that_nobody_asked_for_takes_it_away():
    message = "ワンコインのゲームをやる資格すらないのか、私には"
    given = dict(pending="tag:cute", c1="drop", max_price=5, limit="at_least", amount="too_little", money="less",
                 decided_by="system")
    assert budget(complain(limited("パズル", "うーん", asked="tag:cute", min_price=10), message, **given)) == (None, None)
    # one that the user's own words ask for stays
    state = limited("安物じゃないパズル", asked="tag:cute", min_price=10)
    assert budget(complain(state, message, {"安物じゃないパズル": {"安いゲーム": "avoid"}}, **given)) == (None, 10)


def test_a_vague_answer_did_not_agree_to_an_amount_the_user_wonders_at():
    # the money question takes "ものによるかなあ" for an "ok"; the complaint writes the amount, and says who chose it
    message = "「ものによる」が10ドル以下に化けるの？"
    state = limited("のんびりできるパズル", "ものによるかなあ", asked="tag:cute", max_price=10)
    given = dict(pending="tag:cute", money={"ものによるかなあ": "ok", message: "other"}, amount="at_most", c1="drop")
    assert budget(complain(state, message, decided_by="system", **given)) == (None, None)
    for by in ("self", "other", None):
        assert budget(complain(state, message, decided_by=by, **given)) == (10, None)
    # the same after words that passed for a wish for cheap games, and not after an amount of the user's own
    message = "気づいたら10ドル縛りに参加させられてる"
    given = dict(pending="tag:cute", money="less", decided_by="system")
    state = later(limited("のんびりできるパズル", "うーん", asked="tag:cute", max_price=10), turn("ほどほどでいいよ"))
    said = {"ほどほどでいいよ": {"安いゲーム": "want"}}
    assert budget(complain(state, message, said, **given)) == (None, None)
    assert budget(complain(state, message, said, **{**given, "decided_by": "self"})) == (10, None)
    assert budget(complain(limited("10ドル以下のパズル", asked="tag:cute", max_price=10), message, limit="at_most", **given)) == (10, None)
    # and a button is no vague answer
    message = "10ドル以下なのに高いのばっかじゃん"
    pressed = limited("のんびりできるパズル", button=True, asked="tag:cute", max_price=10)
    assert budget(complain(pressed, message, **given)) == (10, None)
    # another amount than the limit's says nothing of it, and nobody is asked
    assert budget(complain(state, "誰が30ドルも出すの", said, **given)) == (10, None) and checks == []


def test_a_budget_that_stays_leaves_the_question_on_a_tag_to_the_message():
    # "うん。てか勝手に10ドル以下にされてて草" to "cute?" is still a yes to that
    message = "うん。てか勝手に10ドル以下にされてて草"
    reading, _ = reread(asked_budget("パズル", amount=20), message, {}, pending="tag:cute", q="want", q_words="うん", max_price=10,
                        limit="at_most", tone="other", decided_by="system")
    assert budget(reading) == (None, None) and reading.answered.answer == "yes" and "tag:cute" in reading.state.include


def test_only_a_higher_lower_limit_is_checked():
    # "5ドル以上ならいいよ" with "more than $10" shows more games, and "いいえ" to "$10 or less?" sets that limit again
    state = limited("のんびりできるパズル", button=True, asked="tag:cute", min_price=10)
    for amount, least, asked_about in ((5, 5, []), (10, 10, []), (20, 10, ["dear"])):
        message = f"{amount}ドル以上ならいいよ"
        reading = complain(state, message, pending="tag:cute", min_price=amount, limit="at_least", tone="other", amount="too_little",
                           money="more", decided_by="self", dear="never_said")
        assert (budget(reading), [name for name, _ in checks if name == "dear"]) == ((None, least), asked_about), amount


def test_a_wish_for_any_price_is_checked_like_one_for_dear_games():
    message = "金に糸目はつけないとでも？"
    for money in ("any", "more"):
        for dear, least in (("no", None), ("yes", 10)):
            reading, _ = reread(asked_budget("パズル"), message, {}, pending="price:10", q="no", q_words=message, money=money, tone="other",
                                about="q", to="question", dear=dear)
            assert budget(reading) == (None, least if money == "more" else None), (money, dear)
        reading = complain(limited("20ドル以下のパズル", asked="tag:cute", max_price=20), message, pending="tag:cute", c1="drop", money=money,
                           tone="other", dear="never_said", confirm={"c1": looks(withdraw=message)})
        assert budget(reading) == (20, None), money


def test_an_answer_that_is_none_of_the_choices_checks_nothing():
    given = dict(max_price=10, limit="at_most", tone="other", amount="at_most")
    reading, _ = reread(asked_budget("パズル", amount=20), APPARENTLY, {}, pending="tag:cute", decided_by="???", **given)
    assert budget(reading) == (10, None) and [name for name, _ in checks] == ["decided_by"]
    reading, _ = reread(asked_budget("パズル"), "金持ちに見えるんだ、へえ", {}, pending="price:10", q="no", q_words="見えるんだ", money="more",
                        tone="other", about="q", to="question", dear="???")
    assert budget(reading) == (None, 10) and [name for name, _ in checks] == ["dear"]


@pytest.mark.parametrize("message, kept", [("2Dなんて頼んだっけ？", True), ("2Dでも3Dでもいいよ", False)])
def test_words_about_the_offered_tag_leave_the_condition_it_was_offered_for(message, kept):
    """2D is offered for "3D", which is avoided by other tags (conversation_state.Cover): the review drops both."""
    from app.api.dialogue_recommend.conversation_state import Cover, Offer
    from app.api.dialogue_recommend.read_message.cover_tags import CoveredNames

    cover = Cover(id="tag:covered_0", word="3D", keys=["tag:x"])
    state = ChatState(exclude=[cover.id], covers=[cover], pending="tag:2d", turn=1,
                      offer=Offer(key="tag:2d", side="include", words="3D"),
                      recent=[turn("3Dは苦手", {"exclude": [cover.id]}, asked="tag:2d")])
    review = {"meaning": "", "mentions": [], "relation": None, "max_price": None, "min_price": None, "currency": None,
              "q": "unanswered", "q_words": "", "c0": "drop"}
    answers = lambda messages, schema: review if "meaning" in schema["properties"] \
        else {"reply": "other"} if "reply" in schema["properties"] else {}
    after = cc.ContextReader(Linker([], []), CoveredNames(NAMES, [cover]), answers).read(state, "tag:2d", message, "ja")
    assert (cover.id in after.state.exclude) is kept


# ---- a wanted condition that the user now avoids in so many words ----

@pytest.mark.parametrize("words, message, stated", [
    ("ホラー", "やっぱりホラーは避けたい", True), ("難しいの", "やっぱり難しいのは嫌だ", True), ("ホラー", "いや、ホラーはやめておく", True),
    ("ホラー", "ホラーゲームは苦手だった", True), ("ローグライク", "ローグライクはやめとく", True),
    ("ホラー", "ホラーは嫌いじゃない", False), ("ホラー", "ホラーは避けなくていい", False), ("ホラー", "ホラーじゃないと嫌だ", False),
    ("TCG", "TCGじゃなくて、トランプみたいな普通のカードゲームのことね", False), ("ホラー", "ホラー、暗いのは苦手", False),
    ("ホラー", "ホラーはなしで", False), ("手に汗握る", "気が変わった、手に汗握るようなのがいい", False), ("", "嫌だ", False)])
def test_states_dislike(words, message, stated):
    assert cc.states_dislike(words, message) is stated


@pytest.mark.parametrize("message, verdict, side", [
    ("やっぱりホラーは避けたい", "avoid", "exclude"), ("やっぱりホラーは避けたい", "drop", None), ("やっぱりホラーはなしで", "avoid", None)])
def test_a_wanted_condition_turns_round_when_the_review_and_the_words_agree(message, verdict, side):
    state = ChatState(include=["tag:horror"], turn=1, recent=[turn("ホラーがいい", {"include": ["tag:horror"]})])
    after = read(state, message, links=[link("ホラー", ["tag:horror"], "exclude", "Horror")], c0=verdict,
                 confirm={"c0": looks(withdraw=message)}).state
    assert after.include == [] and after.exclude == (["tag:horror"] if side else [])
