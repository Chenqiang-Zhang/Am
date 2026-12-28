import numpy as np
import pytest

from app.api.chat_nlu import (Entry, Mention, NameIndex, Parser, exact_entry, is_price, join_number_words,
                              number_words, numbers_fit, tag_fits)

WORDS = ["puzzle", "horror", "portal 2", "valve", "cat", "パズル", "ホラー", "ポータル2", "バルブ", "猫"]


def embed(texts):
    """Each text points along the axis of the first known word in it; Japanese and English words share an axis."""
    vectors = np.zeros((len(texts), 5), dtype=np.float32)
    for row, text in enumerate(texts):
        for i, word in enumerate(WORDS):
            if word in text.lower():
                vectors[row, i % 5] = 1.0
                break
        else:
            vectors[row, 4] = 0.1
    return vectors


def index(entries):
    vectors = embed([e.name for e in entries])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return NameIndex(entries, vectors / np.where(norms == 0, 1, norms))


INDEXES = {
    "tag": index([Entry("tag:puzzle", "Puzzle"), Entry("tag:horror", "Horror"), Entry("tag:sci_fi", "Sci-fi")]),
    "game": index([Entry("620", "Portal 2", "22455 players"), Entry("400", "Portal", "9000 players")]),
    "studio": index([Entry("studio:valve", "Valve", "21 games")]),
}


def scripted(extraction, links):
    calls = []

    def complete(messages, schema):
        calls.append(schema)
        return extraction if len(calls) == 1 else links

    return complete, calls


def test_a_parse_turns_mentions_into_ids_and_asks_back_about_the_rest():
    extraction = {"mentions": [
        {"text": "パズル", "kind": "tag", "polarity": "include", "english": "Puzzle"},
        {"text": "ホラー", "kind": "tag", "polarity": "exclude", "english": "Horror"},
        {"text": "ポータル2", "kind": "game", "polarity": "include", "english": "Portal 2"},
        {"text": "猫", "kind": "tag", "polarity": "include", "english": "Cat"},
        {"text": "日本語対応", "kind": "other", "polarity": "include", "english": ""},
        {"text": "1500円以下", "kind": "other", "polarity": "include", "english": ""},
    ], "relation": "same_developer", "max_price": 1500, "currency": "JPY"}
    complete, calls = scripted(extraction, {"m0": [0], "m1": [0], "m2": [0], "m3": []})
    parse = Parser(INDEXES, complete, embed).parse("…")
    assert parse.include == ["tag:puzzle"]
    assert parse.exclude == ["tag:horror"]
    assert parse.anchors == ["620"] and parse.relation == "same_developer"
    assert parse.max_price == 10.0
    assert parse.unmatched == ["日本語対応", "猫"]  # the price words are not asked about
    assert len(calls) == 2
    assert calls[1]["required"] == ["m0", "m1", "m2", "m3"]


def test_the_llm_cannot_pick_outside_the_candidates():
    extraction = {"mentions": [{"text": "パズル", "kind": "tag", "polarity": "include", "english": "puzzle games"}]}
    complete, _ = scripted(extraction, {"m0": [99, -1, "0"], "m7": [0]})
    parse = Parser(INDEXES, complete, embed).parse("…")
    assert parse.include == [] and parse.unmatched == ["パズル"]


def test_an_exact_name_is_used_when_the_llm_picks_none():
    extraction = {"mentions": [{"text": "SF", "kind": "tag", "polarity": "exclude", "english": "Sci-fi"}]}
    complete, _ = scripted(extraction, {"m0": []})
    assert Parser(INDEXES, complete, embed).parse("…").exclude == ["tag:sci_fi"]
    assert exact_entry([Entry("tag:co_op", "Co-op / Co-op")], "co op").id == "tag:co_op"


def test_no_linking_call_without_linkable_mentions_and_no_relation_without_anchors():
    extraction = {"mentions": [{"text": "猫", "kind": "other", "polarity": "include", "english": ""}],
                  "relation": "similar", "max_price": 0, "currency": "USD"}
    complete, calls = scripted(extraction, {})
    parse = Parser(INDEXES, complete, embed).parse("…")
    assert len(calls) == 1
    assert parse.relation is None and parse.max_price == 0 and parse.unmatched == ["猫"]


def test_a_broken_extraction_still_parses():
    complete, _ = scripted({"mentions": [{"text": "x"}, "junk"], "relation": "friends"}, {})
    parse = Parser(INDEXES, complete, embed).parse("…")
    assert parse.include == [] and parse.anchors == []


def test_price_words():
    assert is_price("3000円以下") and is_price("無料で") and is_price("$5")
    assert not is_price("PS4でも遊べる") and not is_price("2D")
    assert not is_price("基本無料") and not is_price("無料プレイ") and is_price("基本無料で、無料のやつ")


def test_free_to_play_is_not_a_budget():
    extraction = {"mentions": [{"text": "基本無料", "kind": "tag", "polarity": "include", "english": "Free to Play"}],
                  "max_price": 0, "currency": "USD"}
    complete, _ = scripted(extraction, {"m0": []})
    assert Parser(INDEXES, complete, embed).parse("基本無料のパズル").max_price is None
    complete, _ = scripted({**extraction, "mentions": []}, {})
    assert Parser(INDEXES, complete, embed).parse("無料のパズル").max_price == 0


def test_parse_is_the_extraction_then_link_mentions_which_also_says_what_each_mention_was_linked_to():
    extraction = {"mentions": [
        {"text": "パズル", "kind": "tag", "polarity": "include", "english": "Puzzle"},
        {"text": "ホラー", "kind": "tag", "polarity": "exclude", "english": "Horror"},
        {"text": "ポータル2", "kind": "game", "polarity": "include", "english": "Portal 2"},
        {"text": "猫", "kind": "tag", "polarity": "include", "english": "Cat"},
        {"text": "日本語対応", "kind": "other", "polarity": "include", "english": ""},
        {"text": "1500円以下", "kind": "other", "polarity": "include", "english": ""}]}
    links = {"m0": [0], "m1": [0], "m2": [0], "m3": []}
    complete, _ = scripted(extraction, links)
    parser = Parser(INDEXES, complete, embed)
    linked = parser.link_mentions("…", parser.extract("…").mentions)
    assert (linked["include"], linked["exclude"], linked["anchors"]) == (["tag:puzzle"], ["tag:horror"], ["620"])
    assert linked["unmatched"] == ["日本語対応", "猫"] and linked["others"] == ["日本語対応"]
    assert linked["links"] == [
        {"text": "パズル", "english": "Puzzle", "polarity": "include", "ids": ["tag:puzzle"]},
        {"text": "ホラー", "english": "Horror", "polarity": "exclude", "ids": ["tag:horror"]},
        {"text": "ポータル2", "english": "Portal 2", "polarity": "include", "ids": ["620"]},
        {"text": "猫", "english": "Cat", "polarity": "include", "ids": []}]
    complete, _ = scripted(extraction, links)
    parse = Parser(INDEXES, complete, embed).parse("…")
    assert (parse.include, parse.exclude, parse.anchors, parse.unmatched) == \
        (linked["include"], linked["exclude"], linked["anchors"], linked["unmatched"])


def test_link_mentions_without_linkable_mentions_makes_no_call():
    def complete(messages, schema):
        raise AssertionError("no LLM call")

    wish = Mention(text="日本語対応", kind="other", polarity="include", english="")
    assert Parser(INDEXES, complete, embed).link_mentions("日本語対応のやつ", [wish, wish]) == {
        "include": [], "exclude": [], "anchors": [], "unmatched": ["日本語対応"], "links": [], "others": ["日本語対応"]}


def test_ollama_complete_passes_its_timeout_and_keeps_each_calls_timings(monkeypatch):
    import json

    from app.api import chat_nlu

    seen = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def read(self):
            return json.dumps({"message": {"content": '{"a": 1}'}, "prompt_eval_count": 12, "eval_count": 3,
                               "prompt_eval_duration": 7, "eval_duration": 5, "load_duration": 1}).encode()

    def urlopen(request, timeout):
        seen.append((json.loads(request.data), timeout))
        return Response()

    monkeypatch.setattr(chat_nlu, "_open", urlopen)
    timings = []
    messages = [{"role": "user", "content": "x"}]
    assert chat_nlu.ollama_complete(messages, {"type": "object"}, model="m", timeout=60, timings=timings) == {"a": 1}
    body, timeout = seen[0]
    assert timeout == 60 and body["model"] == "m" and body["format"] == {"type": "object"}
    assert body["think"] is False and body["options"] == {"temperature": 0, "seed": 0}
    assert len(timings) == 1 and timings[0]["model"] == "m" and timings[0]["seconds"] >= 0
    assert {key: timings[0][key] for key in chat_nlu.OLLAMA_TIMINGS} == {
        "prompt_eval_count": 12, "prompt_eval_duration": 7, "eval_count": 3, "eval_duration": 5, "load_duration": 1}
    assert chat_nlu.ollama_complete(messages, {"type": "object"}) == {"a": 1}
    assert seen[1][1] == 600 and len(timings) == 1  # the first message's parser waits as before
    chat_nlu.ollama_complete(messages, {"type": "object"}, max_tokens=512)
    assert seen[2][0]["options"] == {"temperature": 0, "seed": 0, "num_predict": 512}


def test_a_connection_that_hangs_is_tried_again(monkeypatch):
    from app.api import chat_nlu

    waits, held = [], []

    class Socket:
        def settimeout(self, seconds):
            held.append(seconds)

    def connect(hangs):
        def create(address, timeout, source_address, all_errors):
            waits.append(timeout)
            if len(waits) <= hangs:  # and the IPv6 address cannot be reached at all
                raise ExceptionGroup("", [TimeoutError(), OSError(101, "Network is unreachable")])
            return Socket()
        waits.clear()
        monkeypatch.setattr(chat_nlu.socket, "create_connection", create)
        return chat_nlu._connect(("host", 1), 60)

    connect(2)
    assert waits == [1, 1, 2] and held == [60]  # the answer itself may take as long as before
    with pytest.raises(TimeoutError):
        connect(99)
    assert len(waits) == len(chat_nlu.CONNECT_WAITS)

    def refused(*_, **__):
        waits.append(0)
        raise ExceptionGroup("", [ConnectionRefusedError()])
    waits.clear()
    monkeypatch.setattr(chat_nlu.socket, "create_connection", refused)
    with pytest.raises(OSError):  # Ollama is not running: said at once
        chat_nlu.ollama_complete([], {}, base_url="http://127.0.0.1:9")
    assert len(waits) == 1


# ---- number words in tag links ----

# the graph's tags whose names have a digit, and some without
DIGIT_TAGS = ["Mods (require HL2)", "1980s", "1990's", "2.5D", "2D", "2D Fighter", "360 Video", "3D Platformer",
              "3D Vision", "4 Player Local", "4X", "6DOF", "Match 3", "Warhammer 40K"]
OTHER_TAGS = ["Action", "Platformer", "Strategy", "Retro", "World War II", "Third Person", "Local Co-Op / Local Co-op"]


def flat(texts):
    """Every text the same vector: all names are equally near, so the candidates are the index's first entries."""
    return np.ones((len(texts), 3), dtype=np.float32)


def flat_index(entries):
    return NameIndex(entries, flat(entries) / np.sqrt(3))


NUMBER_INDEXES = {  # up to 8 tags, so that every tag is a candidate of every tag mention
    "tag": flat_index([Entry("tag:2d", "2D"), Entry("tag:2_5d", "2.5D"), Entry("tag:3d_platformer", "3D Platformer"),
                       Entry("tag:3d_vision", "3D Vision"), Entry("tag:4x", "4X"), Entry("tag:match_3", "Match 3"),
                       Entry("tag:platformer", "Platformer"), Entry("tag:horror", "Horror")]),
    "game": flat_index([Entry("550", "Left 4 Dead 2", "9000 players"), Entry("500", "Left 4 Dead", "5000 players")]),
    "studio": flat_index([Entry("studio:11_bit_studios", "11 bit studios", "5 games"),
                          Entry("studio:valve", "Valve", "21 games")]),
}


def recorded(extraction, links):
    """As scripted, keeping each call's user message and schema."""
    calls = []

    def complete(messages, schema):
        calls.append((messages[-1]["content"], schema))
        return extraction if len(calls) == 1 else links

    return complete, calls


def tag(text, english, polarity="include"):
    return {"text": text, "kind": "tag", "polarity": polarity, "english": english}


def test_number_words_of_the_graphs_tags():
    assert [sorted(number_words(name)) for name in DIGIT_TAGS] == [
        ["hl2"], ["1980s"], ["1990s"], ["2.5d"], ["2d"], ["2d"], ["360"], ["3d"], ["3d"], ["4"], ["4x"], ["6dof"],
        ["3"], ["40k"]]
    assert not any(number_words(name) for name in OTHER_TAGS)


def test_number_words_of_renderings():
    assert number_words("1990's") == number_words("1990s") == number_words("90s") == {"1990s"}
    assert number_words("80s") == {"1980s"}
    assert number_words("2.5D games") == {"2.5d"}
    assert number_words("3D") == number_words("3-D") == number_words("３Ｄ") == number_words("3Dゲーム") == {"3d"}
    assert number_words("8-bit") == number_words("8bit") == {"8bit"}
    assert number_words("Warhammer 40,000") == number_words("Warhammer 40K") == {"40k"}
    assert number_words("Match-3 Puzzle") == {"3"}
    assert not number_words("3rd person") and not number_words("Puzzle")  # an ordinal is spelled out in tag names


def test_a_dimension_word_fits_only_tags_with_the_same():
    fits = {  # rendering -> the tags above it fits
        "3D": [], "3D games": [], "3Dゲーム": [], "3D action": [], "3-D": [],
        "2D": ["2D"], "2D graphics": ["2D"], "2D pixel art": ["2D"], "2.5D": ["2.5D"], "3D Vision": ["3D Vision"],
        "3D Platformer": ["3D Platformer"], "3D platforming games": ["3D Platformer"],
        "2D fighting game": ["2D", "2D Fighter"],
    }
    for rendering, names in fits.items():
        assert [name for name in DIGIT_TAGS + OTHER_TAGS if numbers_fit(rendering, name)] == names, rendering


def test_another_number_fits_the_tags_without_a_different_one():
    fits = {  # rendering -> the tags with a digit it fits (it fits those without one too)
        "4X": ["4 Player Local", "4X"], "4X strategy": ["4 Player Local", "4X"], "4 players": ["4 Player Local", "4X"],
        "4v": ["4 Player Local", "4X"],  # qwen2.5:7b's rendering of "4人" (E2 mix-01)
        "1990s": ["1990's"], "90s": ["1990's"], "80s": ["1980s"], "1980s retro": ["1980s"], "6DOF": ["6DOF"],
        "Match-3 Puzzle": ["Match 3"], "3": ["Match 3"], "40K": ["Warhammer 40K"],
        "Warhammer 40,000": ["Warhammer 40K"],
        "360-degree video": ["360 Video"], "VR 360": ["360 Video"], "HL2 mods": ["Mods (require HL2)"],
        "Half-Life 2 mods": ["Mods (require HL2)"], "8-bit": [],
    }
    for rendering, names in fits.items():
        assert [name for name in DIGIT_TAGS if numbers_fit(rendering, name)] == names, rendering
        assert all(numbers_fit(rendering, name) for name in OTHER_TAGS), rendering  # "8-bit" may be "Retro"
    assert all(numbers_fit("Action", name) for name in DIGIT_TAGS + OTHER_TAGS)  # no number word, no guard


def test_a_dimension_the_rendering_lost_still_guards_the_link():
    lost = Mention(**tag("3D酔い", "Motion Sickness", "exclude"))  # no tag about it: the LLM picks "2D"
    assert not tag_fits(lost, Entry("tag:2d", "2D")) and not tag_fits(lost, Entry("tag:3d_vision", "3D Vision"))
    assert tag_fits(lost, Entry("tag:first_person", "First-Person"))  # no dimension, nothing to contradict
    assert tag_fits(Mention(**tag("ドット絵", "2D pixel art")), Entry("tag:2d", "2D"))
    complete, _ = recorded({"mentions": [tag("3D酔い", "Motion Sickness", "exclude")]}, {"m0": [0]})
    parse = Parser(NUMBER_INDEXES, complete, flat).parse("3D酔いがひどいから")
    assert parse.exclude == []


def test_a_number_word_no_tag_fits_is_asked_back_about():
    complete, calls = recorded({"mentions": [tag("3Dゲーム", "3D", "exclude")]}, {"m0": [0]})  # the LLM picks "2D"
    parse = Parser(NUMBER_INDEXES, complete, flat).parse("3Dゲームはどうも苦手でね")
    assert parse.include == [] and parse.exclude == [] and parse.unmatched == ["3Dゲーム"]
    assert "言葉 0: 「3Dゲーム」（tag、英語: 3D）\n  0: 2D\n" in calls[1][0]


def test_the_link_prompt_is_the_one_without_the_guard():
    # the guard drops a pick after the call: a shorter list of candidates in the prompt changed the LLM's picks for
    # the other mentions ("2Dの横スクロールアクション" lost Side Scroller)
    complete, calls = recorded({"mentions": [tag("2D", "2D"), tag("ホラー", "Horror"), tag("3D", "3D", "exclude")]},
                               {"m0": [0], "m1": [0], "m2": [0]})
    parse = Parser(NUMBER_INDEXES, complete, flat).parse("2Dのホラーで、3Dは嫌")
    assert parse.include == ["tag:2d", "tag:horror"] and parse.exclude == [] and parse.unmatched == ["3D"]
    assert calls[1][0].count("\n  ") == 3 * 8 and calls[1][1]["required"] == ["m0", "m1", "m2"]  # every candidate


class Unguarded(Parser):
    """Every tag a candidate of every mention, as if candidates() had not dropped any."""

    def candidates(self, mentions):
        entries = NUMBER_INDEXES["tag"].entries
        return [list(entries) for _ in mentions], [{e.id: 1.0 for e in entries} for _ in mentions]


def test_the_final_choice_is_guarded_too():
    complete, _ = recorded({"mentions": [tag("3Dゲーム", "3D", "exclude")]}, {"m0": [0]})  # the LLM picks "2D"
    assert Unguarded(NUMBER_INDEXES, complete, flat).parse("…").exclude == []
    complete, _ = recorded({"mentions": [tag("25D", "25D")]}, {"m0": []})  # letter for letter "2.5D", but not 2.5
    parse = Unguarded(NUMBER_INDEXES, complete, flat).parse("…")
    assert parse.include == [] and parse.unmatched == ["25D"]


def test_a_number_word_joins_the_next_mention_when_together_they_name_a_tag():
    complete, calls = recorded({"mentions": [tag("3D", "3D"), tag("プラットフォーマー", "Platformer")]}, {"m0": []})
    parse = Parser(NUMBER_INDEXES, complete, flat).parse("3Dのプラットフォーマー")
    assert parse.include == ["tag:3d_platformer"] and parse.unmatched == []
    assert "言葉 0: 「3Dのプラットフォーマー」（tag、英語: 3D Platformer）\n  0: 3D Platformer" in calls[1][0]
    assert calls[1][1]["required"] == ["m0"]

    tags = NUMBER_INDEXES["tag"].entries
    three_d, platformer = Mention(**tag("3D", "3D")), Mention(**tag("プラットフォーマー", "Platformer"))
    assert join_number_words("3Dのプラットフォーマー", [platformer, three_d], tags) == [
        Mention(**tag("3Dのプラットフォーマー", "3D Platformer"))]
    assert join_number_words("マッチ3", [Mention(**tag("マッチ", "Match")), Mention(**tag("3", "3"))], tags) == [
        Mention(**tag("マッチ3", "Match 3"))]
    kept = [("3Dは嫌、プラットフォーマーがいい", [Mention(**tag("3D", "3D", "exclude")), platformer]),  # not next
            ("プラットフォーマーの3D", [platformer, three_d]),  # "Platformer 3D" is no tag
            ("2Dのホラー", [Mention(**tag("2D", "2D")), Mention(**tag("ホラー", "Horror"))]),  # nor "2D Horror"
            ("協力プラットフォーマー", [Mention(**tag("協力", "Co-op")), platformer])]  # no number word
    for text, mentions in kept:
        assert join_number_words(text, mentions, tags) == mentions, text


def test_games_and_studios_with_digits_are_not_guarded():
    extraction = {"mentions": [
        {"text": "Left 4 Dead 2", "kind": "game", "polarity": "include", "english": "Left 4 Dead 2"},
        {"text": "11 bit studios", "kind": "studio", "polarity": "include", "english": "11 bit studios"}]}
    complete, calls = recorded(extraction, {"m0": [], "m1": []})
    parse = Parser(NUMBER_INDEXES, complete, flat).parse("…")
    assert parse.anchors == ["550"] and parse.include == ["studio:11_bit_studios"]
    assert calls[1][0].count("\n  ") == 2 + 2  # both games and both studios were offered
