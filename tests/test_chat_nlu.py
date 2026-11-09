import numpy as np

from app.api.chat_nlu import Entry, NameIndex, Parser, exact_entry, is_price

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
