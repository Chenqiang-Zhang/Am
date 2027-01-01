from data.steps.translate_reviews import batches, key_of, language, needs_translation, pending, read_answer


def test_every_games_first_review_comes_first():
    rows = [{"appid": a, "game": a, "text": t} for a, t in
            [("1", "first one"), ("1", "second one"), ("1", "third one"), ("2", "other first"), ("2", "second one")]]
    assert [item["text"] for item in pending(rows, 2, set())] == ["first one", "other first", "second one"]
    assert [item["text"] for item in pending(rows, 0, {key_of("first one")})] == ["other first", "second one", "third one"]
    assert [len(batch) for batch in batches([{"text": "x" * 9000}] * 5)] == [2, 2, 1]


def test_what_needs_no_translation():
    assert needs_translation("10/10 would play again") and needs_translation("推荐")
    assert not needs_translation("とても面白いゲームでした") and not needs_translation("░█▀░░ 10/10")


def test_only_whole_answers_are_kept():
    batch = [{"key": "a", "text": "one"}, {"key": "b", "text": "two"}, {"key": "c", "text": "long " * 100},
             {"key": "d", "text": "four\nfive", "game": "G"},
             {"key": "e", "text": "six\nseven\neight", "game": "G"}]
    answer = "<<<0>>>\n一\n二行目\n\n<<<1>>>\n二\n<<<1>>>\nもう一度\n<<<2>>>\n短い\n<<<3>>> [G] 四\n五\n<<<4>>> [G]\n六\n<<<9>>>\n知らない"
    assert read_answer(answer, batch) == {"a": "一\n二行目", "d": "四\n五"}  # also beside its number; not without a line


def test_the_language_named_to_a_local_model():
    assert [language(text)[1] for text in ("This is the best game", "10/10", "Muy buen juego para jugar con amigos",
                                           "Muito bom, o jogo é para você", "Отличная игра", "추천합니다", "推荐")] == [
        "en", "en", "es", "pt", "ru", "ko", "zh"]
