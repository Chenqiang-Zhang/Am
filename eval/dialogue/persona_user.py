import json
import math
import os
import random
import statistics
from collections import defaultdict
from functools import cache

import numpy as np

from app.api.dialogue_recommend.engine import DialogueEngine, get_names
from app.api.schemas import MAX_TEXT, AnswerInput, CardAction, DialogueRequest
from eval.graph_data import MIN_PLAYERS_PER_GAME, POPULAR_GAMES, load_play_records, load_tag_ids_by_game
from utils.graph_reader import get_graph_reader
from utils.llm import DEFAULT_LLM_MODEL, complete_json

PERSONA_MODEL = os.environ.get("PERSONA_MODEL") or DEFAULT_LLM_MODEL
PERSONA_TIMEOUT = 180.0

MIN_PLAYED = 10
HISTORY_GAMES = 10
LONG_RATIO = 2.0
SHORT_RATIO = 0.5

TRAIT_TEXT = {
    "activity": [
        "あまり多くのゲームを遊ばない人です。",
        "ふつうの量のゲームを遊ぶ人です。",
        "たくさんのゲームを遊ぶ人です。",
    ],
    "diversity": [
        "特定のジャンルに偏って遊ぶ人です。",
        "遊ぶジャンルの幅はふつうです。",
        "幅広いジャンルを遊ぶ人です。",
    ],
    "conformity": [
        "あまり知られていない作品をよく遊ぶ人です。",
        "人気作と、そうでない作品を、同じくらい遊ぶ人です。",
        "みんなが遊ぶ人気作を、好んで遊ぶ人です。",
    ],
}

FIRST_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "action": {"type": "string", "enum": ["answer", "text", "card"]},
        "answer": {"type": "string", "enum": ["yes", "no", "no_preference", "none"]},
        "text": {"type": "string"},
        "game_number": {"type": "integer"},
        "card_action": {"type": "string", "enum": ["similar", "same_developer", "reject", "none"]},
    },
    "required": ["reason", "action", "answer", "text", "game_number", "card_action"],
}

INTERVIEW_SCHEMA = {
    "type": "object",
    "properties": {"rating": {"type": "integer"}, "reason": {"type": "string"}},
    "required": ["rating", "reason"],
}

ACTION_RULES = """次の 1 つの操作を選んでください。
- answer: いま出ている質問に、ボタンで答える。answer に yes / no / no_preference（どちらでもいい）のどれかを入れる。質問がないときは選べない。
- text: システムに、文章で伝える。text に、あなたの言葉で、1〜2文で簡潔に書く（好み、条件、変更したいこと）。
- card: 表示されたゲームの 1 つに、ボタンを押す。game_number に番号（1 から）、card_action に similar（これに近いもの）、same_developer（同じ開発元で）、reject（これは違う）のどれかを入れる。
選ばなかった項目には、answer は none、text は空の文字列、game_number は 0、card_action は none を入れてください。
reason には、その操作を選んだ理由を 1 文で書いてください。"""


def ask(messages, schema, max_tokens):
    return complete_json(messages, schema, model=PERSONA_MODEL, timeout=PERSONA_TIMEOUT, max_tokens=max_tokens)


@cache
def load_game_labels() -> dict[str, str]:
    reader, names = get_graph_reader(), get_names()
    game_rows = reader.query(
        "MATCH (g:Game) RETURN g.appid AS appid, "
        "[(g)-[ht:HAS_TAG]->(t:Tag) WHERE ht.rank IS NOT NULL AND ht.rank <= 3 | {rank: ht.rank, name: t.name}] AS tags"
    )
    game_label = {}
    for row in game_rows:
        top_tags = [tag["name"] for tag in sorted(row["tags"], key=lambda tag: tag["rank"])]
        name = names.game(row["appid"])["name"]
        game_label[row["appid"]] = f"{name}（タグ: {', '.join(top_tags)}）" if top_tags else name
    return game_label


def choose_cases(count: int, seed: int) -> list[dict]:
    reader = get_graph_reader()
    play_records = load_play_records(reader)
    tag_ids_by_game = load_tag_ids_by_game(reader)
    game_label = load_game_labels()

    hours_by_player = defaultdict(dict)
    hours_by_game = defaultdict(list)
    for player_id, appid, hours in play_records:
        hours_by_player[player_id][appid] = hours
        hours_by_game[appid].append(hours)
    median_hours = {appid: statistics.median(values) for appid, values in hours_by_game.items()}
    game_players = {appid: len(values) for appid, values in hours_by_game.items()}

    appids_by_popularity = sorted(game_players, key=lambda appid: (-game_players[appid], appid))
    popular_appids = set(appids_by_popularity[:POPULAR_GAMES])

    eligible = []
    target_candidates = {}
    for player_id in sorted(hours_by_player):
        played = hours_by_player[player_id]
        if len(played) < MIN_PLAYED:
            continue
        usable = [a for a in played if game_players[a] >= MIN_PLAYERS_PER_GAME]
        candidates = []
        for appid in sorted(usable):
            if played[appid] >= median_hours[appid] and appid not in popular_appids:
                candidates.append(appid)
        if not candidates:
            continue
        if len(usable) - 1 < HISTORY_GAMES // 2:
            continue
        eligible.append(player_id)
        target_candidates[player_id] = candidates

    traits = {}
    for player_id in eligible:
        played = hours_by_player[player_id]
        genre_ids = set()
        for appid in played:
            for tag_id in tag_ids_by_game.get(appid, set()):
                if tag_id.startswith("genre:"):
                    genre_ids.add(tag_id)
        popularity = statistics.mean(math.log1p(game_players[a]) for a in played)
        traits[player_id] = {"activity": len(played), "diversity": len(genre_ids), "conformity": popularity}
    cut_points = {}
    for trait_name in TRAIT_TEXT:
        values = [traits[p][trait_name] for p in eligible]
        cut_points[trait_name] = (np.percentile(values, 100 / 3), np.percentile(values, 200 / 3))

    random_generator = random.Random(seed)
    users = random_generator.sample(eligible, min(count, len(eligible)))

    cases = []
    for player_id in users:
        user_random = random.Random(f"{seed}:{player_id}")
        played = hours_by_player[player_id]
        usable = sorted(a for a in played if game_players[a] >= MIN_PLAYERS_PER_GAME)
        target = user_random.choice(target_candidates[player_id])
        pool = [a for a in usable if a != target]
        history = user_random.sample(pool, min(HISTORY_GAMES, len(pool)))
        tiers = {}
        trait_lines = []
        for trait_name in TRAIT_TEXT:
            low_cut, high_cut = cut_points[trait_name]
            value = traits[player_id][trait_name]
            tier = 0
            if value > high_cut:
                tier = 2
            elif value > low_cut:
                tier = 1
            tiers[trait_name] = tier
            trait_lines.append("- " + TRAIT_TEXT[trait_name][tier])
        history_lines = []
        for appid in history:
            ratio = played[appid] / median_hours[appid]
            band = "ふつうに遊んだ"
            if ratio >= LONG_RATIO:
                band = "とても長く遊んだ"
            elif ratio < SHORT_RATIO:
                band = "あまり遊ばなかった"
            history_lines.append(f"- {game_label[appid]}: {band}")
        persona_text = (
            "あなたは、次に遊ぶゲームを探しているユーザー本人です。以下の人物として、一人称で振る舞ってください。\n\n"
            "【あなたの特徴】\n" + "\n".join(trait_lines) + "\n\n"
            "【あなたが遊んだことのあるゲーム（遊んだ時間は、そのゲームを遊んだ人たちの中央値と比べたもの）】\n"
            + "\n".join(history_lines) + "\n\n"
            "【状況】あなたは、ゲームの推薦システムと会話して、次に遊びたいゲームを探しています。"
            "具体的な題名は、まだ決まっていません。あなたの好みに合うものを探してください。"
            "好みに合わないものは断り、好みに合うものに近いものを求めてください。日本語で話してください。"
        )
        cases.append(
            {
                "player_id": player_id,
                "target": target,
                "tiers": tiers,
                "persona": persona_text,
            }
        )
    return cases


def talk(engine: DialogueEngine, case: dict, turns: int) -> dict:
    names = engine.names
    game_label = load_game_labels()
    system_message = {"role": "system", "content": case["persona"]}
    opening_message = {
        "role": "user",
        "content": "推薦システムとの会話を始めます。探したいゲームについて、最初の一言を、1〜2文で簡潔に書いてください。",
    }
    first_text = ask([system_message, opening_message], FIRST_SCHEMA, 200).get("text", "").strip()[:MAX_TEXT]
    request = DialogueRequest(text=first_text, lang="ja")
    actions = [{"action": "text", "text": first_text}]
    lists = []
    turn_logs = []
    fallbacks = 0
    for turn_number in range(1, turns + 1):
        response = engine.turn(request)
        turn = response["turn"]
        appids = [view["appid"] for view in turn["candidates"]]
        lists.append(appids)
        question = turn["question"]
        state = response["state"]
        understood = [names.attribute(k, "ja")["label"] for k in state["include"]]
        avoided = [names.attribute(k, "ja")["label"] for k in state["exclude"]]
        turn_log = {
            "turn": turn_number,
            "user": actions[-1],
            "system_reply": turn["reply"],
            "question": question,
            "understood": understood,
            "avoided": avoided,
            "max_price": state.get("max_price"),
            "games": [game_label[appid] for appid in appids],
        }
        turn_logs.append(turn_log)
        if turn_number == turns:
            break
        lines = ["推薦システムは、次のゲームを表示しました。"]
        for number, appid in enumerate(appids, 1):
            lines.append(f"{number}. {game_label[appid]}")
        lines.append("")
        lines.append("システムが理解しているあなたの条件: " + (", ".join(understood) or "なし"))
        lines.append("システムが避けている条件: " + (", ".join(avoided) or "なし"))
        if state.get("max_price") is not None:
            lines.append(f"価格の上限: ${state['max_price']:g}")
        if question is not None:
            lines.append(f"いま出ている質問: 「{question['label']}」は好きですか（条件にしたいですか）？")
        else:
            lines.append("いま出ている質問: なし")
        lines.append("")
        lines.append("これまでのあなたの操作:")
        for item in actions:
            lines.append("- " + json.dumps(item, ensure_ascii=False))
        lines.append("")
        lines.append(ACTION_RULES)
        user_message = {"role": "user", "content": "\n".join(lines)}
        decision = ask([system_message, user_message], ACTION_SCHEMA, 300)
        action = decision.get("action")
        if action == "answer" and question is not None and decision.get("answer") in (
            "yes", "no", "no_preference"
        ):
            request = DialogueRequest(
                state=state, lang="ja",
                answer=AnswerInput(key=question["key"], answer=decision["answer"]),
            )
            actions.append({"action": "answer", "key": question["key"], "answer": decision["answer"]})
        elif action == "text" and decision.get("text", "").strip():
            text = decision["text"].strip()[:MAX_TEXT]
            request = DialogueRequest(state=state, lang="ja", text=text)
            actions.append({"action": "text", "text": text})
        elif (action == "card" and 1 <= decision.get("game_number", 0) <= len(appids)
              and decision.get("card_action") in ("similar", "same_developer", "reject")):
            card_appid = appids[decision["game_number"] - 1]
            request = DialogueRequest(
                state=state, lang="ja",
                card=CardAction(appid=card_appid, action=decision["card_action"]),
            )
            actions.append({"action": "card", "appid": card_appid, "card_action": decision["card_action"]})
        else:
            fallbacks += 1
            if question is not None:
                request = DialogueRequest(
                    state=state, lang="ja",
                    answer=AnswerInput(key=question["key"], answer="no_preference"),
                )
                actions.append({"action": "answer", "key": question["key"], "answer": "no_preference", "fallback": True})
            else:
                request = DialogueRequest(state=state, lang="ja", text="ほかのおすすめも見せてください。")
                actions.append({"action": "text", "text": "ほかのおすすめも見せてください。", "fallback": True})

    lines = ["推薦システムとの会話が終わりました。最後に表示されたゲームは、次のとおりです。"]
    for number, appid in enumerate(lists[-1], 1):
        lines.append(f"{number}. {game_label[appid]}")
    lines.append("")
    lines.append("あなたの操作の経過:")
    for item in actions:
        lines.append("- " + json.dumps(item, ensure_ascii=False))
    lines.append("")
    lines.append("推薦システムに満足していますか。1〜10 で評価し、理由を 1〜2 文で簡潔に説明してください。")
    user_message = {"role": "user", "content": "\n".join(lines)}
    interview = ask([system_message, user_message], INTERVIEW_SCHEMA, 300)
    return {"lists": lists, "turn_logs": turn_logs, "actions": actions, "fallbacks": fallbacks, "interview": interview}
