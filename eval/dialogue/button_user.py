import random

from app.api.dialogue_recommend.choose_question import load_catalog
from app.api.dialogue_recommend.conversation_state import attribute_kind, tag_key
from app.api.dialogue_recommend.engine import DialogueEngine
from app.api.dialogue_recommend.search_games import GAME_PLAYERS_QUERY
from app.api.schemas import AnswerInput, DialogueRequest
from utils.graph_reader import TAG_MAX_RANK, get_graph_reader

LOW_RANK_TAGS_QUERY = """
MATCH (g:Game {appid: $appid})-[ht:HAS_TAG]->(t:Tag)
WHERE ht.rank > $max_rank
RETURN t.tag_id AS tag_id
"""
POPULARITY_GROUPS = ["low", "middle", "high"]


def choose_cases(count: int, seed: int) -> list[dict]:
    reader = get_graph_reader()
    catalog = load_catalog(reader)
    players_by_appid = {row["appid"]: row["players"] for row in reader.query(GAME_PLAYERS_QUERY)}
    candidates = []
    for appid in catalog.games:
        if players_by_appid.get(appid, 0) < 1:
            continue
        openings = [key for key in catalog.keys if attribute_kind(key) == "tag" and catalog.has(appid, key)]
        if not openings:
            continue
        candidates.append((players_by_appid[appid], appid, openings))
    candidates.sort(key=lambda item: (item[0], item[1]))
    size = len(candidates) // 3
    groups = [candidates[:size], candidates[size : 2 * size], candidates[2 * size :]]
    random_generator = random.Random(seed)
    cases = []
    for group_name, group in zip(POPULARITY_GROUPS, groups):
        for players, appid, openings in random_generator.sample(group, count // 3):
            cases.append(
                {
                    "target": appid,
                    "popularity_group": group_name,
                    "players": players,
                    "opening": random_generator.choice(openings),
                }
            )
    return cases


def answer_question(catalog, appid, key, low_rank_keys):
    kind = attribute_kind(key)
    if kind == "tag":
        if catalog.has(appid, key):
            return "yes"
        if key in low_rank_keys:
            return "no_preference"
        return "no"
    if catalog.has(appid, key):
        return "yes"
    return "no"


def talk(engine: DialogueEngine, case: dict, turns: int) -> dict:
    target = case["target"]
    low_rank_keys = set()
    for row in get_graph_reader().query(LOW_RANK_TAGS_QUERY, appid=target, max_rank=TAG_MAX_RANK):
        low_rank_keys.add(tag_key(row["tag_id"]))
    request = DialogueRequest(answer=AnswerInput(key=case["opening"], answer="yes"))
    actions = [{"action": "answer", "key": case["opening"], "answer": "yes"}]
    lists = []
    for turn_number in range(1, turns + 1):
        response = engine.turn(request)
        turn = response["turn"]
        lists.append([view["appid"] for view in turn["candidates"]])
        question = turn["question"]
        if question is None or turn_number == turns:
            break
        key = question["key"]
        answer = answer_question(engine.catalog, target, key, low_rank_keys)
        actions.append({"action": "answer", "key": key, "answer": answer})
        request = DialogueRequest(state=response["state"], answer=AnswerInput(key=key, answer=answer))
    return {"lists": lists, "actions": actions}
