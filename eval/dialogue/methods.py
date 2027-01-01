from app.api.dialogue_recommend.choose_question import load_catalog
from app.api.dialogue_recommend.engine import LIST_SIZE, RETRIEVER_MODE, DialogueEngine, build_engine, get_names
from app.api.dialogue_recommend.screen_view import game_info
from app.api.dialogue_recommend.search_games import GraphRetriever
from eval.dialogue.vector_search import VectorRetriever, document_vectors, load_corpus
from eval.graph_data import load_play_records
from eval.static.methods import rank_by_item_knn, rank_by_popularity
from utils.graph_reader import get_graph_reader
from utils.llm import EMBED_MODEL, embed, model_digest

DIALOGUE_METHODS = ["graph", "vector"]
LIST_METHODS = ["popularity", "item_knn"]


def build_dialogue_method(method: str, user: str) -> DialogueEngine:
    reader = get_graph_reader()
    if method == "vector":
        corpus = load_corpus(reader)
        vectors, info = document_vectors(corpus, embed, model_digest(EMBED_MODEL))
        print(f"vector documents={info['documents']} cached={info['cached']}", flush=True)
        retriever = VectorRetriever(corpus, vectors, embed)
    else:
        retriever = GraphRetriever(reader, tier=user == "persona" and RETRIEVER_MODE == "tier")
    if user == "persona":
        return build_engine(retriever, explain=False, select=False, log_root=None)
    return DialogueEngine(
        retriever, load_catalog(reader), get_names(), lambda appids: game_info(reader, appids), None,
        mode="hard", log_root=None,
    )


def build_list_method(method: str, turns: int):
    play_records = load_play_records(get_graph_reader())
    if method == "popularity":
        rank_games = rank_by_popularity(play_records)
    else:
        rank_games = rank_by_item_knn(play_records)

    def list_games(case: dict) -> list[list[str]]:
        player_id = None  # popularity is the same list for everyone
        if method == "item_knn":
            player_id = case["player_id"]
        ranked = rank_games(player_id, turns * LIST_SIZE, {case["target"]})
        return [ranked[start : start + LIST_SIZE] for start in range(0, len(ranked), LIST_SIZE)]

    return list_games
