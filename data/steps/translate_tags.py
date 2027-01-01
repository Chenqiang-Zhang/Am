"""Japanese names of the tag groups, translated once by a local model and kept in tag_names_ja.json.

The dialogue screen shows them (Tag.name_ja in the graph, which the load step sets). The file is written once and committed; rerunning it only
fills groups it lacks.

    python -m data.steps.translate_tags
"""

import json
import re

from utils import settings
from utils.graph_reader import GraphReader, get_graph_reader
from utils.llm import complete_text

TAG_NAMES_PATH = settings.ROOT / "data" / "resources" / "tag_names_ja.json"
MODEL = "translategemma:12b-it-q4_K_M"
PROMPT = ("You are a professional English (en) to Japanese (ja) translator. Translate this Steam game tag into the "
          "short Japanese term Japanese gamers use. Produce only the Japanese translation.\n\n{name}")
KIND_ORDER = ("usertag", "genre", "feature")
# Hand fixes of the question tags where the model's term was wrong, the
# same as another tag's, or not what a player would write.
OVERRIDES = {
    "tag:rpg": "RPG", "tag:online_co_op": "オンライン協力プレイ", "tag:singleplayer": "シングルプレイ",
    "tag:single_player": "シングルプレイ",
    "tag:platformer": "プラットフォーマー", "tag:fps": "FPS", "tag:shooter": "シューター",
    "tag:2d": "2D", "tag:historical": "歴史もの", "tag:rogue_lite": "ローグライト", "tag:nudity": "ヌード表現",
    "tag:free_to_play": "基本無料", "tag:funny": "笑える", "tag:isometric": "アイソメトリック視点",
    "tag:great_soundtrack": "BGMが良い", "tag:female_protagonist": "女性主人公",
    "tag:4_player_local": "ローカル4人プレイ", "tag:dark": "ダークな雰囲気", "tag:management": "経営",
    "tag:indie": "インディー", "tag:retro": "レトロ", "tag:vr": "VR",
}


def english_names(reader: GraphReader) -> dict[str, str]:
    """Tag group key -> one English name, the user tag's when there is one."""
    names: dict[str, dict[str, str]] = {}
    for row in reader.query("MATCH (t:Tag) RETURN t.tag_id AS tag_id, t.name AS name"):
        kind, value = row["tag_id"].split(":", 1)
        names.setdefault("tag:" + value, {})[kind] = row["name"].replace("&amp;", "&")
    return {key: next(by_kind[k] for k in KIND_ORDER if k in by_kind) for key, by_kind in sorted(names.items())}


def translate(name: str) -> str:
    text, _ = complete_text([{"role": "user", "content": PROMPT.format(name=name)}], MODEL, timeout=300)
    text = text.splitlines()[0].strip()
    return re.sub(r"\s*[(（].*?[)）]\s*", "", text).strip() or text  # drop a parenthesised gloss


def main() -> None:
    done = json.loads(TAG_NAMES_PATH.read_text()) if TAG_NAMES_PATH.exists() else {}
    names = english_names(get_graph_reader())
    for i, (key, english) in enumerate(names.items(), 1):
        if key not in done:
            done[key] = {"en": english, "ja": translate(english)}
        if key in OVERRIDES:
            done[key]["ja"] = OVERRIDES[key]
        if i % 50 == 0:
            print(f"{i}/{len(names)}", flush=True)
    TAG_NAMES_PATH.write_text(json.dumps(dict(sorted(done.items())), ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {TAG_NAMES_PATH}: {len(done)} groups, model {MODEL}")


if __name__ == "__main__":
    main()
