# Steam ナレッジグラフ検索・推薦システム

**日本語** | [中文](README.zh-CN.md)

## 1. ディレクトリ構成

```text
.
├── README.md, README.zh-CN.md
├── .env.example           環境変数の一覧（.env にコピーして使う）
├── docker-compose.yml     Neo4j、ローカル LLM（Ollama）、Python の実行、API、画面
├── Dockerfile             Python の実行用イメージ
├── docker-compose.gpu.yml ローカル LLM に GPU を割り当てる設定
├── requirements.txt
├── utils/                 app・data・eval のどれからも使う部品
│   ├── settings.py        環境変数の読み込み
│   ├── llm.py             LLM と埋め込みの呼び出し（2節）
│   └── graph_reader.py    Neo4j への接続と問い合わせ
├── data/                  グラフの構築（5節）
│   ├── build.py           実行の入口
│   ├── steps/             手順ごとの処理
│   │   ├── download.py    UCSD のファイルのダウンロード
│   │   ├── collect.py     ゲーム・プレイヤー・レビューを取り出す
│   │   ├── extract_aspects.py     観点の抽出（LLM）
│   │   ├── translate_reviews.py   レビューの和訳
│   │   ├── translate_tags.py      タグの和訳
│   │   └── load.py        Neo4j への保存（和訳も入れる）
│   ├── resources/         手順が読む固定のファイル（抽出の例、タグの日本語名）
│   ├── node_ids.py        ノードの ID の作り方
│   ├── data_files.py      データのファイルの置き場所と読み書き
│   └── files/             データの本体（git の対象外）
├── app/
│   ├── api/               FastAPI のバックエンド
│   │   ├── main.py        エンドポイント
│   │   ├── schemas.py     リクエスト・レスポンスの型
│   │   ├── steam_urls.py  画像・ストアの URL
│   │   ├── graph_queries.py   推薦で使う Cypher
│   │   ├── static_recommend/      静的なおすすめ（7節）
│   │   │   ├── engine.py          全体の流れ
│   │   │   ├── read_player.py     プレイヤーの情報を読む
│   │   │   ├── choose_path.py     経路を選ぶ（LLM）
│   │   │   ├── search_games.py    経路に沿って探す
│   │   │   ├── explain_games.py   理由の文
│   │   │   └── screen_view.py     画面に渡す形への変換
│   │   └── dialogue_recommend/    対話のおすすめ（6節）
│   │       ├── engine.py          1 ターンの流れ
│   │       ├── conversation_state.py  対話の状態（条件、履歴）
│   │       ├── read_message/      発言を読む（LLM）
│   │       │   ├── first_message.py       最初の発言
│   │       │   ├── next_message.py        2 回目からの発言
│   │       │   ├── check_tag_meaning.py   選んだタグの意味の確認
│   │       │   └── offer_tag.py, cover_tags.py   タグのない言葉の扱い
│   │       ├── search_games.py    条件に合うゲームを探す
│   │       ├── choose_question.py 次に聞く質問を選ぶ
│   │       ├── choose_top_games.py    先頭に出すゲームを選ぶ（LLM）
│   │       ├── explain_games.py   返事と理由の文（LLM）
│   │       └── screen_view.py     画面に渡す形への変換
│   └── web/               React + Vite + TypeScript の UI
│       ├── index.html, package.json, tsconfig.json, vite.config.ts
│       └── src/
│           ├── main.tsx, App.tsx, i18n.tsx, index.css
│           ├── api/client.ts      API 呼び出し（fetch はここだけ）
│           ├── types/             API の型（recommend.ts、dialogue.ts、card.ts）
│           ├── pages/             DialoguePage.tsx（対話）、RecommendPage.tsx（おすすめ）
│           └── components/        吹き出し、カード、条件の一覧、レビューなど（CSS Modules）
├── eval/                  オフライン評価（8節）
│   ├── graph_data.py      グラフから評価用のデータを読む
│   ├── static/            静的なおすすめ: run.py（実行）、methods.py（比べる手法）、metrics.py（指標）
│   ├── dialogue/          対話: run.py（実行）、methods.py（比べる手法）、metrics.py（指標）、
│   │                      button_user.py・persona_user.py（模擬ユーザ）、vector_search.py（比較用のベクトル検索）
│   └── results/           評価の結果
└── tests/                 テスト（pytest）
```

## 2. 起動

### 起動

```bash
cp .env.example .env        # パスワード（8 文字以上）、PLAYER_ID_SALT、LOCAL_UID / LOCAL_GID（`id -u` と `id -g` の値）を入れる
docker compose up -d                                    # Neo4j、Ollama、API、画面をすべて起動する
docker compose exec ollama ollama pull qwen3.5:9b       # モデルの取得（初回のみ）
docker compose exec ollama ollama pull qwen2.5:7b-instruct
docker compose exec ollama ollama pull bge-m3
docker compose run --rm build-graph        # グラフの構築（初回のみ。すでにグラフがあれば不要）
docker compose restart api                              # 構築したグラフを API に読み直させる
```

2 回目からは `docker compose up -d` だけでよい。画面は http://localhost:5173 。止めるときは `docker compose down`（グラフとモデルは残る。`-v` を付けると消える）。

GPU で Ollama を動かすとき:

```bash
OLLAMA_GPU_DEVICE=<GPU の UUID> docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

| サービス | 役割 |
|---|---|
| `neo4j` | グラフの DB |
| `ollama` | LLM と埋め込みのモデルを動かす |
| `api` | 推薦を計算する FastAPI のサーバ。Neo4j の準備ができてから起動する |
| `web` | 画面 |
| `build-graph` | グラフの構築 |
| `translate` | レビューの和訳（ローカルの LLM） |
| `eval-static` | 静的なおすすめの評価 |
| `eval-dialogue` | 対話の評価 |

`build-graph` から下は、`docker compose run --rm <サービス名>` で実行したときだけ動く。テストなど、ほかの Python のコマンドは、`docker compose run --rm --entrypoint python build-graph -m pytest` のように実行する。

Neo4j と Ollama は、ポートを公開しない。compose のネットワークの中から、サービス名（`neo4j`、`ollama`）で接続する。中身を見るには、`docker compose exec neo4j cypher-shell -u neo4j -p <パスワード>`。Aura などを使う場合は、`.env` の `NEO4J_URI` を書き換える。

### ローカル LLM

LLM は、すべてローカルで動かす（レビューの和訳だけは、`claude` コマンドも選べる）。呼び出しは `utils/llm.py` にまとめてあり、文章の生成は OpenAI 互換の API（`/v1/chat/completions`）で、出力の形を JSON スキーマで決めて呼ぶ。

| 用途 | モデル（既定） |
|---|---|
| 対話、静的なおすすめ | `qwen3.5:9b` |
| グラフの構築（観点の抽出） | `qwen2.5:7b-instruct` |
| 埋め込み（タグの検索） | `bge-m3` |

設定は `.env` に書く。compose が `.env` を読み、Python のコンテナに渡す。コードは既定値を持たないので、`.env.example` にある変数は消さない。

| 変数 | 内容 |
|---|---|
| `LLM_BASE_URL` | 文章を生成するサーバの URL（`/v1` は付けない）。compose の Ollama は `http://ollama:11434`、Mac で直接動かす Ollama は `http://host.docker.internal:11434` |
| `DEFAULT_LLM_MODEL` | 用途ごとの指定がないときに使うモデル |
| `BUILD_LLM_MODEL` | グラフの構築に使うモデル（`DEFAULT_LLM_MODEL` の影響を受けない） |
| `LOCAL_TRANSLATE_MODEL` | `translate` サービスでレビューを和訳するモデル |
| `EMBED_BASE_URL`, `EMBED_MODEL` | 埋め込みのサーバ（Ollama）の URL とモデル |
| `NLU_MODEL` | 対話の最初の発言の読み取り |
| `DIALOGUE_CONTEXT_MODEL` | 対話の 2 回目からの発言の読み取り、提案、先頭に出すゲームの選択 |
| `DIALOGUE_EXPLAIN_MODEL` | 対話の返事と理由 |
| `STATIC_PATH_MODEL` | 静的なおすすめの経路の選択（7.6） |
| `PERSONA_MODEL` | 評価のペルソナ（8.3） |

`NLU_MODEL` から下は、用途ごとにモデルを変えるときだけ書く。

`qwen3.5:9b` は新しめの Ollama が必要で、動作を確かめたのは Mac の 0.40.25。`0.11.11` と `0.17.5` では取得できない。一方、NVIDIA ドライバが 550 未満だと、新しい Ollama は GPU を使えず、CPU で動く。ドライバ 535 では、`0.11.11` は GPU で動くが、`qwen3.5:9b` を GPU で動かせる版は確認できていない。版は `.env` の `OLLAMA_VERSION` で指定する。

### グラフの構築

構築し直すと、`data/files/graph/` のファイルは作り直される。

```bash
docker compose run --rm build-graph                     # ダウンロード → 取得 → 観点の抽出 → Neo4j に保存
docker compose run --rm build-graph --games 100         # 所有者の多い順に 100 本だけで作る（既定は全部）
docker compose run --rm build-graph --steps load        # 手順を指定（download / collect / aspects / load）
docker compose run --rm build-graph --steps aspects --workers 8   # 観点の抽出を並列で行う
```

保存先は `.env` の `NEO4J_*`。取得した結果は `data/files/` に保存され、途中から再開できる。

レビューの和訳は、必要なときだけ行う。訳した後に `load` を実行すると、`Review.text_ja` に入り、画面に出る。

```bash
python3 -m data.steps.translate_reviews --top 3   # claude で、各ゲームの上位 3 件を訳す（ホストで実行。モデルは --model で変えられる）
docker compose run --rm translate --top 3         # ローカルの LLM で訳す（モデルは `.env` の `LOCAL_TRANSLATE_MODEL`）
docker compose run --rm build-graph --steps load
```

### 画面

UI の dev サーバは `/api/*` を、API のコンテナ（`http://api:8000`）にプロキシする（`vite.config.ts` の `API_PROXY_TARGET`）。ポートを公開するのは、UI だけで、サーバの `127.0.0.1` に限る。手元の PC から見るには、SSH のポート転送（`ssh -L 5173:localhost:5173 <サーバ>`）を使う。

## 3. データ

UCSD（McAuley 研）の公開データセットを使う。

| ファイル | 内容 |
|---|---|
| `steam_games.json.gz`（`https://cseweb.ucsd.edu/~wckang/steam_games.json.gz`） | ゲームのメタ情報（`id`＝appid、`title`、`genres`、`tags`、`specs`、`developer`、`publisher`、`release_date`、`price`） |
| `australian_users_items.json.gz`（`https://mcauleylab.ucsd.edu/public_datasets/data/steam/`） | ユーザごとの所有ゲームとプレイ時間（`playtime_forever`、`playtime_2weeks`。分単位） |
| `australian_user_reviews.json.gz`（同上） | ユーザごとのレビュー（`recommend`、`posted`、`review`、`helpful`） |

取り込み:

- **ゲーム**: `australian_users_items` から所有者数を集計し、`steam_games` に情報があるゲームをすべて使う（9,192 本）。`--games N` を付けると、所有者の多い順に N 本だけを使う。ゲームの属性は、`steam_games` から取る。
- **`Player`・`PLAYED`**: `australian_users_items` で、対象ゲームを1本でも遊んだことがある（`playtime_forever` > 0）ユーザを、すべて取り込む。`PLAYED` は、そのユーザの、対象ゲームの遊んだもの（`hours` > 0）。
- **`Review`**: `australian_user_reviews` の、対象ゲーム・対象ユーザのレビュー。

データは `data.build` が `data/files/` にダウンロードする（git の対象外）。UCSD のページには、利用条件の記載はなく、論文の引用が求められている（Kang & McAuley, ICDM 2018 ほか）。

## 4. グラフスキーマ

UCSD のデータと、レビュー本文から LLM で作る観点（`Aspect`）を保存する。

### 4.1 ノード

| ラベル | プロパティ | 備考 |
|---|---|---|
| `Game` | `appid`（キー）, `name`, `release_date`, `price` | `price` は米ドルで、無料は 0。取れない値は `null` |
| `Tag` | `tag_id`（キー）, `name` | サブラベル `Genre` / `Feature` / `UserTag` を併せ持つ（下記） |
| `Studio` | `studio_id`（キー）, `name` | 開発元と販売元 |
| `Review` | `review_id`（キー）, `text`, `recommended`, `votes_up`, `created_at` | `recommended` は「おすすめする」（真）／「おすすめしない」（偽） |
| `Player` | `player_id`（キー） | UCSD の `user_id` のソルト付きハッシュ。画面には出さない |
| `Aspect` | `aspect_id`（キー）, `name`, `name_ja` | レビューで語られる評価の観点。固定の 20 個（4.3） |

**`Tag` のサブラベル**

| サブラベル | 内容 | 例 |
|---|---|---|
| `Genre` | 開発者が選ぶジャンル | RPG、Indie、Simulation |
| `Feature` | 開発者が選ぶ機能 | Single-player、Co-op、Steam Achievements |
| `UserTag` | プレイヤーの投票で決まるタグ（約 446 種） | Relaxing、Pixel Graphics、Difficult |

- 1つの `Tag` ノードが、`Tag` と、上の3つのうち1つの、合わせて2つのラベルを持つ（Neo4j の複数ラベル）。種類を問わない検索は `Tag` で、種類を指定する検索はサブラベルで書く。
- `tag_id` は、`<種類>:<英語名の小文字・アンダースコア>` とする（例：`genre:rpg`、`usertag:pixel_graphics`）。ジャンルの Action とユーザタグの Action のように、名前が同じでも種類が違えば別ノードになる。

### 4.2 リレーションシップ

| 関係 | プロパティ |
|---|---|
| `(Game)-[:HAS_TAG]->(Tag)` | `rank`（`UserTag` のみ。1 が最も強い。取れるタグはすべて取り込む） |
| `(Game)-[:DEVELOPED_BY]->(Studio)` | — |
| `(Game)-[:PUBLISHED_BY]->(Studio)` | — |
| `(Review)-[:ABOUT]->(Game)` | — |
| `(Player)-[:WROTE]->(Review)` | — |
| `(Player)-[:PLAYED]->(Game)` | `hours`, `hours_2w` |
| `(Review)-[:MENTIONS]->(Aspect)` | — |

- `MENTIONS`: レビューが、その観点に言及していることを表す。好意的か否定的かは持たない。
- `PLAYED`: 遊んだもの（`hours` > 0）だけを持つ。所有一覧から作る。

### 4.3 観点（`Aspect`）

- 観点は、レビュー本文から LLM が抽出する。
- 観点は次の 20 個に固定する。

| 区分 | 観点 |
|---|---|
| 内容 | `story`, `characters`, `gameplay`, `combat`, `level_design`, `progression`, `content_volume`, `replayability`, `multiplayer`, `humor` |
| 操作・難易度 | `controls`, `difficulty`, `ui`, `customization` |
| 見た目・音 | `graphics`, `sound_music`, `atmosphere` |
| 品質・価値 | `performance`, `stability`, `value_for_money` |

- 観点は、この 20 個に固定する。LLM が、一覧にない観点を返しても、捨てる。
- 日本語名（`name_ja`）は、固定の訳語を付ける（`data/steps/extract_aspects.py` の `SEED_ASPECTS`）。
- 観点は、言及を探すための補助である。好意的か否定的かは持たず、判断が必要なときは、言及しているレビューの本文を読む。

### 4.4 キーの生成規則

| キー | 規則 |
|---|---|
| `Game.appid` | Steam の appid（文字列） |
| `Tag.tag_id` | `<種類>:<英語名の小文字・アンダースコア>` |
| `Studio.studio_id` | 名前の小文字化で、英数字以外を `_` にしたもの |
| `Aspect.aspect_id` | 観点名（英語、小文字・アンダースコア） |
| `Review.review_id` | `hash(player_id, appid, posted)` |
| `Player.player_id` | UCSD の `user_id` に、ソルトを付けたハッシュ。ソルトは環境変数で管理する |

### 4.5 設計原則

- 価格・発売日などの確定的な条件は、`Game` のプロパティにする。
- ジャンル・機能・雰囲気などの意味的な好みは、`Tag` ノードとエッジにする。
- 意味の薄い類似度エッジは作らない。関連は、タグ・開発元などの経路をたどって求める。
- 取れない値は `null` とする。

### 4.6 各プロパティの出どころ

| ノード・プロパティ | UCSD |
|---|---|
| `Game.appid`, `name` | `id`, `title` |
| `Game.release_date` | `release_date`（約 93% が ISO 形式） |
| `Game.price` | `price`（数値。Free などの文字列は 0） |
| `Tag`（`Genre`） | `genres` |
| `Tag`（`Feature`） | `specs` |
| `Tag`（`UserTag`）と `rank` | `tags`（順位順のリスト） |
| `Studio` | `developer`, `publisher` |
| `Review.text` | `review` |
| `Review.recommended` | `recommend` |
| `Review.votes_up` | `helpful`（"N of M people…" の N） |
| `Review.created_at` | `posted`（年のない文字列は `null`） |
| `Player.player_id` | `user_id` |
| `PLAYED.hours`, `hours_2w` | `playtime_forever`, `playtime_2weeks`（分 → 時間） |

### 4.7 制約とインデックス

- キー（`appid`, `tag_id`, `studio_id`, `review_id`, `player_id`, `aspect_id`）に一意制約を付ける。
- `Game.name`、`Game.release_date`、`Tag.name` にインデックスを付ける。
- `Review.text` と `Game.name` に全文インデックスを付ける。

## 5. 構築パイプライン

各手順は、最初から作り直せる（一括取り込み）。

| # | 手順 | 入力 |
|---|---|---|
| 1 | ゲームの選定 | `australian_users_items` の所有者がいるゲームすべて（9,192 本）。`--games N` で、所有者数の上位 N 本 |
| 2 | ゲーム・タグ・開発元の取り込み | `steam_games` |
| 3 | レビューの取り込み | `australian_user_reviews`（対象ゲーム・対象ユーザ） |
| 4 | `Player`・`PLAYED` の取り込み | `australian_users_items`（対象ゲームを遊んだユーザ） |
| 5 | 観点の抽出 | 手順 3 のレビュー |
| 6 | Neo4j への取り込み | 手順 1〜5 の結果 |

1. **ゲームの選定**: 対象ゲームの `appid` の一覧を、ファイルに保存する。以降の手順は、この一覧だけを見る。
2. **ゲーム・タグ・開発元の取り込み**: `Game`、`Tag`（`Genre` / `Feature` / `UserTag`）、`Studio` と、`HAS_TAG`（`UserTag` は `rank` 付き）、`DEVELOPED_BY`、`PUBLISHED_BY` の元データを作る。キーは 4.4 の規則で付ける。
3. **レビューの取り込み**: `Review` と `ABOUT` の元データを作る。
4. **`Player`・`PLAYED` の取り込み**: `player_id` を、ソルト付きハッシュで作る（ソルトは環境変数）。`PLAYED` は、遊んだもの（`hours` > 0）だけを作る。`WROTE` は、レビューと `Player` が対応するものを作る。
5. **観点の抽出**: レビュー本文を LLM に渡し、当てはまる観点を選ばせる。結果は `MENTIONS` になる。
   - 観点は、4.3 の 20 個に固定する。一覧にない観点は、捨てる。
   - 抽出結果はレビューごとにファイルへ保存し、途中から再開できる。
   - レビューは、1 件ずつ LLM に渡す。プロンプトには、観点の意味と、例（9 件、`data/resources/aspect_examples.json`）を入れる。結果が返らなかったレビューは、観点なしとして記録する。
   - 抽出の対象は、30 文字以上のレビューのうち、1 ゲームあたり 10 件までとする。役立ち票の多い順、同じなら長い順に選ぶ。
   - `--workers N` で、N 件を同時に LLM へ渡す。Ollama 側の同時処理数は、`.env` の `OLLAMA_NUM_PARALLEL`（既定 8）。
6. **Neo4j への取り込み**: 手順 1〜5 の結果（JSONL）を `MERGE` で取り込む。先に制約とインデックス（4.7）を作る。

生成物（JSONL）は `data/files/` に置き、git の対象外にする。

## 6. 対話

ユーザの希望を、発言とボタンから条件として読み取り、グラフを検索して 10 本ずつ出す。条件はグラフのノードの ID で持ち、LLM は Cypher を書かない。状態はブラウザが持ち、毎回サーバに送る（`POST /dialogue/stream`。まとめて返す `POST /dialogue/turn` もある）。

### 6.1 1 ターンの流れ

1 つの操作（文章、質問への答え、カードのボタンなど）を送るたびに、新しい一覧が返る。

1. **読み取り**: ボタンは、そのまま条件になる。文章は LLM が読む。
   - 最初の発言: 言葉を取り出し、埋め込みで近いタグ・ゲーム・会社の候補を探し、LLM がその中から選ぶ（`read_message/first_message.py`）。読み取ったタグが言葉と同じ意味かも確かめる（`read_message/check_tag_meaning.py`）。ここで得た条件は「仮」とする。
   - 2 回目から: これまでの会話、今の条件、出ている質問と一緒に読み、条件の追加・取り消し・変更や、質問への答えを判断する（`read_message/next_message.py`）。
   - タグのない言葉: 近いタグで代わりになるかをユーザに聞く（`read_message/offer_tag.py`）か、反対の意味のタグから、代わりになるタグを決める（`read_message/cover_tags.py`）。
2. **検索**: 条件に合うゲームを Cypher で探し、タグの強さなどで並べる（`search_games.py`）。仮の条件は、絞り込みではなく順位に使い、最も多く満たすゲームだけを返す。`DIALOGUE_RETRIEVER=hard` にすると、仮の条件でも絞り込む。
3. **先頭の選択**: 検索の上位 20 本から、LLM が 5 本を選んで先頭に置く（`choose_top_games.py`）。
4. **質問**: 候補をいちばん均等に分けるタグ・会社・価格を、次に聞く（`choose_question.py`）。質問は 5 回までで、候補が 10 本以下になれば終わる。
5. **返事と理由**: 会話とグラフの事実だけを渡し、LLM が返事と、ゲームごとの理由を書く（`explain_games.py`）。

カードのボタンは、「これに近いもの」「同じ開発元で」「これは違う」の 3 つ。

### 6.2 設定

使う前に、2 節のとおり Ollama を起動し、`qwen3.5:9b` と `bge-m3` を取得する。設定は `.env` に書き、変えたら API を起動し直す。

- モデルと接続先は 2 節の表で変えられる。
- `DIALOGUE_SELECT=formula` にすると、手順 3 の LLM を使わず、検索の順のまま出す。
- `DIALOGUE_EXPLAIN=0` にすると、手順 5 の LLM を使わない。
- API は起動時に、対話に使うグラフの情報とモデルを読み込む。`DIALOGUE_WARM=0` にすると、最初の発言のときに読み込む。

## 7. 特定ユーザ向けの静的なおすすめ

ユーザが遊んだゲームから、グラフの経路をたどっておすすめを作る。Cypher は、固定のパラメータ付きの読み取り専用のものだけを使う。処理は `app/api/static_recommend/` にある。

### 7.1 記号

| 記号 | 意味 |
|---|---|
| u | おすすめを作るユーザ |
| s | シード。u が遊んだゲーム（評価では、隠したゲームを除く） |
| g | 候補。u が遊んでいないすべてのゲーム（評価で隠したゲームも含む） |
| deg(g) | g を遊んだプレイヤー数（u を除く） |
| co(s, g) | s と g の両方を遊んだプレイヤー数（u を除く） |

人数は、すべて u を除いて数える。評価で隠したゲームの `PLAYED` も数えないので、その辺をグラフから消した場合と同じ結果になる。

### 7.2 経路ごとのスコア

| 経路 | たどる経路 | スコア S(g) |
|---|---|---|
| 共プレイ（`peer`） | s ← `PLAYED` ← 他のプレイヤー → `PLAYED` → g | `Σ_s co(s, g) / √(deg(s) · deg(g))` |
| タグ（`tag`） | s → `HAS_TAG` → タグ ← `HAS_TAG` ← g | `Σ_t weight(t) / √n(g)` |
| 開発元・販売元（`studio`） | s → `DEVELOPED_BY` / `PUBLISHED_BY` → `Studio` ← g | `Σ_s r / ln(2 + m)` |

- 共プレイ: 共有するゲームの数に下限は設けない（1 本でも数える）。u を除いた Item-KNN（コサイン類似度の和）と同じになる。
- タグ:
  - ジャンルとユーザタグを使い、機能（`Feature`）は使わない。使う辺は `rank` が 10 以下か、`rank` のないものとし、weight の IDF と、g がタグを持つかの判定で、同じ辺を使う。
  - 名前が同じジャンルとユーザタグ（`genre:action` と `usertag:action` のように、`tag_id` の `:` より後ろが同じもの）は、1 つのタグとして扱う。
  - `weight(t) = pref(t) · ln(N / df(t))`。pref(t) は t を持つシードの数、N は全ゲーム数、df(t) は t を持つゲーム数。weight の大きい上位 30 個のタグを使う。
  - n(g) は、g の持つタグの数（同じ規則で数える）。
- 開発元・販売元:
  - r は、s と g の両方をその会社が開発した（`DEVELOPED_BY`）なら 1.0、それ以外（どちらかが販売のみ）は 0.5。m は、その会社が開発または販売したゲームの数。
  - 1 本のシードは、候補 1 本につき 1 回だけ数える。複数の会社を共有するときは、`r / ln(2 + m)` が最も大きい会社を使う。

### 7.3 並べ方

- LLM が選んだ 1 つの経路のスコアの大きい順に並べ、同じなら appid の昇順にする（小数点以下 12 桁まで同じなら、同じとみなす）。appid は、ここでも以下でも文字列として比べる（"102700" は "20" より前）。
- 経路で見つかったゲームが足りなければ、遊んだ人数の多い順（同じなら appid 順）で後ろに足す。
- 遊んだゲームのない（評価で全部を隠した）ユーザと、`player_id` を指定しないときは、人気順だけで並べる。

### 7.4 根拠と説明文

各おすすめに、スコアを生んだ経路の実例（`evidence`）を付ける。実例は、寄与の大きい順で 3 件までとし、`share` はスコアに占める割合。

| 経路 | 実例（`evidence`） | 説明文の例 |
|---|---|---|
| 共プレイ | シードと co(s, g) | 『Portal 2』を遊んだ他のプレイヤーのうち 12人が、このゲームも遊んでいます |
| タグ | タグと、それを持つシード（アンカーが持てばアンカー、それ以外は appid の小さいもの） | 『Portal 2』と共通するタグ: 協力プレイ、SF |
| 開発元・販売元 | 会社、シード、両方の役割（開発元か販売元か）、m | 『Half-Life 2』の開発元 Valve が開発したゲーム |
| 人気 | deg(g) | 他のプレイヤー 340人が遊んでいるゲーム |

- 説明文は、実例だけから作り、実例にない名前や数は書かない。会社は、開発元か販売元かを書く。人数は 3 桁ごとにカンマで区切る。人気で補ったゲームだけ、人気を理由にする。
- タグの説明文は、1 本のシード（アンカー）と共通するタグだけを書く。全ゲームの 1,000 / 9,192 以上が持つタグ（9,192 本の UCSD では 1,000 本以上で、Multiplayer、Singleplayer など。100 本のグラフでは 11 本以上）を、ありふれたタグと呼ぶ。上位 30 個のタグのうち g が持つものの項 weight(t) / √n(g) を、そのタグを持つシードに等分し、シードごとに足す。実例（3 件まで）のうち、ありふれたタグでないものを持つシードの中で、和が最大のものをアンカーとする（そういうシードがなければ全部のシードから選ぶ。和が小数点以下 12 桁まで同じなら appid の小さい方）。実例にアンカーのものがなければ、最初の実例のシードを使う。ありふれたタグは、そのシードの実例にそれ以外のタグがあれば書かない。

### 7.5 実装

- 1 ユーザにつき、経路ごとに Cypher を実行する（`app/api/graph_queries.py` の `co_play_scores`、`tag_concept_scores`、`studio_scores`、`game_popularity`）。各経路は、スコアと、そのスコアを生んだ実例を一緒に返す。開発元・販売元と人気は 1 本ずつ。
- 共プレイは、シードの名前と人数を読む小さな Cypher 1 本と、シード 64 本ごとに数える Cypher 1 本を実行する。シードごとの co(s, g) を整数のビット欄に詰めて数えるので、数える Cypher 1 本につき、他のプレイヤーを 1 回だけたどる。ビット欄の幅は、先に読んだ人数で決まるので、実行中にグラフへ書き込んではならない。
- タグは、weight の大きい上位 30 個のタグの表（weight、そのタグを持つシード、df、全ゲーム数 N）を作る Cypher 1 本と、候補ごとに、表のどのタグを持つかと n(g) を返す Cypher 1 本を実行する。アンカーは、おすすめに出すゲームについてだけ Python で選ぶ。
- 共プレイとタグの項は Python で足す。Cypher の `sum()` と同じく大きい項から順に足すので、結果は、素直に書いた 1 本の Cypher と同じになる。
- シードを全部使うので、遊んだゲームの多いユーザほど、共プレイに時間がかかる。

### 7.6 LLM が経路を選ぶおすすめ

LLM（既定は `qwen3.5:9b`）が、ユーザ情報から好みを読み、グラフのどの経路でおすすめを探すかを決める。学習は使わない。

1. LLM に渡すもの: 遊んだゲーム（時間の長い 15 本）、直近 2 週間のゲーム、その人らしさの強いタグ 15 個（7.2 の weight の順。7.4 の「ありふれたタグ」は除き、別に名前だけ見せる）、2 本以上遊んだ会社、遊んだゲームのレビューでほめられている観点。
2. LLM が答えるもの: 好みの出ているゲーム（3 本まで）、好み、経路、足す条件。文で書くのは好みだけで、ほかは番号で選ぶ。Cypher は書かせず、答えに合わせてプログラムが固定のクエリを実行する。
3. 経路の中を、その経路のスコアで並べる。条件を足したときは、経路の上位 20 本（`CONDITION_REACH`）のうち、条件に合うものを先に並べる。
4. どう並べたかの説明は、できたリストからプログラムが作る。LLM に理由を書かせると、していない絞り込みを書くことがあったため。

| 経路 | たどる経路 | スコア |
|---|---|---|
| `peer` | s ← `PLAYED` ← 他のプレイヤー → `PLAYED` → g | 7.2 の共プレイ |
| `tag` | s → `HAS_TAG` → タグ ← `HAS_TAG` ← g | 7.2 のタグ |
| `studio` | s → `DEVELOPED_BY` / `PUBLISHED_BY` → `Studio` ← g | 7.2 の開発元・販売元 |
| `review` | s ← おすすめのレビュー → `MENTIONS` → 観点 ← `MENTIONS` ← おすすめのレビュー → g | タグと同じ式で、タグの代わりに観点を使う |

前期の候補パスのうち、共通の属性（P1）、同じゲームを遊んだ人（P2）、レビューで確かめた属性（P4）、ブランド（P5）に当たる。遊んだ順番を使うもの（P3）は、`PLAYED` に日時がないので作れない。

| 条件 | 先に並べるゲーム |
|---|---|
| `tags` | 選んだタグ（3 個まで）のどれかを持つ。ありふれたタグは選べない |
| `same_studio` | 遊んだゲームと同じ会社が開発・販売した。このとき `tags` は使わない |
| `aspects` | 選んだ観点（2 つまで）のどれかを、おすすめのレビューがほめている |

- 条件のない経路を候補パス（`candidate`）、条件を足したものを LLM が作ったパス（`composed`）と呼ぶ。条件は順番だけに使い、スコアは変えない。
- ありふれていないタグのうち、遊んだゲームの半分以上（`STANDOUT_SHARE`）にあるものを、特に目立つタグとする。LLM は長く遊んだ数本から好みを読み、このタグを見落とすことがある。そのため、目立つタグのある人についてだけ、タグの割合を見せ、好みと `tags` に入れるように頼む。目立つタグがあるかどうかはプログラムが決め、ない人への頼み方は変えない。
- 条件が効くのを上位 20 本に限るのは、ほとんど遊ばれていないゲームが、条件に合うだけで上に来ないようにするため。
- 遊んだゲームが 3 本以下なら、好みがまだ読めないので、条件は足さない。
- 条件に合わないゲームは、その後ろに経路のスコアの順で続ける。経路で見つかったゲームが足りなければ、人気の順で補う。
- Ollama につながらないとき、時間内に答えないとき、答えが使えないときは、条件なしの共プレイにする（`default`）。
- 共プレイのクエリは、LLM が考えている間に実行しておく。
- 選んだ経路は 1 時間覚えておき、同じ人にもう一度聞かない（API を再起動すると消える）。
- 評価で使うときは、`recommend_static()` に隠すゲームを `hidden_appids` で渡す。そのゲームは、LLM に渡す情報にも、クエリにも入らない。1 回ごとに LLM を 1 回呼ぶ。温度 0、シード固定でも、同じ人への答え（選ぶタグなど）がたまに変わる。
- モデルは `STATIC_PATH_MODEL`（2節）、待ち時間は `STATIC_PATH_TIMEOUT`（秒、既定は 45）で変えられる。

## 8. オフライン評価

結果は `eval/results/` に置く。

### 8.1 静的なおすすめ

ユーザが遊んだゲームを 1 本隠し、各手法がそのゲームを何位に置くかを測る。隠すゲームは、遊んだ人の多い上位 100 本を除き、5 人以上が遊んだものから選ぶ。ユーザと隠すゲームを選び直して繰り返し、平均 ± 標準偏差を出す。

```bash
docker compose run --rm eval-static --users 100 --runs 5
```

- 手法: 人気順（`popularity`）、Item-KNN（`item_knn`）、グラフ（`graph`。画面と同じ 7 節の方法。1 人につき LLM を 1 回呼ぶので、`qwen3.5:9b` が要る）。`--methods` で選べる。
- 指標: HR、NDCG、カバレッジ、多様性、新規性（K = 10、20、50、100）と MRR。

### 8.2 対話（ボタンで答える模擬ユーザ）

目標のゲームを 1 本決め、5 ターン（1 ターン 10 本、計 50 本まで）のうちに、一覧に現れる割合（SR@5）を測る。最初に目標のタグを 1 つ伝え、質問にはボタンで答える。LLM は使わない。

```bash
docker compose run --rm eval-dialogue --user button
```

比べるのは、グラフの検索（`graph`）、ベクトル検索（`vector`。`bge-m3` の類似度。質問の選び方と読み取りは `graph` と同じ）、人気順（`popularity`）。`--methods` で選べる。

### 8.3 対話（LLM のペルソナ）

目標のゲームは、8.1 と同じく、遊んだ人の多い上位 100 本を除き、5 人以上が遊んだものから選ぶ。ユーザの履歴（目標のゲームを除く、最大 10 本）からペルソナを作り、LLM に演じさせる。表示された 10 本と質問を見て、質問に答える、文章で伝える、カードのボタンを押す、のどれか 1 つを選ぶ。最後に満足度（1〜10）を答える。発言、選んだ操作、システムの返答、質問、表示したゲームは、ターンごとに `eval/results/dialogue_persona.jsonl` の `turn_logs` に残る。

```bash
docker compose run --rm eval-dialogue --user persona
```

比べるのは、8.2 の 3 つと、対話をしない Item-KNN（`item_knn`）。
