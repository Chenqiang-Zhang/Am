# Steam 知识图谱检索・推荐系统

[日本語](README.md) | **中文**

## 1. 目录结构

```text
.
├── README.md, README.zh-CN.md
├── .env.example           环境变量一览（复制为 .env 使用）
├── docker-compose.yml     Neo4j、本地 LLM（Ollama）、Python 运行、API、界面
├── Dockerfile             Python 运行用镜像
├── docker-compose.gpu.yml 为本地 LLM 分配 GPU 的设置
├── requirements.txt
├── utils/                 app・data・eval 都会用到的部件
│   ├── settings.py        读取环境变量
│   ├── llm.py             调用 LLM 和嵌入（第 2 节）
│   └── graph_reader.py    连接和查询 Neo4j
├── data/                  图的构建（第 5 节）
│   ├── build.py           运行入口
│   ├── steps/             各步骤的处理
│   │   ├── download.py    下载 UCSD 的文件
│   │   ├── collect.py     取出游戏・玩家・评论
│   │   ├── extract_aspects.py     观点抽取（LLM）
│   │   ├── translate_reviews.py   把评论译成日语
│   │   ├── translate_tags.py      把标签译成日语
│   │   └── load.py        保存到 Neo4j（包括译文）
│   ├── resources/         各步骤读取的固定文件（抽取示例、标签的日文名）
│   ├── node_ids.py        节点 ID 的生成
│   ├── data_files.py      数据文件的位置与读写
│   └── files/             数据本体（不纳入 git）
├── app/
│   ├── api/               FastAPI 后端
│   │   ├── main.py        端点
│   │   ├── schemas.py     请求・响应的类型
│   │   ├── steam_urls.py  图片・商店的 URL
│   │   ├── graph_queries.py   推荐使用的 Cypher
│   │   ├── static_recommend/      静态推荐（第 7 节）
│   │   │   ├── engine.py          整体流程
│   │   │   ├── read_player.py     读取玩家信息
│   │   │   ├── choose_path.py     选择路径（LLM）
│   │   │   ├── search_games.py    沿路径查找
│   │   │   ├── explain_games.py   理由的文字
│   │   │   └── screen_view.py     转换为界面使用的形式
│   │   └── dialogue_recommend/    对话推荐（第 6 节）
│   │       ├── engine.py          一轮的流程
│   │       ├── conversation_state.py  对话的状态（条件、历史）
│   │       ├── read_message/      读取发言（LLM）
│   │       │   ├── first_message.py       第一句话
│   │       │   ├── next_message.py        第二句话起的发言
│   │       │   ├── check_tag_meaning.py   确认所选标签的意思
│   │       │   └── offer_tag.py, cover_tags.py   处理没有对应标签的词
│   │       ├── search_games.py    查找符合条件的游戏
│   │       ├── choose_question.py 选择下一个问题
│   │       ├── choose_top_games.py    选择排在最前面的游戏（LLM）
│   │       ├── explain_games.py   回复和理由的文字（LLM）
│   │       └── screen_view.py     转换为界面使用的形式
│   └── web/               React + Vite + TypeScript 的 UI
│       ├── index.html, package.json, tsconfig.json, vite.config.ts
│       └── src/
│           ├── main.tsx, App.tsx, i18n.tsx, index.css
│           ├── api/client.ts      API 调用（fetch 只写在这里）
│           ├── types/             API 的类型（recommend.ts、dialogue.ts、card.ts）
│           ├── pages/             DialoguePage.tsx（对话）、RecommendPage.tsx（推荐）
│           └── components/        聊天、卡片、评论、选项等（CSS Modules）
├── eval/                  离线评估（第 8 节）
│   ├── graph_data.py      从图中读取评估用的数据
│   ├── static/            静态推荐：run.py（运行）、methods.py（比较的方法）、metrics.py（指标）
│   ├── dialogue/          对话：run.py（运行）、methods.py（比较的方法）、metrics.py（指标）、
│   │                      button_user.py・persona_user.py（模拟用户）、vector_search.py（供比较的向量检索）
│   └── results/           评估的结果
└── tests/                 测试（pytest）
```

## 2. 启动

### 启动

```bash
cp .env.example .env        # 填入密码（8 位以上）、PLAYER_ID_SALT、LOCAL_UID / LOCAL_GID（`id -u` 和 `id -g` 的值）
docker compose up -d                                    # 启动 Neo4j、Ollama、API 和界面
docker compose exec ollama ollama pull qwen3.5:9b       # 获取模型（仅首次）
docker compose exec ollama ollama pull qwen2.5:7b-instruct
docker compose exec ollama ollama pull bge-m3
docker compose run --rm build-graph        # 构建图（仅首次，已有图时不需要）
docker compose restart api                              # 让 API 重新读取构建好的图
```

第二次起只需 `docker compose up -d`。界面在 http://localhost:5173 。停止用 `docker compose down`（图和模型会保留，加上 `-v` 则会删除）。

用 GPU 运行 Ollama 时：

```bash
OLLAMA_GPU_DEVICE=<GPU 的 UUID> docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

| 服务 | 作用 |
|---|---|
| `neo4j` | 图数据库 |
| `ollama` | 运行 LLM 和嵌入模型 |
| `api` | 计算推荐的 FastAPI 服务，在 Neo4j 就绪后启动 |
| `web` | 界面 |
| `build-graph` | 构建图 |
| `translate` | 把评论译成日语（本地 LLM） |
| `eval-static` | 静态推荐的评估 |
| `eval-dialogue` | 对话的评估 |

`build-graph` 以下的服务只在用 `docker compose run --rm <服务名>` 执行时运行。测试等其他 Python 命令，用 `docker compose run --rm --entrypoint python build-graph -m pytest` 的形式执行。

Neo4j 和 Ollama 不公开端口。在 compose 的网络内，用服务名（`neo4j`、`ollama`）连接。查看内容用 `docker compose exec neo4j cypher-shell -u neo4j -p <密码>`。使用 Aura 等服务时，改写 `.env` 中的 `NEO4J_URI`。

### 本地 LLM

LLM 全部在本地运行（只有把评论译成日语时，也可以选择 `claude` 命令）。调用集中在 `utils/llm.py`，文本生成使用与 OpenAI 兼容的 API（`/v1/chat/completions`），并用 JSON schema 限定输出的形式。

| 用途 | 模型（默认） |
|---|---|
| 对话、静态推荐 | `qwen3.5:9b` |
| 图的构建（观点抽取） | `qwen2.5:7b-instruct` |
| 嵌入（查找标签） | `bge-m3` |

设置写在 `.env` 中。compose 读取 `.env` 并传给 Python 容器。代码中没有默认值，因此不要删除 `.env.example` 中已有的变量。

| 变量 | 内容 |
|---|---|
| `LLM_BASE_URL` | 生成文本的服务的 URL（不加 `/v1`）。compose 的 Ollama 为 `http://ollama:11434`，直接在 Mac 上运行的 Ollama 为 `http://host.docker.internal:11434` |
| `DEFAULT_LLM_MODEL` | 没有按用途指定时使用的模型 |
| `BUILD_LLM_MODEL` | 图构建使用的模型（不受 `DEFAULT_LLM_MODEL` 影响） |
| `LOCAL_TRANSLATE_MODEL` | `translate` 服务翻译评论时使用的模型 |
| `EMBED_BASE_URL`, `EMBED_MODEL` | 嵌入服务（Ollama）的 URL 和模型 |
| `NLU_MODEL` | 读取对话的第一句话 |
| `DIALOGUE_CONTEXT_MODEL` | 读取对话第二句话起的发言、提议、选择排在最前面的游戏 |
| `DIALOGUE_EXPLAIN_MODEL` | 对话的回复和理由 |
| `STATIC_PATH_MODEL` | 选择静态推荐的路径（7.6） |
| `PERSONA_MODEL` | 评估中扮演用户的模型（8.3） |

`NLU_MODEL` 以下的变量，只在按用途更换模型时填写。

`qwen3.5:9b` 需要较新的 Ollama，已确认可用的是 Mac 上的 0.40.25。`0.11.11` 和 `0.17.5` 无法获取该模型。另一方面，NVIDIA 驱动低于 550 时，新的 Ollama 无法使用 GPU，会改用 CPU 运行。在驱动 535 上，`0.11.11` 可以使用 GPU，但尚未确认有能在 GPU 上运行 `qwen3.5:9b` 的版本。版本用 `.env` 的 `OLLAMA_VERSION` 指定。

### 图的构建

重新构建时，`data/files/graph/` 中的文件会被重新生成。

```bash
docker compose run --rm build-graph                     # 下载 → 获取 → 观点抽取 → 保存到 Neo4j
docker compose run --rm build-graph --games 100         # 只用拥有者最多的 100 款构建（默认为全部）
docker compose run --rm build-graph --steps load        # 指定步骤（download / collect / aspects / load）
docker compose run --rm build-graph --steps aspects --workers 8   # 并行进行观点抽取
```

保存位置为 `.env` 中的 `NEO4J_*`。获取的结果保存到 `data/files/`，可以从中途恢复。

评论的日译只在需要时进行。翻译后执行 `load`，译文会写入 `Review.text_ja` 并显示在界面上。

```bash
python3 -m data.steps.translate_reviews --top 3   # 用 claude 翻译每款游戏的前 3 条（在主机上执行，模型可用 --model 更换）
docker compose run --rm translate --top 3         # 用本地 LLM 翻译（模型为 `.env` 的 `LOCAL_TRANSLATE_MODEL`）
docker compose run --rm build-graph --steps load
```

### 界面

UI 的 dev 服务器会把 `/api/*` 代理到 API 容器（`http://api:8000`，`vite.config.ts` 的 `API_PROXY_TARGET`）。只公开 UI 的端口，且仅限服务器的 `127.0.0.1`。从本机 PC 查看时，使用 SSH 端口转发（`ssh -L 5173:localhost:5173 <服务器>`）。

## 3. 数据

使用 UCSD（McAuley 研究室）的公开数据集。

| 文件 | 内容 |
|---|---|
| `steam_games.json.gz`（`https://cseweb.ucsd.edu/~wckang/steam_games.json.gz`） | 游戏的元信息（`id`＝appid、`title`、`genres`、`tags`、`specs`、`developer`、`publisher`、`release_date`、`price`） |
| `australian_users_items.json.gz`（`https://mcauleylab.ucsd.edu/public_datasets/data/steam/`） | 每个用户拥有的游戏和游玩时间（`playtime_forever`、`playtime_2weeks`。单位为分钟） |
| `australian_user_reviews.json.gz`（同上） | 每个用户的评论（`recommend`、`posted`、`review`、`helpful`） |

导入：

- **游戏**：从 `australian_users_items` 统计拥有者数，使用在 `steam_games` 中有信息的全部游戏（9,192 款）。加上 `--games N` 时，只使用拥有者最多的 N 款。游戏的属性取自 `steam_games`。
- **`Player`・`PLAYED`**：在 `australian_users_items` 中，玩过至少 1 款目标游戏（`playtime_forever` > 0）的用户，全部导入。`PLAYED` 为该用户玩过的目标游戏（`hours` > 0）。
- **`Review`**：`australian_user_reviews` 中，目标游戏・目标用户的评论。

数据由 `data.build` 下载到 `data/files/`（不纳入 git）。UCSD 的页面没有使用条件的说明，只要求引用论文（Kang & McAuley, ICDM 2018 等）。

## 4. 图 schema

保存 UCSD 的数据，以及由 LLM 从评论正文生成的观点（`Aspect`）。

### 4.1 节点

| 标签 | 属性 | 备注 |
|---|---|---|
| `Game` | `appid`（键）, `name`, `release_date`, `price` | `price` 为美元金额，免费为 0。取不到的值为 `null` |
| `Tag` | `tag_id`（键）, `name` | 同时带有子标签 `Genre` / `Feature` / `UserTag`（见下） |
| `Studio` | `studio_id`（键）, `name` | 开发商与发行商 |
| `Review` | `review_id`（键）, `text`, `recommended`, `votes_up`, `created_at` | `recommended` 为“推荐”（真）／“不推荐”（假） |
| `Player` | `player_id`（键） | UCSD 的 `user_id` 的加盐哈希。不显示在界面上 |
| `Aspect` | `aspect_id`（键）, `name`, `name_ja` | 评论中谈论的评价观点。固定的 20 个（4.3） |

**`Tag` 的子标签**

| 子标签 | 内容 | 示例 |
|---|---|---|
| `Genre` | 开发者选择的类型 | RPG、Indie、Simulation |
| `Feature` | 开发者选择的功能 | Single-player、Co-op、Steam Achievements |
| `UserTag` | 由玩家投票决定的标签（约 446 种） | Relaxing、Pixel Graphics、Difficult |

- 一个 `Tag` 节点带有 `Tag` 和上面三者之一，共 2 个标签（Neo4j 的多标签）。不限种类的检索用 `Tag`，指定种类的检索用子标签书写。
- `tag_id` 为 `<种类>:<英文名的小写・下划线>`（例：`genre:rpg`、`usertag:pixel_graphics`）。像类型的 Action 与用户标签的 Action 那样，名称相同但种类不同，则是不同的节点。

### 4.2 关系

| 关系 | 属性 |
|---|---|
| `(Game)-[:HAS_TAG]->(Tag)` | `rank`（仅 `UserTag`。1 为最强。能取到的标签全部导入） |
| `(Game)-[:DEVELOPED_BY]->(Studio)` | — |
| `(Game)-[:PUBLISHED_BY]->(Studio)` | — |
| `(Review)-[:ABOUT]->(Game)` | — |
| `(Player)-[:WROTE]->(Review)` | — |
| `(Player)-[:PLAYED]->(Game)` | `hours`, `hours_2w` |
| `(Review)-[:MENTIONS]->(Aspect)` | — |

- `MENTIONS`：表示评论提到了该观点。不区分好评还是差评。
- `PLAYED`：只保留玩过的（`hours` > 0）。由拥有列表生成。

### 4.3 观点（`Aspect`）

- 观点由 LLM 从评论正文中抽取。
- 观点固定为以下 20 个。

| 类别 | 观点 |
|---|---|
| 内容 | `story`, `characters`, `gameplay`, `combat`, `level_design`, `progression`, `content_volume`, `replayability`, `multiplayer`, `humor` |
| 操作・难度 | `controls`, `difficulty`, `ui`, `customization` |
| 画面・音效 | `graphics`, `sound_music`, `atmosphere` |
| 品质・价值 | `performance`, `stability`, `value_for_money` |

- 观点固定为这 20 个。LLM 返回列表之外的观点时，予以丢弃。
- 日文名（`name_ja`）使用固定译名（`data/steps/extract_aspects.py` 的 `SEED_ASPECTS`）。
- 观点是用来查找“提及”的辅助手段。不区分好评还是差评，需要判断时，阅读提及该观点的评论正文。

### 4.4 键的生成规则

| 键 | 规则 |
|---|---|
| `Game.appid` | Steam 的 appid（字符串） |
| `Tag.tag_id` | `<种类>:<英文名的小写・下划线>` |
| `Studio.studio_id` | 名称转小写后，将非字母数字字符替换为 `_` |
| `Aspect.aspect_id` | 观点名（英文，小写・下划线） |
| `Review.review_id` | `hash(player_id, appid, posted)` |
| `Player.player_id` | 对 UCSD 的 `user_id` 加盐后的哈希。盐通过环境变量管理 |

### 4.5 设计原则

- 价格・发售日等确定性条件，作为 `Game` 的属性。
- 类型・功能・氛围等语义上的偏好，作为 `Tag` 节点和边。
- 不创建意义薄弱的相似度边。关联通过沿着标签・开发商等路径来求得。
- 取不到的值为 `null`。

### 4.6 各属性的来源

| 节点・属性 | UCSD |
|---|---|
| `Game.appid`, `name` | `id`, `title` |
| `Game.release_date` | `release_date`（约 93% 为 ISO 格式） |
| `Game.price` | `price`（数值。Free 等字符串为 0） |
| `Tag`（`Genre`） | `genres` |
| `Tag`（`Feature`） | `specs` |
| `Tag`（`UserTag`）与 `rank` | `tags`（按顺位排列的列表） |
| `Studio` | `developer`, `publisher` |
| `Review.text` | `review` |
| `Review.recommended` | `recommend` |
| `Review.votes_up` | `helpful`（"N of M people…" 的 N） |
| `Review.created_at` | `posted`（不含年份的字符串为 `null`） |
| `Player.player_id` | `user_id` |
| `PLAYED.hours`, `hours_2w` | `playtime_forever`, `playtime_2weeks`（分钟 → 小时） |

### 4.7 约束与索引

- 对键（`appid`, `tag_id`, `studio_id`, `review_id`, `player_id`, `aspect_id`）加唯一约束。
- 对 `Game.name`、`Game.release_date`、`Tag.name` 加索引。
- 对 `Review.text` 和 `Game.name` 加全文索引。

## 5. 构建流程

各步骤都可以从头重新做（批量导入）。

| # | 步骤 | 输入 |
|---|---|---|
| 1 | 游戏的选取 | `australian_users_items` 中有拥有者的全部游戏（9,192 款）。用 `--games N` 时为拥有者数的前 N 款 |
| 2 | 导入游戏・标签・开发商 | `steam_games` |
| 3 | 导入评论 | `australian_user_reviews`（目标游戏・目标用户） |
| 4 | 导入 `Player`・`PLAYED` | `australian_users_items`（玩过目标游戏的用户） |
| 5 | 观点抽取 | 步骤 3 的评论 |
| 6 | 导入 Neo4j | 步骤 1～5 的结果 |

1. **游戏的选取**：把目标游戏的 `appid` 列表保存到文件。之后的步骤只看这个列表。
2. **导入游戏・标签・开发商**：生成 `Game`、`Tag`（`Genre` / `Feature` / `UserTag`）、`Studio`，以及 `HAS_TAG`（`UserTag` 带 `rank`）、`DEVELOPED_BY`、`PUBLISHED_BY` 的原始数据。键按 4.4 的规则赋予。
3. **导入评论**：生成 `Review` 和 `ABOUT` 的原始数据。
4. **导入 `Player`・`PLAYED`**：用加盐哈希生成 `player_id`（盐为环境变量）。`PLAYED` 只生成玩过的（`hours` > 0）。`WROTE` 生成评论与 `Player` 对应的部分。
5. **观点抽取**：把评论正文交给 LLM，让它选出适用的观点。结果成为 `MENTIONS`。
   - 观点固定为 4.3 的 20 个。列表之外的观点，予以丢弃。
   - 抽取结果按评论保存到文件，可以从中途恢复。
   - 评论逐条传给 LLM。提示词中包含观点的含义和示例（9 条，`data/resources/aspect_examples.json`）。没有返回结果的评论，记录为无观点。
   - 抽取对象为 30 个字符以上的评论，每个游戏最多 10 条。按有用票数从多到少，相同则按长度从长到短选取。
   - 用 `--workers N` 同时向 LLM 传入 N 条。Ollama 一侧的并发数由 `.env` 的 `OLLAMA_NUM_PARALLEL` 决定（默认 8）。
6. **导入 Neo4j**：用 `MERGE` 导入步骤 1～5 的结果（JSONL）。先创建约束和索引（4.7）。

生成物（JSONL）放在 `data/files/`，不纳入 git。

## 6. 对话

从发言和按钮中把用户的希望读成条件，检索图，每次给出 10 款。条件以图节点的 ID 保存，LLM 不写 Cypher。状态由浏览器保存，每次发送给服务器（`POST /dialogue/stream`，也有一次性返回的 `POST /dialogue/turn`）。

### 6.1 一轮的流程

每发送一个操作（文字、对问题的回答、卡片的按钮等），就返回新的列表。

1. **读取**：按钮直接成为条件。文字由 LLM 读取。
   - 第一句话：取出词语，用嵌入查找相近的标签・游戏・公司作为候选，由 LLM 从中选择（`read_message/first_message.py`），并确认选出的标签与原词意思相同（`read_message/check_tag_meaning.py`）。这里得到的条件是“暂定”的。
   - 第二句话起：结合之前的对话、当前的条件和正在问的问题来读，判断条件的增加・取消・更改以及对问题的回答（`read_message/next_message.py`）。
   - 没有对应标签的词：询问用户能否用相近的标签代替（`read_message/offer_tag.py`），或从意思相反的标签决定代替的标签（`read_message/cover_tags.py`）。
2. **检索**：用 Cypher 查找符合条件的游戏，按标签的强度等排序（`search_games.py`）。暂定的条件不用于筛选，而用于排序，只返回满足最多的游戏。设为 `DIALOGUE_RETRIEVER=hard` 时，暂定的条件也用于筛选。
3. **选择最前面的游戏**：LLM 从检索的前 20 款中选出 5 款放在最前面（`choose_top_games.py`）。
4. **问题**：接着询问能把候选分得最均匀的标签・公司・价格（`choose_question.py`）。最多问 5 次，候选不超过 10 款时结束。
5. **回复和理由**：只把对话和图中的事实交给 LLM，由它写回复和每款游戏的理由（`explain_games.py`）。

卡片的按钮有 3 个：“これに近いもの”（类似的游戏）、“同じ開発元で”（同一开发商）、“これは違う”（不是这个）。

### 6.2 设置

使用前，按第 2 节启动 Ollama，并获取 `qwen3.5:9b` 和 `bge-m3`。设置写在 `.env` 中，修改后重启 API。

- 模型和连接目标可用第 2 节的表中的变量修改。
- 设为 `DIALOGUE_SELECT=formula` 时，第 3 步不用 LLM，按检索的顺序显示。
- 设为 `DIALOGUE_EXPLAIN=0` 时，不使用第 5 步的 LLM。
- API 启动时会加载对话要用的图信息和模型。设为 `DIALOGUE_WARM=0` 时，在第一句话时才加载。

## 7. 面向特定用户的静态推荐

从用户玩过的游戏出发，沿图上的路径生成推荐。只使用固定的、带参数的只读 Cypher。处理在 `app/api/static_recommend/` 中。

### 7.1 记号

| 记号 | 含义 |
|---|---|
| u | 生成推荐的用户 |
| s | 种子。u 玩过的游戏（评估时去掉被隐藏的游戏） |
| g | 候选。u 没有玩过的所有游戏（包括评估时被隐藏的游戏） |
| deg(g) | 玩过 g 的玩家数（不含 u） |
| co(s, g) | s 和 g 都玩过的玩家数（不含 u） |

人数一律不计入 u。评估时被隐藏游戏的 `PLAYED` 也不计入，因此结果与从图中删除这条边时相同。

### 7.2 各路径的分数

| 路径 | 经过的路径 | 分数 S(g) |
|---|---|---|
| 共玩（`peer`） | s ← `PLAYED` ← 其他玩家 → `PLAYED` → g | `Σ_s co(s, g) / √(deg(s) · deg(g))` |
| 标签（`tag`） | s → `HAS_TAG` → 标签 ← `HAS_TAG` ← g | `Σ_t weight(t) / √n(g)` |
| 开发商・发行商（`studio`） | s → `DEVELOPED_BY` / `PUBLISHED_BY` → `Studio` ← g | `Σ_s r / ln(2 + m)` |

- 共玩：不设共同游戏数的下限（共同玩过 1 款也计入）。与不含 u 的 Item-KNN（余弦相似度之和）相同。
- 标签：
  - 使用类型和用户标签，不使用功能（`Feature`）。使用的边为 `rank` 不超过 10 或没有 `rank` 的边；weight 的 IDF 和“g 是否带有该标签”的判断使用同一组边。
  - 名称相同的类型和用户标签（如 `genre:action` 与 `usertag:action`，即 `tag_id` 中 `:` 之后的部分相同）视为同一个标签。
  - `weight(t) = pref(t) · ln(N / df(t))`。pref(t) 为带有 t 的种子数，N 为全部游戏数，df(t) 为带有 t 的游戏数。使用 weight 最大的前 30 个标签。
  - n(g) 为 g 带有的标签数（按同样的规则计数）。
- 开发商・发行商：
  - 若该公司开发了 s 和 g 两者（`DEVELOPED_BY`），r 为 1.0，否则（任一方仅为发行）为 0.5。m 为该公司开发或发行的游戏数。
  - 对每个候选，1 款种子只计 1 次。共有多个公司时，使用 `r / ln(2 + m)` 最大的那个。

### 7.3 排序

- 按 LLM 选定的 1 条路径的分数从大到小排列，相同则按 appid 升序（小数点后 12 位相同即视为相同）。appid 在这里和下文都按字符串比较（"102700" 排在 "20" 之前）。
- 路径上找到的游戏不够时，按玩过的人数从多到少（相同则按 appid）补在后面。
- 没有玩过的游戏的用户（评估时全部被隐藏）以及不指定 `player_id` 时，只按热门排序。

### 7.4 依据与说明文

每条推荐附上产生分数的路径实例（`evidence`）。实例按贡献从大到小，最多 3 条，`share` 为其在分数中所占的比例。

| 路径 | 实例（`evidence`） | 说明文示例（英文界面） |
|---|---|---|
| 共玩 | 种子与 co(s, g) | 12 other players who played Portal 2 also played this game |
| 标签 | 标签，以及带有该标签的种子（锚点带有时为锚点，否则取 appid 较小者） | Shares Co-op, Sci-fi with Portal 2 |
| 开发商・发行商 | 公司、种子、双方的角色（开发商还是发行商）、m | Developed by Valve, the developer of Half-Life 2 |
| 热门 | deg(g) | Played by 340 other players |

- 说明文只根据实例生成，不写实例中没有的名称或数字。公司注明是开发商还是发行商。人数每 3 位用逗号分隔。只有按热门补充的游戏才以热门为理由。
- 标签的说明文只写与 1 款种子（锚点）共有的标签。带有它的游戏占全部游戏 1,000 / 9,192 以上的标签（在 9,192 款的 UCSD 上为 1,000 款以上，如 Multiplayer、Singleplayer；在 100 款的图上为 11 款以上）称为常见标签。把前 30 个标签中 g 带有的那些标签的项 weight(t) / √n(g)，平均分给带有该标签的种子，再按种子相加。在带有实例（最多 3 个）中非常见标签的种子里，和最大的为锚点（没有这样的种子时从全部种子中选；和在小数点后 12 位都相同时取 appid 较小者）。若实例中没有以锚点为种子的实例，则使用第一个实例的种子。常见标签在该种子的实例中还有其他标签时不写。

### 7.5 实现

- 每个用户、每条路径执行 Cypher（`app/api/graph_queries.py` 的 `co_play_scores`、`tag_concept_scores`、`studio_scores`、`game_popularity`）。各路径同时返回分数和产生该分数的实例。开发商・发行商和热门各 1 条。
- 共玩先执行 1 条读取种子名称和人数的小 Cypher，再每 64 个种子执行 1 条计数的 Cypher。每个种子的 co(s, g) 打包在整数的位字段里计数，因此每条计数的 Cypher 中，每个其他玩家只展开 1 次。位字段的宽度由先读取的人数决定，因此执行期间不能写入图。
- 标签先执行 1 条生成 weight 最大的前 30 个标签的表（weight、带有该标签的种子、df 和全部游戏数 N），再执行 1 条对每个候选返回它带有表中的哪些标签以及 n(g)。锚点只对要推荐的游戏在 Python 里选。
- 共玩和标签的各项在 Python 里相加。与 Cypher 的 `sum()` 一样从大的项开始依次相加，因此结果与直接写成 1 条的 Cypher 相同。
- 由于使用全部种子，玩过的游戏越多的用户，共玩的计算越耗时。

### 7.6 由 LLM 选择路径的推荐

LLM（默认 `qwen3.5:9b`）从用户信息中读出喜好，决定沿图上的哪条路径寻找推荐。不需要训练。

1. 传给 LLM 的内容：玩过的游戏（时长最长的 15 款）、最近 2 周玩的游戏、最能体现此人特点的 15 个标签（按 7.2 的 weight 排序，不含 7.4 的“常见标签”，后者只另外列出名称）、玩过 2 款以上的公司、玩过的游戏在评论中受到称赞的观点、玩过同一游戏的人数。
2. LLM 回答的内容：体现喜好的游戏（最多 3 款）、喜好、路径、附加条件。只有喜好用文字写，其余都用编号选择。不让 LLM 写 Cypher，由程序按回答执行固定的查询。
3. 在路径内按该路径的分数排序。附加了条件时，在路径的前 20 款（`CONDITION_REACH`）中把符合条件的排在前面。
4. 关于如何排序的说明，由程序根据得到的列表生成。因为让 LLM 写理由时，它有时会写出并没有做过的筛选。

| 路径 | 经过的路径 | 分数 |
|---|---|---|
| `peer` | s ← `PLAYED` ← 其他玩家 → `PLAYED` → g | 7.2 的共玩 |
| `tag` | s → `HAS_TAG` → 标签 ← `HAS_TAG` ← g | 7.2 的标签 |
| `studio` | s → `DEVELOPED_BY` / `PUBLISHED_BY` → `Studio` ← g | 7.2 的开发商・发行商 |
| `review` | s ← 推荐的评论 → `MENTIONS` → 观点 ← `MENTIONS` ← 推荐的评论 → g | 与标签相同的公式，用观点代替标签 |

它们对应上学期候选路径中的共同属性（P1）、玩过同一游戏的人（P2）、经评论确认的属性（P4）和品牌（P5）。使用游玩顺序的路径（P3）无法实现，因为 `PLAYED` 没有日期时间。

| 条件 | 排在前面的游戏 |
|---|---|
| `tags` | 带有所选标签（最多 3 个）中的任意一个。不能选择常见标签 |
| `same_studio` | 由玩过的游戏的同一公司开发或发行。此时不使用 `tags` |
| `aspects` | 推荐的评论称赞了所选观点（最多 2 个）中的任意一个 |

- 没有条件的路径称为候选路径（`candidate`），附加了条件的称为 LLM 构造的路径（`composed`）。条件只用于顺序，不改变分数。
- 常见标签以外的标签，如果出现在一半以上（`STANDOUT_SHARE`）的玩过的游戏中，就视为特别突出的标签。LLM 主要凭时长最长的几款游戏来读喜好，有时会漏掉这样的标签。因此，只对有突出标签的人展示标签的占比，并要求把它写进喜好和 `tags`。是否有突出标签由程序判断，对没有的人，提问方式不变。
- 条件只在前 20 款中起作用，是为了避免几乎没人玩的游戏仅因符合条件就排到前面。
- 玩过的游戏不超过 3 款时，还读不出喜好，因此不附加条件。
- 不符合条件的游戏按路径的分数接在后面。路径上找到的游戏不够时，按热门补充。
- 连不上 Ollama、未在时限内回答或回答无法使用时，采用不带条件的共玩（`default`）。
- 共玩的查询在 LLM 思考期间就先执行。
- 选定的路径保留 1 小时，期间不再为同一个人询问 LLM（重启 API 后清空）。
- 评估时，把被隐藏的游戏通过 `hidden_appids` 传给 `recommend_static()`。这些游戏既不进入传给 LLM 的信息，也不进入查询。每次评估调用 1 次 LLM。即使温度为 0、种子固定，对同一个人的回答（所选标签等）偶尔也会变化。
- 模型可用 `STATIC_PATH_MODEL`（第 2 节）修改，等待时间可用 `STATIC_PATH_TIMEOUT`（秒，默认 45）修改。

## 8. 离线评估

结果放在 `eval/results/`。

### 8.1 静态推荐

隐藏用户玩过的 1 款游戏，测量各方法把它排在第几名。重新选取用户和隐藏的游戏并重复，给出平均值 ± 标准差。

```bash
docker compose run --rm eval-static --users 100 --runs 5
```

- 方法：热门度（`popularity`）、Item-KNN（`item_knn`）、图（`graph`，与界面相同的第 7 节的方法，每个用户调用 1 次 LLM，因此需要 `qwen3.5:9b`）。可用 `--methods` 选择。
- 指标：HR、NDCG、覆盖率、多样性、新颖性（K = 10、20、50、100）和 MRR。

### 8.2 对话（用按钮回答的模拟用户）

选定 1 款目标游戏，测量它在 5 轮（每轮 10 款，最多 50 款）之内出现在列表中的比例（SR@5）。先告知目标的 1 个标签，之后用按钮回答问题。不使用 LLM。

```bash
docker compose run --rm eval-dialogue --user button
```

比较图检索（`graph`）、向量检索（`vector`，`bge-m3` 的相似度，提问和读取与 `graph` 相同）和热门度（`popularity`）。可用 `--methods` 选择。

### 8.3 对话（LLM 扮演的用户）

由真实用户的历史（去掉目标游戏，最多 10 款）生成人物设定，由 LLM 扮演。它看到显示的 10 款和问题后，从回答问题、用文字说明、按卡片的按钮中选择 1 个。最后回答满意度（1-10）。

```bash
docker compose run --rm eval-dialogue --user persona
```

比较 8.2 的 3 种方法，以及不进行对话的 Item-KNN（`item_knn`）。
