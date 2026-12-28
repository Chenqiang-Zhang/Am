"""Reading a later message of the dialogue in its context: a review of the conditions as a ledger.

A first message (no recent turns and no question on screen) is read by chat_nlu.py's parser (dialogue.py), and only an
amount it writes is asked about here (with_limit). From the second message on, a typed message is read with the
conversation in view, in a few LLM calls on DIALOGUE_CONTEXT_MODEL (three at most, a short one for each message read
again and for each condition it names or would change, a few when it can be about the budget, and one more when it
replies to an offer):

1. review (one call): the LLM sees the last turns (what the user typed or pressed, what the system read, what it
   asked), the current conditions as a numbered ledger (c0, c1, ..., each with the turn it came from) and the
   question on screen (q). The JSON schema is built for the turn: one required closed enum per ledger item (a tag
   or studio "want" / "avoid" / "drop", its present status first; a game or a price "keep" / "drop"), the words that
   answer the question copied from the message (q_words, "" for none) and then what they answer (q: "unanswered" /
   "want" / "avoid" / "either", or "yes" / "no" for the budget question), the prices the message states, and the
   conditions new in this message as mentions in chat_nlu.py's extraction format (text, kind, polarity, english). The
   LLM never writes a key, nor which key to drop.
2. link (only when there are new tag / game / studio mentions): chat_nlu's candidates, link call and the rules
   after it (Parser.link_mentions, the second half of a first message's parse), on the same model.
3. reread (only when the review would change a condition, makes nothing of the message or excludes something new):
   the message a condition was read from, alone and without the conversation: does the user want it, want none of it,
   or not speak of it? A protest ("I said I can't, didn't I?") seldom says what was misread, but the words it is about
   do: when they say the opposite of the condition, the system had it backwards and it turns round. When the
   review took the message for no protest at all, one more question must confirm that it is one (OBJECTION_PROMPT),
   so that small talk turns nothing round. An answer to the question on screen that does not name it must not be such
   a protest either ("え、逆なんだけど" is no "more than $5"): whom the message speaks to is asked (ADDRESS_PROMPT),
   whether it objects, and what it is about (TOPIC_PROMPT). The same protest can be about a condition that was read right
   ("インディー嫌だなんて言った？" while indie games are wanted): which side the message speaks on is asked with the
   message put into a plain sentence first (SIDE_PROMPT), and what it speaks for stays. The new message is asked
   about what it would exclude in the same way as the old ones: "やっぱり一人用がいい" rules co-op out, and the review
   took it for a dislike of both.
4. second look (only when the review would drop or turn round a condition, or the message excludes something new):
   for just those conditions, whether the user dislikes it and whether the user still wants it, each with the user's
   own words that show it. The review finds what changes; asked for all in one choice, it takes "I never asked for
   that" for "I dislike that", and a new wish that rules an old one out names no condition.

The budget is read apart from the rest, between the link and the reread (ContextReader._budget). To the review, a no to
"$20 or less?" is a wish for dearer games whatever the words, so "高っ" and "安いのって何回言わせるの" hid the cheap ones.
Short questions put that right: which way the message leans on money (MONEY_PROMPT), and of an amount it writes, whether
that is the most or the least to pay (LIMIT_PROMPT, and AMOUNT_PROMPT before it is taken for the least; both asked of a
first message too, with_limit). Two of them must agree, or one and the review, before cheap games are hidden; only a
range ("10ドルから25ドル") is the review's alone, and so is everything when these questions fail. A least to pay that the
message does not write is none.

A complaint about the budget comes before that (ContextReader._budget_complaint; TONE_PROMPT tells one from an answer and
from a change of mind). "10ドル以下なんて頼んだっけ？" and "誰が3000円も出すって言った？" say what the user never said, and these
questions hear a wish for either side in them. What the user did say decides: a limit that the user's earlier words ask
for stays, one that nobody asked for goes, and the budget is not asked about again. The LLM reads a message with the last
MAX_RECENT turns, but where a budget came from is looked for in all MAX_KEPT, back to the turn that last dropped it
(RecentRead.dropped).

These questions take irony at its word: "勝手に10ドル以下にされてて草" set $10, "高いのでもいいって言ったっけ" lifted the limit. So a
change of the budget is checked before it counts (ContextReader._not_meant), with one narrow question on the message
alone: who made the amount it writes the budget (DECIDED_PROMPT), and when dearer games would come in or cheap ones go,
whether the user would buy dear ones (DEAR_PROMPT). A change that the user does not mean is taken for a complaint, and
when that settles nothing the budget stays (the reply is told so). Asked what the message does to the budget, or to say
it plainly first, the model took irony at its word again.

Whether a message takes an offer (chat_offer.py: "only the games with 2D?") is asked on its own, without the
conversation (OFFER_REPLY_PROMPT). In the review "いいえ" to "leave out the difficult games?" came back as a yes, right
after a message that disliked difficulty. Asked this way 128 of 130 replies are read right, some of which the prompt
was improved on; the other two are restated wishes that are not taken for a yes.

The engine turns the readings into state changes (reconcile), each through the TurnUpdates of chat_state.py, and each
needs evidence in the user's words (the guards below): without it the condition stays as it was. When the review or
the link fails (Ollama, a timeout, an output that is not an object), nothing changes: the reading is a fallback, and
dialogue.py asks the pending question again. When the second look fails, only what the message names goes.

The prompt is Japanese for both languages; an English session gives English labels and the user's own words. On the
dev set (eval/dialogue_context), copying the answer's words before answering took the harmful misreadings of later
messages from 16 to 9 of 134; notes on number words, spelled-out options for the question and more polarity rules
did not help and are not here. With 53 harder messages added (pushbacks, changes of mind), the second look took the
messages read right from 135 to 154 of 187 and the harmful misreadings from 23 to 11. Its rule on the words of an
answer (read_confirm) comes from simulated dialogues: without it "うーん、パスで" to a tag question also dropped the
base game. With 47 more (protests that name nothing, "やっぱり△△がいい"), the reread and the review's rule on another wish
took them from 191 to 218 of 246 and the harmful misreadings from 18 to 10; over 301 conditions that simulated users'
messages were rightly read into, the reread said the opposite once. With 21 more (mostly protests about a
condition that was read right, and what is said after a protest), the side a message speaks on took them from 219 to
238 of 267 and the harmful misreadings from 25 to 11; on 96 messages written apart from the prompt 88 and then 90 were
read right. With 13 more (protests while a question is on the screen, answers that sound like one), whom a message
speaks to took them from 244 to 249 of 280 and the harmful misreadings from 17 to 11, and changed none of 256 replayed
turns of simulated users. With 14 more (budgets), reading the budget apart took them from 254 to 266 of 294 (harmful:
18 to 12). Of 325 messages about money written apart from the prompts, 302 instead of 228 left the right budget, and 9
instead of 50 one the wrong way round; of the 146 whose texts were never looked at, 134 instead of 107, and 8 instead
of 21. With 13 more (complaints about the budget), what the user said before took them from 273 to 278 of 307 (harmful:
17 to 12). Of 199 such messages written apart from the prompts, 187 instead of 145 left the right budget, and 4 instead
of 24 a wrong one; of the 93 whose texts were never looked at, 85 instead of 70, and 4 instead of 10. With 12 more
(irony about money, and look-alikes that mean what they say), the check took them from 286 to 290 of 319 (harmful: 16
to 12). Of 175 such messages written apart from the prompts, 146 instead of 125 left the right budget, and 22 instead of
36 a wrong one; of the 87 whose texts were never looked at, 73 instead of 60, and 12 instead of 19.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

from pydantic import ValidationError

from . import chat_nlu as nlu
from .chat_questioner import PRICE_BANDS, price_key
from .chat_state import MAX_RECENT, ChatState, Offer, RecentAnswer, RecentRead, TurnUpdate, apply_update
from .models import Lang

Complete = Callable[[list[dict], dict], dict]  # (messages, JSON schema) -> parsed JSON, as in chat_nlu.py

# each ledger item's status after the message, as the LLM writes it (the present status first), and what it means
STATUS = {"include": ["want", "avoid", "drop"], "exclude": ["avoid", "want", "drop"],
          "anchor": ["keep", "drop"], "max_price": ["keep", "drop"], "min_price": ["keep", "drop"]}
VERDICT_OF = {"include": {"want": "keep", "avoid": "reverse", "drop": "remove"},
              "exclude": {"avoid": "keep", "want": "reverse", "drop": "remove"},
              "anchor": {"keep": "keep", "drop": "remove"}, "max_price": {"keep": "keep", "drop": "remove"},
              "min_price": {"keep": "keep", "drop": "remove"}}
TAG_ANSWERS = ["unanswered", "want", "avoid", "either"]
PRICE_ANSWERS = ["unanswered", "yes", "no", "either"]
ANSWER_OF = {"unanswered": "none", "want": "yes", "avoid": "no", "yes": "yes", "no": "no", "either": "either"}
ANSWER_TO_BUTTON = {"yes": "yes", "no": "no", "either": "no_preference"}
BUTTON_TO_ANSWER = {button: answer for answer, button in ANSWER_TO_BUTTON.items()}

# The engine's guards: each change needs evidence, and without it nothing changes. Module constants, so that tests
# and the evaluation can turn one off.
GROUNDED_MENTIONS = True  # a mention counts only if its words (or its English rendering) are in the message
ANSWER_NEEDS_QUOTE = True  # an answer needs the words it was given in, copied from the message (_quote_answers)
PRICE_CONFLICT_NO_CHANGE = True  # the question's own amount stated against the answer: price unchanged
STATED_DISLIKE_TURNS_ROUND = True  # "ホラーは避けたい" about a wanted condition avoids it, though the second look says drop
MENTION_FLIP_NEEDS_VERDICT = True  # a new mention turns an existing key round only if the item's verdict agrees
WITHDRAWAL_IS_NO_OPPOSITE = True  # the words that take a condition back do not also exclude a tag near it
NUMBER_WORD_NAMES = True  # a 2-letter word with a digit ("2d", "4x") of an item's label names it, as a whole word
CONFIRM_EXCLUSIONS = True  # a newly read exclusion is confirmed too
REREAD = True  # the user's own words are read again, alone, before a condition changes
ONE_NAME_ONE_TAG = True  # "Single-player" and "Singleplayer" are one condition
TRIES = 2  # each call of this module, and one more when its output was no JSON object


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def grounded(text: str, english: str, message: str) -> bool:
    """Whether a mention's words are in the message: its text or its English rendering as written (NFKC,
    lowercased, spaces ignored), or for Japanese text two letters running in a row (the model writes "グロテスク"
    for "グロい"); a mention the model made up from the history or the question is not."""
    plain = re.sub(r"\s+", "", _plain(message))
    for words in (text, english):
        w = re.sub(r"\s+", "", _plain(words or ""))
        if w and w in plain:
            return True
    w = re.sub(r"\s+", "", _plain(text or ""))
    runs = re.findall(r"[\u3040-\u30ff\u4e00-\u9fffー]+", w)
    return any(run[i:i + 2] in plain for run in runs for i in range(len(run) - 1))


# The review's system prompt, as the dev set and the simulation measured it.
REVIEW_PROMPT = """あなたはゲーム推薦の対話で、ユーザの最新の発言のあと、検索条件がどうなるべきかを判断する係です。
これまでの会話、いまの条件の一覧（c0, c1, …）、画面で質問中のもの（q）、最新の発言を渡します。最新の発言を会話の流れの中で理解してください。肯定でも否定でも、遠回しでも、反語や言い直しでも、ユーザが本当に言いたいことで判断します。

出力（JSON）:
meaning: ユーザが最新の発言で言いたいことを、会話を踏まえて短く1文で。
c0, c1, …: いまの条件それぞれの、最新の発言のあとの状態。
  タグや会社の条件: "want"（欲しい）/ "avoid"（避ける）/ "drop"（どちらでもない。条件から外す）
  基準のゲーム・予算の条件: "keep"（そのまま）/ "drop"（外す）
  ほとんどの発言では、いまの状態のまま（欲しい→"want"、避ける→"avoid"、ゲーム・予算→"keep"）。
q_words: 最新の発言のうち、質問中のものについて答えている部分を、そのまま書き抜く（質問があるときだけ）。質問中のものに触れていなければ ""。いまの条件や新しい条件だけの話、読み違いの指摘、雑談は ""。
q: 質問中のものへの答え（質問があるときだけ）。
  "unanswered" = 最新の発言は、質問中のもの自体については言っていない（別のものの話、読み違いの指摘、雑談）。q_words が "" なら必ずこれ
  "want" = それが欲しい・それでいい / "avoid" = 要らない・避けたい / "either" = どちらでもいい・こだわらない
  予算の質問では: "unanswered" / "yes"（その金額以下でいい）/ "no"（その金額より高くてもいい・安すぎるのは嫌）/ "either"（値段は気にしない）
mentions: 最新の発言で新しく出た条件だけ（いまの条件や質問中のものは書かない）。1つの言葉につき1件。
  text: 発言の中の言葉（短く）
  kind: "tag"（ジャンル、遊び方、雰囲気、題材、視点、人数、長さ、難しさなど）/ "game"（ゲームのタイトル）/ "studio"（開発会社）/ "other"（タグで表せない希望）
  polarity: 欲しいなら "include"、避けたいなら "exclude"
  english: 必ず書く。tag は Steam のタグ名、game は正式な英語タイトル（続編なら何作目かも）、studio は英語の会社名、other は ""。会話から指しているものがわかるときはそれを書く。
relation: 新しく出たゲームとの関係。"similar"（似たもの）/ "same_developer"（同じ開発会社の作品）/ "co_played"（そのゲームを遊ぶ人がほかに遊ぶもの）/ null
max_price / min_price: 最新の発言が言った価格の上限 / 下限の金額。言っていなければ null。「無料」「タダ」は max_price 0。
currency: "USD"（ドル）/ "JPY"（円）/ null

規則:
- いまの条件それぞれを、もとになったユーザの言葉と比べる。ユーザが言ったものと別のものになっていたり、逆になっていたりしたら、読み違い。
- 読み違いの指摘（「？」「え？」「なんで〇〇？」「〇〇って言ったよね」など）: ユーザが避けたいと言ったのに「欲しい」になっている条件は "avoid"。ユーザが言っていない条件は "drop"。
- "avoid" と "want" の入れ替えは、ユーザがそのもの自体を避けたい・欲しいとはっきり言ったときだけ。そのときは mentions にもその言葉を新しい向き（polarity）で書く。そうでなければ "drop" か、いまの状態のまま。
- 「〇〇じゃなくて△△」: 〇〇は "drop"（嫌いと言っていなければ "avoid" にしない）。△△は mentions に入れる。
- 取り消した（「〇〇じゃなくてもいい」「〇〇はもういいや」「やっぱり〇〇はなしで」）: その条件は "drop"。
- 別の希望に変えた（「やっぱり△△がいい」「△△のほうがいい」「△△にする」）: △△は欲しいものなので、mentions に "include" で書く。いまの条件のうち、△△と両立しないものはどれも "drop"、両立するものはそのまま。
- 同じことの言い直しは、いまの状態のまま。mentions にも書かない。
- 二重否定: 「嫌いじゃない」「苦手じゃない」は避けない（避ける条件なら "drop"、質問なら "either"）。「〇〇じゃないと嫌」は〇〇が欲しい。「〇〇すぎない」は〇〇を避ける。
- 友達・家族・レビューなど他人の話は、ユーザ自身が欲しい・避けたいと言っている部分だけを条件にする。
- 表示されたゲームについての質問・感想・雑談は、何も変えない。
- 不満（「〇〇ばっかり」「もっと△△なのがいい」）は、欲しいもの・避けたいものを mentions に入れる。
- 予算: 金額を言ったら max_price / min_price に入れる。予算の条件をやめるときは、その条件を "drop"。予算の質問に「その金額以下は安っぽい・安すぎるのは嫌」は "no"、「お金は気にしない」は "either"。
- 新しい条件は、遠回しな言い方でも、発言の中のものを全部 mentions に書く（「〇〇できるやつ」「〇〇な感じ」も）。
- 「ゲーム」「やつ」「おすすめ」のような条件にならない言葉や、価格の言葉は mentions に書かない。
- 「協力プレイ」は english "Co-op"、「ローカル」「ソファで」とあるときだけ "Local Co-Op"、「オンライン」とあるときだけ "Online Co-Op"。

例1:
これまでの会話:
[1] ユーザ: 「戦略ゲームで、リアルタイムのは苦手」
    システムの読み取り: 欲しい: ストラテジー、リアルタイム
    システムの質問: 「ファンタジー」がいい？
いまの条件:
c0: 「ストラテジー」いま: 欲しい（[1]の発言「戦略ゲームで、リアルタイムのは苦手」から）
c1: 「リアルタイム」いま: 欲しい（[1]の発言「戦略ゲームで、リアルタイムのは苦手」から）
質問中:
q: 「ファンタジー」がいい？
最新の発言: 「え、リアルタイムは苦手って書いたのに。あと歴史ものがいいな」
出力: {"meaning": "リアルタイムは避けたい（読み違いの指摘）。歴史ものが欲しい", "c0": "want", "c1": "avoid", "q_words": "", "q": "unanswered", "mentions": [{"text": "リアルタイム", "kind": "tag", "polarity": "exclude", "english": "RTS"}, {"text": "歴史もの", "kind": "tag", "polarity": "include", "english": "Historical"}], "relation": null, "max_price": null, "min_price": null, "currency": null}

例2:
これまでの会話:
[1] ユーザ: 「レースゲームで10ドルまで」
    システムの読み取り: 欲しい: レース / 予算: $10 以下
    システムの質問: 「オンライン対戦」がいい？
いまの条件:
c0: 「レース」いま: 欲しい（[1]の発言「レースゲームで10ドルまで」から）
c1: 予算: $10 以下（[1]の発言「レースゲームで10ドルまで」から）
質問中:
q: 「オンライン対戦」がいい？
最新の発言: 「対戦はしないかな。値段はやっぱ気にしなくていいや」
出力: {"meaning": "オンライン対戦は要らない。予算の条件はやめる", "c0": "want", "c1": "drop", "q_words": "対戦はしないかな", "q": "avoid", "mentions": [], "relation": null, "max_price": null, "min_price": null, "currency": null}

例3:
これまでの会話:
[1] ユーザ: 「パズルゲームがいい」
    システムの読み取り: 欲しい: パズル
    システムの質問: 「かわいい」がいい？
いまの条件:
c0: 「パズル」いま: 欲しい（[1]の発言「パズルゲームがいい」から）
質問中:
q: 「かわいい」がいい？
最新の発言: 「2番目のやつ前にやったことあるわ」
出力: {"meaning": "表示されたゲームの感想で、条件は変わらない", "c0": "want", "q_words": "", "q": "unanswered", "mentions": [], "relation": null, "max_price": null, "min_price": null, "currency": null}"""


# The second look's system prompt: two yes / no questions about each condition the review would change, with the words
# that show it. (Asked as one choice of three, the model takes "I never asked for it" for "I dislike it".)
OFFER_REPLY_PROMPT = """システムがユーザに提案をしました。ユーザの返事が、その提案を受け入れたのか、断ったのかを判断します。

reply:
- "accept": 提案どおりにしてほしい（「うん」「それでお願い」「いいね」）。提案の中身と同じ希望を、自分の言葉で言うのもこれ（「昼のゲームだけに絞る？」に「明るい時間のがいい」）
- "decline": 提案どおりにしなくていい、いまのままでいい（「いいえ」「ううん」「やめとく」「遠慮します」「大丈夫です」「いや、いいです」「いらない」）
- "other": 提案への返事ではない（別の希望、質問、感想）

返事に別の希望が続いていても、提案への返事の部分で判断します。

出力: {"reply": "..."}"""
OFFER_REPLIES = ["accept", "decline", "other"]
OFFER_REPLY_SCHEMA = {"type": "object", "properties": {"reply": {"type": "string", "enum": OFFER_REPLIES}},
                      "required": ["reply"]}

# The reread's system prompt: one message on its own, and what the system read from it.
REREAD_PROMPT = """ゲームを探している人の発言と、システムがそこから読み取ったもの（ジャンル、遊び方、雰囲気など。p0, p1, …）を渡します。それぞれについて、その人がそれを求めているのか、避けたいのかを、発言だけから判断します。システムは求めているのか避けたいのかを逆に読むことがあるので、発言をよく読んでください。

stance:
- "want": それを求めている。ゲームの特徴として挙げただけのときも、それがないと困ると言うときも同じ（「〇〇のゲーム」「〇〇っぽいの」「〇〇がないと始まらない」）
- "avoid": それを避けたい、苦手、合わない、いらない、もう十分、それ以外がいい、それ抜きがいい
- "none": 発言はそれとは別のものの話で、それについては何も言っていない。または、嫌ではない、あってもかまわない、と言っているだけ

それの名前が出てこなくても、同じことを別の言葉で言っていれば、その言葉で判断します。1つの発言の中で、あるものは求め、別のものは避けていることもあります。
words: 判断のもとになった部分を、発言からそのまま書き抜く。なければ ""。

例:
- 「釣りは眠くなるんだよなあ」と「釣り」→ {"words": "眠くなるんだよなあ", "stance": "avoid"}
- 「釣り抜きの田舎暮らし」と「釣り」→ {"words": "釣り抜き", "stance": "avoid"}。「田舎暮らし」→ {"words": "田舎暮らし", "stance": "want"}
- 「釣り以外のスポーツ」と「スポーツ」→ {"words": "スポーツ", "stance": "want"}。「釣り」→ {"words": "釣り以外", "stance": "avoid"}
- 「釣りができなきゃ買わない」と「釣り」→ {"words": "できなきゃ買わない", "stance": "want"}
- 「魚をとってのんびり暮らすの」と「釣り」→ {"words": "魚をとって", "stance": "want"}
- 「お城が出てくるやつ」と「釣り」→ {"words": "", "stance": "none"}
- 「釣りが嫌とは言ってない」と「釣り」→ {"words": "嫌とは言ってない", "stance": "none"}
- 「景色がよければ釣りもありかな」と「釣り」→ {"words": "釣りもありかな", "stance": "none"}"""

# Asked alone, like an offer's reply: whether a message objects to how the system took an earlier one.
OBJECTION_PROMPT = """ゲームを探しているユーザと、条件を聞き取るシステムの会話です。ユーザの最新の発言が、システムの受け取り方に対する指摘・文句・聞き返しかどうかを答えてください。

objects:
- "yes": 受け取り方が違う、そうは言っていない、前に言ったことと逆だ、ちゃんと読んでほしい、と伝えている。質問の形（「〇〇なんて言った？」「なんで〇〇？」「意味わかる？」）や、前に言ったことをくり返して分からせようとする言い方も同じ
- "no": システムの質問への答え、新しい希望、気が変わったこと、感想、雑談。同じ希望をふつうに言い直しただけのときも同じ"""
OBJECTION_SCHEMA = {"type": "object", "properties": {"objects": {"type": "string", "enum": ["yes", "no"]}},
                    "required": ["objects"]}

# Whom a message speaks to while a question is on the screen: the review takes "え、逆なんだけど" for a no to the budget it
# asked about. (Put into a plain sentence first, as in SIDE_PROMPT, the message takes on the words of the question.)
ADDRESS_PROMPT = """ゲームを探しているユーザと、条件を聞き取るシステムの会話です。システムが画面で質問を1つしたあとの、ユーザの最新の発言を読みます。

to: 最新の発言は、どちらに向けたものか。
- "question": システムの質問への返事。短い返事（「うん」「いらない」「それはちょっと」「微妙」「どっちでも」）、聞き返しや文句の形の返事（「え、いらないけど」「なんで？興味ないよ」）も、質問されたものについて言っているならこれ
- "reading": システムの受け取り方に向けた、違う・逆だ・そうは言っていない・前に言ったとおりだ、という指摘。質問されたものではなく、いまの条件のものについて言っているときもこれ
- "both": 質問への返事と、受け取り方への指摘の両方
- "other": 新しい希望、感想、雑談"""
ADDRESSED = ["question", "reading", "both", "other"]

# Which of the conditions, or the asked thing (q), a message is about, in whatever words ("怖いの" of horror). Without the
# asked thing in the list, "重たいのは疲れる" to "Dark?" went to the nearest condition. Asked for the words first, the model
# finds only the names.
TOPIC_PROMPT = """ゲームを探しているユーザの発言が、一覧のどれのことを言っているのかを選びます。

about: 一覧の記号を1つ。別の言葉で言っていても、同じもののことならそれ（「釣り」のことを「魚とるやつ」と言うなど）。好き・嫌い、欲しい・要らないのどちらでもかまいません。「それ」「そういうの」のように何のことか言っていないか、一覧にないものの話なら "none"。"""

# Which side of one thing a message speaks on. Put into a plain sentence first: "インディー嫌だなんて言った？" says that
# indie games are not disliked, and asked without that step the model goes by the word 嫌.
SIDE_PROMPT = """ゲームを探しているユーザの発言と、「あるもの」（ジャンル、遊び方、雰囲気など）を渡します。その発言が、それに賛成の側か、反対の側かを答えてください。

plain: 発言のうち「あるもの」について言いたいことを、ふつうの文に直す。反語や聞き返しは、本当に言いたいことにする（「〇〇なんて言った？」→「〇〇とは言っていない」、「なんで〇〇するの？」→「〇〇しないでほしい」、「〇〇じゃないと嫌」「なんで〇〇じゃないの？」→「〇〇がいい」、「〇〇はいいや」「〇〇じゃなくてもいい」→「〇〇でなくていい」）。
side: plain から判断する。
- "for": それが欲しい、好き、あっていい、嫌ではない、嫌いとは言っていない、外さないでほしい、それがないのは困る
- "against": それは欲しくない、苦手、避けたい、もういい、なくていい、好きとは言っていない、頼んでいない、出さないでほしい、別のもののほうがいい
- "none": どちらでもない。どちらでもいい、もう気にしない、それについての質問、ほかの人の話"""
SIDES = ["for", "against", "none"]
SIDE_SCHEMA = {"type": "object", "properties": {"plain": {"type": "string"}, "side": {"type": "string", "enum": SIDES}},
               "required": ["plain", "side"]}

# Which way a message leans on money. The review hears any no to "$20 or less?" as a wish for dearer games: "高っ",
# "もっと下げて" and "安いのって何回言わせるの" all hid the cheap ones.
MONEY_PROMPT = """ゲームを探しているユーザと、条件を聞き取るシステムの会話です。ユーザの最新の発言から、その人がお金についてどう言っているかを答えてください。

money:
- "less": 安いほうがいい、お金がない、あまり出せない、高いのは無理、その金額でもまだ高い、もっと下げてほしい、高いものばかり出てくるのはおかしい
- "more": もっと出せる、高くてもいい、安いものは嫌・信用できない、安いのに絞らないでほしい
- "any": 値段は気にしない、いくらでもいい、決めていない
- "ok": 質問された金額でいい、とだけ答えている（「うん」「それで」「大丈夫」）
- "other": 理由を言わない、ただの断り（「いいえ」「ううん」「それはちょっと」「違う」）。または、お金以外の話"""
MONEY = ["less", "more", "any", "ok", "other"]  # "ok" only with a budget question on the screen

# Whether a message complains about the budget. Which way it leans is asked apart: asked for both at once, the model took
# "10ドル以下なんて頼んだっけ？" for a wish that was said before.
TONE_PROMPT = """ゲームを探しているユーザと、条件を聞き取るシステムの会話です。ユーザの最新の発言が、予算についての文句なのか、予算をいま変えようとしているのか、それ以外なのかを答えてください。

tone:
- "complains": 予算の受け取り方への文句や聞き返し。もう言った、そうは言っていない、頼んでいない、なぜ安いのに絞るのか、なぜ高いのを出すのか、誰がそんなに出すと言ったのか、勝手に決めないでほしい
- "changes": 予算を変える。気が変わった、やっぱり、もういい、忘れて、お金が入った、これからは高くてもいい
- "other": どちらでもない。システムの質問への返事（「うん」「いや」「もっと安く」「もっと出せる」）、予算とは別の話"""
TONES = ["complains", "changes", "other"]
CHEAP_GAMES = ["安いゲーム", "cheap games"]  # what the user's own messages are read for (REREAD_PROMPT)
PRICE_QUESTIONS = [price_key(band) for band in PRICE_BANDS]

# Whether an amount the message writes is the most or the least to pay: the review gives "10ドル以上" as the most too.
LIMIT_PROMPT = """ゲームを探しているユーザの発言に、金額が出てきます。その金額が、払う上限なのか、下限なのかを答えてください。

limit:
- "at_most": 上限。その金額まで、以下、未満、くらい。その金額なら出せる。その金額では高い、出せない
- "at_least": 下限。その金額以上、超え、より高いもの、最低でもその金額。その金額では安い、足りない
- "none": 払う金額の話ではない"""
LIMITS = ["at_most", "at_least", "none"]

# What a message says of an amount, asked before that amount becomes the least to pay. LIMIT_PROMPT alone takes
# "5ドルですら悩む" and "40ドルでも出すから" for a lower limit, which hides the cheap games; this one alone "無料がいい".
AMOUNT_PROMPT = """ゲームを探しているユーザの発言に、金額が出てきます。その人がその金額をどう言っているかを答えてください。

amount:
- "too_much": 高い、出せない、もったいない
- "at_most": その額まで、以下、未満、より安いもの、くらいを頼んでいる
- "can_pay": その額でもかまわない。出せる、出してもいい、足してもいい、それ以上でもいい
- "too_little": 安すぎる、足りない、安っぽい、信用できない。その額以下、未満、より安いものはいらない、外してほしい
- "minimum": その額以上、その額から、超え、over、より高いものを頼んでいる
- "other": 払う金額の話ではない"""
AMOUNTS = {"too_much": "at_most", "at_most": "at_most", "can_pay": "can_pay",
           "too_little": "at_least", "minimum": "at_least", "other": "none"}

# Two checks before the budget changes, on the message alone. The questions above take irony at its word: "勝手に10ドル以下に
# されてて草" set $10, "高いのでもいいって言ったっけ" and "金持ちに見えるんだ、へえ" lifted the limit. Asked with the conversation in view,
# or for everything a message does to the budget at once, the model hears a wish in nearly each of them.
DECIDED_PROMPT = """ゲームを探しているユーザの発言に、金額が出てきます。その金額を予算に決めたのは誰かを答えてください。

decided_by:
- "self": 本人。その金額まで、またはその金額以上にしてほしい、その金額しか出せないと、自分から言っている
- "system": 本人ではない。システムがそう決めた、そう思い込んでいる、と本人が驚いたり、呆れたり、文句や冗談を言ったりしている
- "other": 予算の話ではない"""
DECIDED_BY = ["self", "system", "other"]
DEAR_PROMPT = """ゲームを探しているユーザの発言を読んで、その人が高いゲームを買ってもいいと思っているかを答えてください。皮肉や反語（「…に見える？」）は、言葉どおりではなく本心で判断します。

dear:
- "yes": 高くてもいい、もっと出せる、値段は気にしない
- "never_said": 高くてもいいなんて言っていない、いつそう言ったのか、と聞き返している
- "no": 高いのは買いたくない、出せない。高いものを出されて困っている、呆れている
- "unsaid": どれでもない"""
DEAR = ["yes", "never_said", "no", "unsaid"]
MONEY_WORDS = (r"[一二三四五六七八九十百千万]\s*(?:円|ドル)|ワンコイン|無料|タダ|\bfree\b|"
               r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty|sixty|"
               r"seventy|eighty|ninety|hundred)\b.*\b(?:dollars?|bucks?)\b")
AMOUNT_DIGITS = r"\d[\d,.]*(?=\s*(?:円|ドル|dollars?|bucks?|yen|jpy|usd|\$))|(?<=[$¥])\s*\d[\d,.]*"
# a number (not that of "3D"), or an amount in words, which can be that there is no price at all
WRITTEN_AMOUNT = re.compile(r"\d(?!\.?\d*d(?![a-z]))|" + MONEY_WORDS)
AMOUNT_WORDS = re.compile(AMOUNT_DIGITS)
FREE_WORDS = re.compile(r"無料|タダ|\bfree\b")
MONEY_AMOUNT = re.compile(AMOUNT_DIGITS + "|" + MONEY_WORDS)  # not "5人" or "10分"

CONFIRM_PROMPT = """ゲームを探しているユーザとシステムの会話です。システムはユーザの言葉から条件を読み取って覚えますが、読み違えることがあります。
条件ごとに、ユーザ本人の気持ちについての質問に答えてください。根拠はユーザ自身の言葉だけです。システムの読み取りや質問は根拠になりません。

タグや会社の条件:
dislike_words: ユーザが、それが嫌い・苦手・疲れる・合わない・避けたいという気持ちを言った言葉を、そのまま書き抜く（前の発言でも最新の発言でもよい）。「頼んでいない」「言っていない」「なぜ入っているのか」「もういい」「こだわらない」は嫌いという意味ではないので、書き抜かない。なければ ""。
dislikes: それが嫌い・避けたいという気持ちが、いまもあるか。"yes" / "no"
withdraw_words: 最新の発言のうち、それをもう求めていないとわかる部分（頼んでいない、こだわらない、やめる、両立しない別の希望）を、そのまま書き抜く。最新の発言がそれと関係なければ ""。
wants: それを、いまも欲しがっているか。"yes" / "no"
  "yes" = 欲しいと言った。または、前に欲しいと言っていて、最新の発言はそれと関係がないか、両立する。
  "no" = 頼んでいない、もうこだわらない、または気が変わって、最新の発言の希望と両立しなくなった。

基準のゲーム:
withdraw_words: 最新の発言のうち、そのゲームはもういい、別のゲームや別の好みに乗り換えたとわかる部分を、そのまま書き抜く。なければ ""。
wants: そのゲームに関係するものを、いまも探しているか。withdraw_words が "" なら "yes"。

予算の条件:
withdraw_words: 最新の発言のうち、お金をもっと出せる、値段は気にしない、その予算ではないとわかる部分を、そのまま書き抜く。お金の話でなければ ""。
wants: その予算の条件は、いまも必要か。withdraw_words が "" なら "yes"。

例（釣りのゲームを頼んだ人の会話で）:
- 「音ゲーなんて頼んだっけ」→ 音ゲー: dislike_words "", dislikes "no", withdraw_words "音ゲーなんて頼んだっけ", wants "no"
- 前に「将棋は眠くなる」、最新が「眠くなるんだってば」→ 将棋: dislike_words "将棋は眠くなる", dislikes "yes", withdraw_words "", wants "no"
- 「やっぱり体を動かすのがいい」→ 釣り: dislike_words "", dislikes "no", withdraw_words "やっぱり体を動かすのがいい", wants "no"
- 「絵もきれいだといいな」→ 釣り: dislike_words "", dislikes "no", withdraw_words "", wants "yes\""""

RELATION_WORDS = {
    "ja": {"similar": "{name} に似たもの", "same_developer": "{name} と同じ開発元", "co_played": "{name} を遊ぶ人が遊ぶもの"},
    "en": {"similar": "like {name}", "same_developer": "by the developer of {name}",
           "co_played": "played by players of {name}"},
}


@dataclass
class Item:
    id: str
    kind: str  # include / exclude / anchor / max_price / min_price
    value: str | float
    text: str
    labels: list[str] = field(default_factory=list)  # its names (ja, en), to see whether a message names it
    pressed: bool = False  # of a price: a button put it there
    # the typed messages it was read from (none for a button, or for an answer to a question)
    origin: tuple[str, ...] = ()


def same_words(text: str, labels: list[str]) -> bool:
    """Whether a mention is about the item with these names: its words are part of a name or a name is part of them
    ("マルチプレイ" of "オンラインマルチプレイ", "格闘縛り" and "格闘")."""
    words = re.sub(r"\s+", "", _plain(text))
    names = [re.sub(r"\s+", "", _plain(label)) for label in labels]
    return len(words) >= 2 and any(len(name) >= 2 and (words in name or name in words) for name in names)


def names_item(labels: list[str], message: str) -> bool:
    """Whether the message carries a word of one of the item's names (a word of 3+ letters, or a name of 2+
    letters in kana / kanji, written as one word): "online" of "Online Co-Op", "SKSE" of "... (SKSE)". With
    NUMBER_WORD_NAMES also a 2-letter word with a digit, as a word of its own: "2D", "4X" (not the "2d" of
    "12d")."""
    text = _plain(message)
    for label in labels:
        for word in re.findall(r"[a-z0-9][a-z0-9.+-]*|[\u3040-\u30ff\u4e00-\u9fffー]+", _plain(label)):
            if (len(word) >= 3 or (len(word) >= 2 and not word.isascii())) and word in text:
                return True
            if NUMBER_WORD_NAMES and len(word) == 2 and word.isascii() and re.search(r"\d", word) and \
                    re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text):
                return True
    return False


@dataclass
class Review:
    meaning: str = ""
    answer: str = "none"
    quote: str = ""  # the words of the message that answer the question, as the LLM copied them
    verdicts: dict[str, str] = field(default_factory=dict)
    mentions: list[nlu.Mention] = field(default_factory=list)
    relation: str | None = None
    max_price: float | None = None
    min_price: float | None = None
    currency: str | None = None
    no_budget_questions: bool = False  # the message complains about the budget: it is not asked about again
    budget_settled: bool = False  # the prices are those of ContextReader._budget, not amounts the review read
    filled: bool = False  # the answer is that of ContextReader._budget: the review heard none
    restored: float | None = None  # an earlier upper limit that takes the place of one nobody asked for


# ---- the context the review sees ----

def _label(names, key: str, lang: str) -> str:
    return names.attribute(key, lang)["label"]


def _price_text(kind: str, amount: float, lang: str) -> str:
    if lang == "en":
        return f"budget: at most ${amount:g}" if kind == "max_price" else f"budget: more than ${amount:g}"
    return f"予算: ${amount:g} 以下" if kind == "max_price" else f"予算: ${amount:g} より上"


def question_text(names, key: str | None, lang: str, offer: Offer | dict | None = None) -> str:
    """The question on screen, with what each answer means; the part before "（" is the question alone. `offer` when it
    offers `key` in place of words the graph has no tag for: a no then leaves the conditions as they are."""
    if not key:
        return ""
    if offer is not None:
        offer = Offer.model_validate(offer)
        label, words = _label(names, key, lang), offer.words.replace("（", "(")
        ask, yes = (f"「{label}」のゲームだけに絞る", "絞る") if offer.side == "include" else \
            (f"「{label}」のゲームを外す", "外す")
        # the reason comes last: put first, qwen3.5:9b read "いや、いいです" as a yes
        return f"{ask}？（yes = {yes} / no = 断る。「{words}」に合うタグがないので、その代わり）"
    if key.startswith("price:"):
        amount = float(key.split(":", 1)[1])
        return f"予算は ${amount:g} 以下がいい？（yes = ${amount:g} 以下にする / no = ${amount:g} より高いものにする）"
    label = _label(names, key, lang)
    return f"「{label}」がいい？（yes = 条件に入れる / no = 避ける）"


def _read_text(read: dict, names, lang: str) -> str:
    parts = []
    if read.get("include"):
        parts.append("欲しい: " + "、".join(_label(names, k, lang) for k in read["include"]))
    if read.get("exclude"):
        parts.append("避ける: " + "、".join(_label(names, k, lang) for k in read["exclude"]))
    for appid in read.get("anchors") or []:
        relation = read.get("relation") or "similar"
        parts.append("基準のゲーム: " + RELATION_WORDS["ja"][relation].format(name=names.game(str(appid))["name"]))
    for kind in ("max_price", "min_price"):
        if read.get(kind) is not None:
            parts.append(_price_text(kind, float(read[kind]), "ja"))
    return " / ".join(parts) or "（条件なし）"


def ledger(state: ChatState, names, lang: str, history: list[dict]) -> list[Item]:
    """The state's conditions as numbered items, each with where it came from (the latest turn that put it)."""

    def origin(test) -> tuple[str, tuple[str, ...]]:
        """Where the item came from, as written in the ledger, and the messages it was read from: the latest first,
        up to a button or an answer that put it there."""
        where, sources = "", []
        for number in range(len(history), 0, -1):
            turn = history[number - 1]
            found = test(turn)
            if not found:
                continue
            words = f"「{turn['user']}」" if turn.get("user") else ""
            where = where or f"（[{number}]の{found.replace('発言', '発言' + words, 1)}）"
            if found != "発言から" or not turn.get("user"):
                break
            sources.append(turn["user"])
        return where, tuple(sources)

    def from_turn(key: str, side: str):
        def test(turn):
            button = turn.get("button") or {}
            if button.get("key") == key:
                return "ボタンの答え" if not turn.get("user") else "発言を質問への答えとして"
            if key in ((turn.get("read") or {}).get(side) or []):
                return "発言から" if turn.get("user") else "ボタンの答え"
            return None
        return test

    items: list[Item] = []
    for key in state.include:
        where, source = origin(from_turn(key, "include"))
        items.append(Item("", "include", key, f"「{_label(names, key, lang)}」いま: 欲しい" + where, origin=source))
    for key in state.exclude:
        where, source = origin(from_turn(key, "exclude"))
        items.append(Item("", "exclude", key, f"「{_label(names, key, lang)}」いま: 避ける" + where, origin=source))
    for appid in state.anchors:
        relation = state.relation or "similar"
        text = "基準のゲーム: " + RELATION_WORDS["ja"][relation].format(name=names.game(appid)["name"])
        where, source = origin(lambda turn, a=appid: "発言から" if a in [
            str(x) for x in (turn.get("read") or {}).get("anchors") or []] else None)
        items.append(Item("", "anchor", appid, text + where, origin=source))
    for kind in ("max_price", "min_price"):
        amount = getattr(state, kind)
        if amount is not None:
            def test(turn, kind=kind, amount=amount):
                read = turn.get("read") or {}
                if read.get(kind) is not None and float(read[kind]) == float(amount):
                    button = turn.get("button") or {}
                    if str(button.get("key", "")).startswith("price:"):
                        return "ボタンの答え" if not turn.get("user") else "発言を質問への答えとして"
                    return "発言から"
                return None
            where = origin(test)[0]
            items.append(Item("", kind, float(amount), _price_text(kind, float(amount), "ja") + where,
                              pressed="ボタンの答え" in where))
    for number, item in enumerate(items):
        item.id = f"c{number}"
        if item.kind in ("include", "exclude"):
            item.labels = [_label(names, item.value, "ja"), _label(names, item.value, "en")]
        elif item.kind == "anchor":
            item.labels = [names.game(item.value)["name"]]
    return items


def render(history: list[dict], items: list[Item], pending: str | None, message: str, names, lang: str,
           offer: Offer | None = None) -> str:
    """The review's user message: the last turns, the ledger, the question on screen and the message."""
    lines = ["これまでの会話:"]
    recent = history[-MAX_RECENT:]
    offset = len(history) - len(recent)
    if not recent:
        lines.append("（なし）")
    for number, turn in enumerate(recent, offset + 1):
        button = turn.get("button")
        if turn.get("user"):
            line = f"[{number}] ユーザ: 「{turn['user']}」"
            if button:
                answer = {"yes": "はい", "no": "いいえ", "no_preference": "どちらでも"}[button["answer"]]
                line += f"（画面はこれを「{question_text(names, button['key'], lang).split('（')[0]}」への「{answer}」として扱った）"
            lines.append(line)
        elif button:
            answer = {"yes": "はい", "no": "いいえ", "no_preference": "どちらでも"}[button["answer"]]
            lines.append(f"[{number}] ユーザ: （ボタン）「{question_text(names, button['key'], lang).split('（')[0]}」に「{answer}」")
        lines.append("    システムの読み取り: " + _read_text(turn.get("read") or {}, names, lang))
        if turn.get("asked"):
            lines.append("    システムの質問: " + question_text(names, turn["asked"], lang, turn.get("offer")).split("（")[0])
    lines.append("いまの条件:")
    lines += [f"{item.id}: {item.text}" for item in items] or ["（なし）"]
    if pending:
        lines.append("質問中:")
        lines.append("q: " + question_text(names, pending, lang, offer))
    lines.append(f"最新の発言: 「{message}」")
    return "\n".join(lines)


def review_schema(items: list[Item], pending: str | None, offer: Offer | None = None) -> dict:
    """The review's output format for the turn: every field required, the ledger and q as closed enums. An offer is
    answered with yes / no, as the budget question is: a no to it does not say that the user avoids the tag."""
    props: dict = {"meaning": {"type": "string"}}
    for item in items:
        props[item.id] = {"type": "string", "enum": STATUS[item.kind]}
    if pending:
        props["q_words"] = {"type": "string"}  # before q: the words first, then what they answer
        props["q"] = {"type": "string", "enum": PRICE_ANSWERS if offer or pending.startswith("price:") else TAG_ANSWERS}
    props["mentions"] = {"type": "array", "maxItems": nlu.MAX_MENTIONS, "items": {
        "type": "object", "required": ["text", "kind", "polarity", "english"], "properties": {
            "text": {"type": "string"}, "kind": {"type": "string", "enum": ["tag", "game", "studio", "other"]},
            "polarity": {"type": "string", "enum": ["include", "exclude"]}, "english": {"type": "string"}}}}
    props["relation"] = {"anyOf": [{"type": "string", "enum": ["similar", "same_developer", "co_played"]},
                                   {"type": "null"}]}
    props["max_price"] = {"anyOf": [{"type": "number", "minimum": 0}, {"type": "null"}]}
    props["min_price"] = {"anyOf": [{"type": "number", "minimum": 0}, {"type": "null"}]}
    props["currency"] = {"anyOf": [{"type": "string", "enum": ["USD", "JPY"]}, {"type": "null"}]}
    return {"type": "object", "properties": props, "required": list(props)}


def read_review(raw, items: list[Item], pending: str | None, offer: Offer | None = None) -> Review | None:
    """The review, field by field; None when the output is not an object (the turn then changes nothing). A field
    that is missing or not one of its values keeps the item as it is; `meaning` is for the log only. The answer to an
    offer is turned into one about its tag (Offer.answer), as every other answer is."""
    if not isinstance(raw, dict) or not raw:
        return None
    review = Review(meaning=str(raw.get("meaning") or "")[:300])
    if pending:
        review.answer = ANSWER_OF.get(raw.get("q"), "none")
        if offer and review.answer in ANSWER_TO_BUTTON:
            review.answer = BUTTON_TO_ANSWER[offer.answer(ANSWER_TO_BUTTON[review.answer])]
        review.quote = str(raw.get("q_words") or "")[:300]
    for item in items:
        review.verdicts[item.id] = VERDICT_OF[item.kind].get(raw.get(item.id), "keep")
    for entry in raw.get("mentions") or []:
        try:
            review.mentions.append(nlu.Mention.model_validate(entry))
        except ValidationError:
            continue
    review.mentions = review.mentions[:nlu.MAX_MENTIONS]
    if raw.get("relation") in ("similar", "same_developer", "co_played"):
        review.relation = raw["relation"]
    for name in ("max_price", "min_price"):
        value = raw.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            setattr(review, name, float(value))
    if raw.get("currency") in ("USD", "JPY"):
        review.currency = raw["currency"]
    return review


# ---- turning the review into the state after the turn ----

def _usd(amount: float | None, currency: str | None) -> float | None:
    if amount is None:
        return None
    return round(amount / nlu.JPY_PER_USD, 2) if currency == "JPY" else amount


# an amount of yen as written: "1,000円" (not "1万円" or "千円": those are left to the review)
STATED_YEN = re.compile(r"(\d[\d,]*)\s*(?:円|yen|jpy)")
SAME_AMOUNT = 0.2  # how far off the review's own conversion of a stated amount may be ("2000円" as 14 dollars)


def _written_amount(amount: float | None, message: str, alone: bool) -> float | None:
    """An amount of the review in dollars, taken from the yen the message writes when that is the one it means: the
    nearest, or the only one when the review has a single amount too (`alone`). The review converts yen itself, and
    badly ("1000円" came back as 6.7 yen or 580 yen)."""
    stated = [_usd(float(number.replace(",", "")), "JPY") for number in STATED_YEN.findall(_plain(message))]
    if amount is None or not stated:
        return amount
    nearest = min(stated, key=lambda yen: abs(yen - amount))
    return nearest if len(stated) == 1 and alone or abs(nearest - amount) <= SAME_AMOUNT * nearest else amount


def _money_written(text: str) -> list[tuple[float, str]]:
    """The amounts of money in the (_plain) text, in dollars and as written: digits with a currency."""
    found = []
    for match in AMOUNT_WORDS.finditer(text):
        number = re.search(r"\d+(?:\.\d+)?", match[0])[0]
        yen = re.match(r"\s*(?:円|yen|jpy)", text[match.end():]) or text[:match.start()].endswith("¥")
        found.append((_usd(float(number), "JPY" if yen else "USD"), number + ("円" if yen else "ドル")))
    return found


def _complained_amounts(review: Review, message: str) -> list[tuple[float, str]]:
    """The amounts of the review, in dollars and as written, that a complaint itself writes. The review also gives one
    that was named before ("10ドル以下なんて頼んだっけ？" after "30ドル以下のパズル" came back as 30): the only amount of money in
    the message then takes its place."""
    text = re.sub(r"(?<=\d),(?=\d)", "", _plain(message))
    text = re.sub(r"(\d+(?:\.\d+)?)\s*([千万])", lambda m: str(round(float(m[1]) * (1000 if m[2] == "千" else 10000))), text)
    money, numbers = _money_written(text), re.findall(r"\d+(?:\.\d+)?", text)
    worded = MONEY_AMOUNT.search(AMOUNT_WORDS.sub("", FREE_WORDS.sub("", text)))  # "千円", "ワンコイン"
    written = money + [(_usd(float(number), currency), number + unit) for number in numbers
                       for unit, currency in (("ドル", "USD"), ("円", "JPY"))
                       if not any(name.startswith(number) for _, name in money)]
    stated = [amount for amount in (review.max_price, review.min_price) if amount is not None]
    given = []
    for amount in stated:
        amount = _written_amount(_usd(amount, review.currency), text, len(stated) == 1)
        near = min(written, key=lambda one: abs(one[0] - amount), default=None)
        if near and abs(near[0] - amount) <= SAME_AMOUNT * amount:
            given.append((amount, near[1]))
        elif worded:
            given.append((amount, ""))
        elif FREE_WORDS.search(text) and not numbers:
            given.append((0.0, ""))
        elif len(money) == 1:
            given.append(money[0])
    return given


def _stated_prices(review: Review, state: ChatState, pending: str | None, message: str) \
        -> tuple[float | None, float | None]:
    """The review's maximum and minimum price in dollars, as the message states them (_written_amount). The review also
    takes over the amount of an earlier question the user passed over ("うん" to "only 2D games?" set the budget of the
    question before): an amount that only such a question named is not the message's."""
    amounts = {"max": _usd(review.max_price, review.currency), "min": _usd(review.min_price, review.currency)}
    if review.budget_settled:
        return amounts["max"], amounts["min"]
    held = {"max": state.max_price, "min": state.min_price}
    given = [side for side in amounts if amounts[side] is not None]
    for side in given:
        if amounts[side] != held[side]:
            amounts[side] = _written_amount(amounts[side], message, len(given) == 1)
    if not nlu.is_price(message) and not (pending or "").startswith("price:"):
        # (the turns, not state.asked, which also holds the budgets that are not to be asked about)
        asked = [key for turn in state.recent for key in (turn.asked, turn.button and turn.button.key)]
        earlier = {float(key.split(":", 1)[1]) for key in asked if (key or "").startswith("price:")}
        if any(amounts[side] in earlier for side in given):
            return None, None
    return amounts["max"], amounts["min"]


def _quote_answers(quote: str, pending: str, pending_names: list[str], linked: dict, existing: set[str],
                   message: str) -> bool:
    """Whether the words the review copied as the answer can be one. They must be in the message, must not be
    the words of a new condition other than the question's ("local co-op" is no answer about $20; the extra wish in
    "うん。あとホラーがいい" is not in the quote, so the "うん" stands), and must not be about another number word than
    the question's label ("3Dはやらない" is no answer about 2D)."""
    if not grounded(quote, "", message):
        return False
    words = re.sub(r"\s+", "", _plain(quote))
    if not pending.startswith("price:"):
        if pending in linked["include"] or pending in linked["exclude"] or names_item(pending_names, quote):
            return True
        asked = frozenset().union(*(nlu.number_words(name) for name in pending_names))
        said = nlu.number_words(quote)
        if asked and said and not asked & said:
            return False
    elif nlu.is_price(quote):
        return True
    for link in linked.get("links") or []:
        text = re.sub(r"\s+", "", _plain(link["text"]))
        if link["ids"] and not set(link["ids"]) & (existing | {pending}) and text and (text in words or words in text):
            return False
    return True


def new_exclusions(linked: dict, state: ChatState, pending: str | None, message: str) -> list[Item]:
    """The exclusions the message adds, as items (n0, n1, ...) for the second look."""
    known = set(state.include + state.exclude) | {pending}
    return [Item(f"n{number}", "new", link["ids"][0], f"「{link['text']}」", [link["text"]])
            for number, link in enumerate(linked.get("links") or [])
            if link["polarity"] == "exclude" and link["ids"] and not link["ids"][0].isdigit()
            and not set(link["ids"]) & known and grounded(link["text"], link.get("english", ""), message)]


# what says of the thing before it that it is fine too: "3Dでもいいよ", "ホラーゲームもありかな", "協力も入れて", "ゾンビはやっぱりいてもいい", "グロくてもいいや"; not "ホラーじゃなくて
# もいい" (the thing itself must stand before it), nor "ホラーでもいいなんて言ってない"
FINE_TOO = re.compile(
    r"(ゲーム|系|もの|やつ|の|な)*((は|が)?(やっぱり?|別に|少し|多少|ちょっと)*(いて|あって|出て|出てきて|入って|入ってて)|で|(?<!な)くて)?も(いい|良い|よい|ok|大丈夫|平気|構わない|かまわない|あり(?!ま|え)|アリ|入れて|いれて|追加(?!しな)|欲しい|ほしい"
    r"|やりたい|やってみたい|遊びたい|遊べる)(?!.{0,6}(なんて|とは|って(言|い)|わけ|じゃな|では?な))", re.IGNORECASE)


def fine_too(words: str, message: str) -> bool:
    """Whether the message says right after these words of its own (or with their end) that the thing is fine too."""
    words, message = _plain(words or ""), _plain(message)
    own = FINE_TOO.search(words)
    words = words[:own.start()] if own else words
    if re.search(r"なく(て)?$", words):  # "ホラーじゃなくてもいい", linked as a whole: no need of it
        return False
    return bool(words) and any(FINE_TOO.match(message, found.end()) for found in re.finditer(re.escape(words), message))


def lifted(item: Item, message: str, links: list[dict]) -> bool:
    """Whether the message says, by a name of the excluded thing or the words linked to it, that it is fine after all."""
    words = item.labels + [link["text"] for link in links if item.value in link["ids"]]
    return item.kind == "exclude" and any(fine_too(word, message) for word in words)


WISHED_TOO = re.compile(r"も(入れて|いれて|追加|欲しい|ほしい|やりたい|やってみたい|遊びたい)")


def only_lifted(item: Item, message: str, links: list[dict]) -> bool:
    """Whether it says no more than that: "ホラーでもいいよ" is no wish for horror, "ホラーもやってみたい" is one."""
    return lifted(item, message, links) and not WISHED_TOO.search(_plain(message))


def new_wishes(linked: dict, state: ChatState, pending: str | None, message: str) -> list[str]:
    """The words of the message that wish for something that is neither a condition yet nor the question on screen."""
    known = set(state.include + state.exclude + state.anchors) | {pending}
    return [link["text"] for link in linked.get("links") or []
            if link["polarity"] == "include" and link["ids"] and link["text"] and not set(link["ids"]) & known
            and grounded(link["text"], "", message)]


STANCES = ["want", "avoid", "none"]
PRESENT = {"include": "want", "anchor": "want", "exclude": "avoid"}  # what the words of a condition should say
AGAINST = {"include": "avoid", "anchor": "avoid", "exclude": "want"}
SIDE_OF = {"include": "for", "anchor": "for", "exclude": "against"}  # the side (SIDES) a condition stands on
OTHER_SIDE = {"include": "against", "anchor": "against", "exclude": "for"}


def reread_schema(count: int) -> dict:
    one = {"type": "object", "properties": {"words": {"type": "string"}, "stance": {"type": "string", "enum": STANCES}},
           "required": ["words", "stance"]}
    ids = [f"p{number}" for number in range(count)]
    return {"type": "object", "properties": {i: one for i in ids}, "required": ids}


def reread_text(message: str, labels: list[list[str]]) -> str:
    """The reread's user message: a message of the user and the names (ja, en) of what was read from it."""
    lines = [f"発言: 「{message}」", "読み取ったもの:"]
    for number, (name, *english) in enumerate(labels):
        other = [text for text in english if _plain(text) != _plain(name)]
        lines.append(f"p{number}: {name}" + (f"（{other[0]}）" if other else ""))
    return "\n".join(lines)


def speaks_of(item: Item, message: str, links: list[dict], asked: list[str]) -> bool:
    """Whether the message speaks of the item: a mention was linked to it, or its name is in the words beside those
    of the other mentions and of what was asked (`asked`: its names): "オンライン協力プレイ" does not name co-op.
    Without a mention two kanji of the name in a row will do ("協力できないやつ" of 協力プレイ)."""
    if any(item.value in link["ids"] for link in links):
        return True
    rest = _plain(message)
    kanji = [run[i:i + 2] for label in item.labels for run in re.findall(r"[\u4e00-\u9fff]+", label)
             for i in range(len(run) - 1)]
    if not links and any(pair in rest for pair in kanji):
        return True
    for words in [link["text"] for link in links] + [name for name in asked if name not in item.labels]:
        rest = rest.replace(_plain(words), " ") if words else rest
    return names_item(item.labels, rest)


def objection_text(item: Item, question: list[str], message: str) -> str:
    """The user message of the question whether `message` objects to the reading of `item`; `question` has the label
    of what the system asked last, or nothing."""
    taken = "は避けたい" if item.kind == "exclude" else "が欲しい"
    lines = [f"ユーザの前の発言: 「{text}」" for text in item.origin[:1]]
    lines += [f"システムの受け取り方: 「{item.labels[0]}」{taken}"]
    lines += [f"システムの質問: 「{label}」のゲームがいいですか？" for label in question]
    return "\n".join([*lines, f"ユーザの最新の発言: 「{message}」"])


def price_question(pending: str) -> str:
    """The budget question as the money and the address questions show it."""
    amount = float(pending.split(":", 1)[1])
    return f"予算は ${amount:g} 以下でいいですか？" if amount else "無料のゲームがいいですか？"


def money_text(history: list[dict], items: list[Item], pending: str | None, message: str) -> str:
    """The user message of the question which way `message` leans on money: what the user typed last, the budget that is
    set, the budget question on screen, and the message."""
    typed = [turn["user"] for turn in history if turn.get("user")][-1:]
    held = [_price_text(item.kind, item.value, "ja") for item in items if item.kind.endswith("_price")]
    lines = [f"ユーザの前の発言: 「{text}」" for text in typed]
    lines += [f"システムがいま持っている条件: {'、'.join(held)}"] if held else []
    lines += [f"システムの質問: 「{price_question(pending)}」"] if (pending or "").startswith("price:") else []
    return "\n".join([*lines, f"ユーザの最新の発言: 「{message}」"])


def _since_dropped(turns: list[dict], kind: str) -> list[dict]:
    """The turns after the last one that dropped the limit of this kind (RecentRead.dropped)."""
    last = max((number for number, turn in enumerate(turns) if kind in turn["read"].get("dropped", [])), default=-1)
    return turns[last + 1:]


def choose(complete: Complete, name: str, prompt: str, user: str, values: list[str], info: dict) -> str:
    """The LLM's choice of `values`, "" when the call fails; `info[name]` keeps what came back."""
    schema = {"type": "object", "properties": {name: {"type": "string", "enum": values}}, "required": [name]}
    try:
        raw = complete([{"role": "system", "content": prompt}, {"role": "user", "content": user}], schema)
    except (OSError, ValueError) as error:
        raw = {name: repr(error)}
    info[name] = raw.get(name) if isinstance(raw, dict) else None
    return info[name] if info[name] in values else ""


def limit_of(message: str, complete: Complete, info: dict, amount: str = "") -> str:
    """Whether the amount in the message (`amount`, when it writes several) is the most ("at_most") or the least
    ("at_least") to pay, one the user can pay, or more ("can_pay"), or "none" when it is not about paying; "" when the
    call fails. The least only when both questions say so: it hides every cheaper game."""
    user = f"発言: 「{message}」" + (f"\n金額: {amount}" if amount else "")

    limit = choose(complete, "limit", LIMIT_PROMPT, user, LIMITS, info)
    if limit != "at_least":
        return limit
    return AMOUNTS.get(choose(complete, "amount", AMOUNT_PROMPT, user, list(AMOUNTS), info), "")


# "無料のゲーム", "タダで遊べるやつ": the parser now and then leaves the budget out; not "基本無料", "無料じゃなくてもいい"
FREE_WISH = re.compile(r"(?<!基本)(無料|タダ)(の(?!以外|も)|で(?!な|も|は)|ゲ|がいい|が良い|だけ|$)")
# a yes to paying, as the answer to "$10 or less?": no limit, but no wish for dear games either
PAY_IS_FINE = re.compile(r"((払|はら)っても|(出|だ)しても|お?金(が|は)?かかっても|有料でも|(高|たか)くても)"
                         r"(いい|良い|よい|ok|大丈夫|平気|構わない|かまわない)(?!.{0,4}(なんて|とは|って(言|い)|わけ))", re.IGNORECASE)
# "最初からやり直したい", "条件を全部リセットして": the whole message, so not "最初からやり直せるゲーム"
START_OVER = re.compile(
    r"(やっぱり?|もう一度|もう一回|じゃあ|一旦|いったん|全部|ぜんぶ|条件を?|は|、|\s)*"
    r"((最初|はじめ|初め|一|ゼロ|0)から(やり直|やりなお|選び直|探し直|始め直)(したい|して|す|そう|させて|しで|し)|"
    r"リセット(したい|して|する|しよう|で)?|(start|begin) (over|again)|reset( everything| all)?)"
    r"(ください|下さい|ほしい|欲しい|お願い|おねがい|します|です|ね|よ|な|かな|please|[。.!！\s])*", re.IGNORECASE)

# "10ドルから30ドル", "10~30ドル", "5ドル以上、20ドル以下", "$10-$30", "between 10 and 30 dollars"; not "10ドルから20ドルに上げた"
PRICE_RANGE = re.compile(
    r"(?P<sign>[$¥])?\s*(?P<low>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>円|ドル|dollars?|bucks?|yen|usd|jpy)?\s*"
    r"(?:以上|から|~|〜|-|–|—|\bto\b|\band\b)[、,\s]*(?:\$|¥)?\s*"
    r"(?P<high>\d[\d,]*(?:\.\d+)?)\s*(?P<unit2>円|ドル|dollars?|bucks?|yen|usd|jpy)?"
    r"(?!\d|\s*(?:円|ドル)?\s*に)")


def price_range(message: str) -> tuple[float, float] | None:
    """The least and the most to pay, in dollars, when the message writes them as a range."""
    for found in PRICE_RANGE.finditer(_plain(message)):
        unit = found["unit2"] or found["unit"] or found["sign"]
        low, high = (float(found[side].replace(",", "")) for side in ("low", "high"))
        if unit and low < high:
            currency = "JPY" if unit in ("円", "yen", "jpy", "¥") else "USD"
            return _usd(low, currency), _usd(high, currency)
    return None


def with_limit(message: str, parsed, complete: Complete):
    """A first message's reading (chat_nlu's Parse, which knows only a maximum price) with the amount as the least to
    pay when the message means that ("10ドル以上のRPG"), and without one that the message does not write."""
    text = _plain(message)
    stated = price_range(message)
    if stated:
        return parsed.model_copy(update={"min_price": stated[0] or None, "max_price": stated[1]})
    if parsed.max_price is None and FREE_WISH.search(text):
        return parsed.model_copy(update={"max_price": 0})
    if parsed.max_price is not None and not WRITTEN_AMOUNT.search(text):  # "安めのパズル" came back as 500 yen
        return parsed.model_copy(update={"max_price": None})
    if len(set(AMOUNT_WORDS.findall(text))) > 1:  # the parser read the most to pay
        return parsed
    if parsed.max_price and limit_of(message, complete, {}) == "at_least":
        return parsed.model_copy(update={"max_price": None, "min_price": parsed.max_price})
    return parsed


def address_text(history: list[dict], items: list[Item], names, pending: str, message: str) -> str:
    """The user message of the question whom `message` speaks to: what the user typed, how the system took it (all of
    the conditions), what it asked and the message."""
    budget = [_price_text(item.kind, item.value, "ja") for item in items if item.kind in ("max_price", "min_price")]
    typed = "".join(f"「{turn['user']}」" for turn in history if turn.get("user"))
    kinds = {"include": "欲しい", "exclude": "避けたい", "anchor": "基準のゲーム"}
    taken = [f"{name}: " + "、".join(item.labels[0] for item in items if item.kind == kind)
             for kind, name in kinds.items() if any(item.kind == kind for item in items)]
    asked = price_question(pending) if pending.startswith("price:") else f"「{_label(names, pending, 'ja')}」のゲームがいいですか？"
    return "\n".join([f"ユーザの前の発言: {typed or 'なし'}", f"システムの受け取り方: {' / '.join(taken + budget) or 'なし'}",
                      f"システムの質問: 「{asked}」", f"ユーザの最新の発言: 「{message}」"])


def one_name(linked: dict, keys: list[str], names) -> dict:
    """The links with each tag that has the name of one of `keys` (spaces, marks and case aside) put as that key: the
    graph has "Single-player" and "Singleplayer", and a wish for the one must not leave the other excluded."""
    def plain(key: str) -> str:
        return re.sub(r"[\W_]+", "", _plain(_label(names, key, "en")))

    known = {plain(key): key for key in reversed(keys) if key.startswith("tag:")}

    def put(ids: list[str]) -> list[str]:
        return list(dict.fromkeys(i if i in keys or not i.startswith("tag:") else known.get(plain(i), i) for i in ids))

    include = put(linked["include"])
    return {**linked, "include": include, "exclude": [k for k in put(linked["exclude"]) if k not in include],
            "links": [{**link, "ids": put(link["ids"])} for link in linked.get("links") or []]}


YES_NO = {"type": "string", "enum": ["yes", "no"]}
WORDS = {"type": "string"}


def confirm_schema(items: list[Item]) -> dict:
    props = {}
    for item in items:
        if item.kind in ("anchor", "max_price", "min_price"):
            fields = {"withdraw_words": WORDS, "wants": YES_NO}
        else:
            fields = {"dislike_words": WORDS, "dislikes": YES_NO, "withdraw_words": WORDS, "wants": YES_NO}
        props[item.id] = {"type": "object", "properties": fields, "required": list(fields)}
    return {"type": "object", "properties": props, "required": list(props)}


def confirm_text(history: list[dict], items: list[Item], message: str, names, lang: str) -> str:
    """The second look's user message: what the user said (not what the system made of it) and the conditions."""
    lines = ["会話:"]
    for turn in history[-MAX_RECENT:]:
        button = turn.get("button")
        if turn.get("user"):
            lines.append(f"ユーザ: 「{turn['user']}」")
        elif button:
            answer = {"yes": "はい", "no": "いいえ", "no_preference": "どちらでも"}[button["answer"]]
            lines.append(f"ユーザ: {question_text(names, button['key'], lang).split('（')[0]} → {answer}")
        if turn.get("asked"):
            lines.append("システム: " + question_text(names, turn["asked"], lang, turn.get("offer")).split("（")[0])
    lines += [f"ユーザ（最新の発言）: 「{message}」", "", "条件（システムの読み取り）:"]
    return "\n".join(lines + [f"{item.id}: {item.text.split('いま:')[0].split('（[')[0].strip()}" for item in items])


def _says_more(quote: str, labels: list[str]) -> bool:
    """Whether the words copied say something about the item, not only its name ("turn based" says no dislike)."""
    words = re.sub(r"[\W_]+", "", _plain(quote))
    for label in sorted((re.sub(r"[\W_]+", "", _plain(label)) for label in labels), key=len, reverse=True):
        words = words.replace(label, "") if label else words
    return len(words) >= 2


def _within(quote: str, words: str) -> bool:
    """Whether a quote is in the words as written (spaces, marks, width and case aside)."""
    quote, words = (re.sub(r"[\W_]+", "", _plain(text)) for text in (quote, words))
    return bool(quote) and quote in words


def _other_number(labels: list[str], text: str) -> bool:
    """Whether the text says another number of the same thing than the names do (3D of 2D; no price), and not theirs."""
    named, said = frozenset().union(*map(nlu.number_words, labels)), nlu.number_words(text)
    kinds = {re.sub(r"\d", "", word) for word in named} - {""}
    return not named & said and any(re.sub(r"\d", "", word) in kinds for word in said)


def quoted(quote: str, text: str) -> bool:
    """Whether a quote is the text's: as written, or most of its letter pairs are (the model writes "金に糸目を付けない"
    for "金に糸目はつけない"). Stricter than `grounded`, which is for a mention of a word or two."""
    if _within(quote, text):
        return True
    words, text = (re.sub(r"[\W_]+", "", _plain(part)) for part in (quote, text))
    pairs = [words[i:i + 2] for i in range(len(words) - 1)]
    return len(pairs) >= 4 and sum(pair in text for pair in pairs) > len(pairs) / 2


def read_confirm(raw, items: list[Item], message: str, said: list[str], review: Review,
                 pending: str | None = None, defended: dict[str, list[str]] | None = None,
                 wishes: list[str] | None = None) -> dict[str, str]:
    """What the second look makes of each item: "keep", "reverse" (it turns round) or "remove". Without the user's own
    words for it the item stays: for a dislike, words of any message (`said`: all of them so far) that say more than
    the item's name; for a withdrawal, words of any message too, but when this message answers the question on screen
    only its words beside the answer ("うーん、パスで" takes nothing else back), unless they name the item or the
    answer states a new wish (`wishes`, the words of new_wishes: "やっぱり一人で遊びたい", a no to multiplayer, takes co-op
    back; not "forget the price, is there something I can play with my wife?", where the wish stands beside it). An
    earlier message shows neither when it speaks for the item (`defended`, by item id: "インディー嫌だなんて言った？"), nor
    when the item was not read from it and it does not name it: after "ホラー嫌いって言ったよね？" the second look gave
    "ホラーは苦手なんだよね" as the words that take adventure back. An exclusion turns into a wish only when the review said so too."""
    answered = review.answer != "none" and not review.filled
    # an answer about the budget without its words: the message is about the budget
    answer = review.quote or (message if (pending or "").startswith("price:") else "")

    # a wish for the asked thing can rule an old one out ("一人用がいい" and co-op); a no or a shrug cannot
    wished = review.answer == "yes" and not (pending or "").startswith("price:")

    def heard(item: Item) -> list[str]:
        about = [text for text in said if item.kind not in PRESENT or text in item.origin or names_item(item.labels, text)]
        return [message] + [text for text in about if text not in (defended or {}).get(item.id, [])]

    # "協力もありにして" adds to the other wishes and takes none back, unless there is only one or the other (2D, 3D)
    added = [wish for wish in wishes or [] if fine_too(wish, message)]

    def withdraws(gone: str, item: Item) -> bool:
        if added and item.kind == "include" and not names_item(item.labels, message) \
                and not any(_other_number(item.labels, wish) for wish in added) \
                and (not quoted(gone, message) or any(_within(wish, gone) or _within(gone, wish) for wish in added)):
            return False
        if not answered:
            return any(quoted(gone, text) for text in heard(item))
        return quoted(gone, message) and (
            wished or not (_within(gone, answer) or _within(answer, gone)) or names_item(item.labels, gone)
            or any(_within(wish, answer) and (_within(wish, gone) or _within(gone, wish)) for wish in wishes or []))

    found = {}
    for item in items:
        answers = raw.get(item.id) if isinstance(raw, dict) else None
        answers = answers if isinstance(answers, dict) else {}
        wants, dislikes = answers.get("wants") == "yes", answers.get("dislikes") == "yes"
        quote, gone = str(answers.get("dislike_words") or ""), str(answers.get("withdraw_words") or "")
        if item.kind in ("anchor", "max_price", "min_price"):
            found[item.id] = "remove" if answers.get("wants") == "no" and withdraws(gone, item) and \
                _says_more(gone, item.labels) else "keep"
            continue
        if item.kind == "new":  # an exclusion the message states: only a clear wish, with its words, speaks against it
            found[item.id] = "remove" if wants and not dislikes and quoted(gone, message) else "keep"
            continue
        agrees = item.kind == "exclude" and dislikes and not wants  # with the exclusion: that needs no words
        dislikes = dislikes and any(quoted(quote, text) for text in heard(item))
        if not answers:
            stance = "want" if item.kind == "include" else "avoid"
        elif agrees and not withdraws(gone, item):
            stance = "avoid"
        elif dislikes and not wants and _says_more(quote, item.labels):
            stance = "avoid"
        elif wants:
            stance = "want"
        elif dislikes or withdraws(gone, item):
            stance = "drop"
        else:
            stance = "want" if item.kind == "include" else "avoid"
        if stance == "want" and item.kind == "exclude" and review.verdicts.get(item.id) != "reverse":
            stance = "drop" if not answered or withdraws(gone, item) or names_item(item.labels, message) else "avoid"
        found[item.id] = "remove" if stance == "drop" else \
            "keep" if (stance == "want") == (item.kind == "include") else "reverse"
    return found


# what follows the words of a thing that the user says to avoid, in the same clause: "Valve以外にして", "ホラーは避けたい", "難しいのは嫌だ", "ホラーは
# やめておく"; not "嫌いじゃない", "避けなくていい", "嫌じゃない", nor "ホラーじゃないと嫌" (wanted) and "TCGじゃなくて" (only taken back)
DISLIKE_AFTER = re.compile(
    r"(?!.{0,4}(じゃ|で)(ない|なきゃ|なくちゃ|ないと))[^、。,.!?！？\n]{0,6}?"
    r"(以外(に|の|が|で(?!も))|避け(たい|て|る|よう)|嫌(い|だ|です|$|[。!！、])|イヤ|(?<!い)いや(だ|です|$)|苦手|無理|ダメ|だめ|やめ(て|と|る|よう|たい))"
    r"(?!.{0,3}(じゃな|では?な|なく|ない))")


def states_dislike(words: str, message: str) -> bool:
    """Whether the message says right after these words of its own that the user avoids the thing."""
    return bool(words) and any(DISLIKE_AFTER.match(message, found.end()) for found in re.finditer(re.escape(words), message))


def reconcile(state: ChatState, pending: str | None, items: list[Item], review: Review, linked: dict,
              message: str, confirmed: dict[str, str] | None = None,
              pending_names: list[str] | None = None, answer_decided: bool = False) -> tuple[ChatState, dict]:
    """The state after the turn (its `turn` as in `state`: DialogueEngine.apply counts the turn), and what changed
    (for the reply's facts and the log). The order: the ledger verdicts, then the new mentions, then the answer to
    the pending question, then the prices the message states. `linked` is Parser.link_mentions' result for the
    review's mentions, `confirmed` the second look at the conditions the review would change (read_confirm; an item it
    does not have stays) and at the new exclusions, `pending_names` the question's labels. With
    `answer_decided` the answer was judged on its own (an offer's) and needs no words to show for it."""
    confirmed = confirmed or {}
    removed, reversed_, dropped_anchors, cleared, vetoed = [], [], [], [], []
    ungrounded = []
    if GROUNDED_MENTIONS:
        # a mention that restates an item the review turns round is that reversal's second reading (the prompt asks
        # for it), so it need not be in the message's words; any other mention must be
        turning = {item.value for item in items if item.kind in ("include", "exclude")
                   and review.verdicts.get(item.id) == "reverse"}
        keep_links = []
        for link in linked.get("links") or []:
            ok = grounded(link["text"], link.get("english", ""), message) or bool(set(link["ids"]) & turning)
            (keep_links if ok else ungrounded).append(link)
        inc, exc, anc = [], [], []
        for link in keep_links:
            if not link["ids"]:
                continue
            if link["ids"][0].isdigit():
                if link["polarity"] == "include":
                    anc += [a for a in link["ids"][:1] if a not in anc]
            else:
                target = inc if link["polarity"] == "include" else exc
                target += [k for k in link["ids"] if k not in target]
        linked = {**linked, "include": inc, "exclude": [k for k in exc if k not in inc], "anchors": anc,
                  "links": keep_links, "others": [t for t in linked.get("others") or [] if grounded(t, "", message)]}
    existing = set(state.include + state.exclude + state.anchors)
    withdrawn: list[Item] = []  # the wanted conditions that the review says the message takes back
    for item in items:
        if review.verdicts.get(item.id, "keep") == "keep":
            continue
        verdict = confirmed.get(item.id, "keep")
        if verdict == "keep":
            vetoed.append(item.id)
            continue
        if STATED_DISLIKE_TURNS_ROUND and verdict == "remove" and item.kind == "include" \
                and review.verdicts[item.id] == "reverse" and any(
                    link["polarity"] == "exclude" and item.value in link["ids"] and states_dislike(link["text"], message)
                    for link in linked.get("links") or []):
            verdict = "reverse"  # the review and the user's plain words agree
        if verdict == "remove" and item.kind == "include":
            withdrawn.append(item)
        if item.kind in ("include", "exclude"):
            (reversed_ if verdict == "reverse" else removed).append(item.value)
        elif item.kind == "anchor":
            dropped_anchors.append(item.value)
        else:
            cleared.append(item.kind)

    base = state
    if dropped_anchors or cleared:
        data = base.model_dump()
        data["anchors"] = [a for a in base.anchors if a not in dropped_anchors]
        for kind in cleared:
            data[kind] = None
        base = ChatState(**data)

    updates: list[TurnUpdate] = []
    if removed:
        updates.append(TurnUpdate(no_preference=removed))
    flip_in = [k for k in reversed_ if k in state.exclude]
    flip_out = [k for k in reversed_ if k in state.include]
    if flip_in:  # wanted now, as read from text: tentative, so that the screen offers to confirm or drop it
        updates.append(TurnUpdate(include=flip_in, tentative=True))
    if flip_out:
        updates.append(TurnUpdate(exclude=flip_out))

    # new mentions: a key the message takes back is not put back on the side it was on by the same message, and
    # (MENTION_FLIP_NEEDS_VERDICT) a mention turns an existing key round only when that item's verdict says so too:
    # two readings of the same message must agree before a condition flips
    include = [k for k in linked["include"] if not (k in removed and k in state.include)]
    exclude = [k for k in linked["exclude"] if not (k in removed and k in state.exclude)]
    if WITHDRAWAL_IS_NO_OPPOSITE and withdrawn:
        # "マルチプレイ縛りはなしで" takes "Online Multi-Player" back; linked anew, its "マルチプレイ" would exclude the
        # tag "Multi-player" (an "avoid" verdict is no withdrawal: there the exclusion stays)
        others = {key for link in linked.get("links") or [] if link["polarity"] == "exclude"
                  and not any(same_words(link["text"], item.labels) for item in withdrawn) for key in link["ids"]}
        exclude = [k for k in exclude if k in others]
    if MENTION_FLIP_NEEDS_VERDICT:
        include = [k for k in include if k not in state.exclude or k in reversed_]
        exclude = [k for k in exclude if k not in state.include or k in reversed_]
    # a new exclusion the second look does not confirm
    for item in new_exclusions(linked, state, pending, message):
        if confirmed.get(item.id, "keep") != "keep":
            keys = next(link["ids"] for link in linked["links"]
                        if link["text"] == item.labels[0] and item.value in link["ids"])
            exclude = [k for k in exclude if k not in keys]
    anchors = [a for a in linked["anchors"] if a not in dropped_anchors]
    answer = review.answer if pending else "none"
    answer_vetoed = False
    if ANSWER_NEEDS_QUOTE and not answer_decided and answer != "none" and \
            not _quote_answers(review.quote, pending, pending_names or [], linked, existing, message):
        answer, answer_vetoed = "none", True
    if pending and not pending.startswith("price:"):
        # a mention of the pending key is the answer to it; it says more than a declined offer ("いや、2Dも苦手")
        declined = ("either",) if state.offer is not None and state.offer.key == pending else ()
        if pending in include and pending not in exclude and answer in ("none", "yes", *declined):
            answer = "yes"
        elif pending in exclude and pending not in include and answer in ("none", "no", *declined):
            answer = "no"
        include = [k for k in include if k != pending]
        exclude = [k for k in exclude if k != pending]
    relation = review.relation if anchors else None
    if anchors and relation in (None, "similar"):
        relation = nlu.stated_relation(message) or relation
    if include or exclude or anchors:
        updates.append(TurnUpdate(include=include, exclude=exclude, anchors=anchors, relation=relation,
                                  tentative=True))

    max_price, min_price = _stated_prices(review, state, pending, message)
    if max_price == 0 and nlu.FREE_TO_PLAY.search(message) and \
            not nlu.PRICE_WORDS.search(nlu.FREE_TO_PLAY.sub("", message)):
        max_price = None  # "基本無料" names a kind of game, not a budget (chat_nlu)
    if max_price is not None and min_price is not None and min_price >= max_price:
        max_price = min_price = None  # contradictory: change nothing about price

    if PRICE_CONFLICT_NO_CHANGE and pending and pending.startswith("price:"):
        amount = float(pending.split(":", 1)[1])
        said = review.answer  # as the review gave it, with or without words to show for it
        if (said == "no" and max_price == amount) or (said == "yes" and min_price == amount):
            max_price = min_price = None  # the question's amount stated against the answer: no price change
            answer = "none"
    if pending and answer in ("yes", "no", "either"):
        if pending.startswith("price:"):
            stated = max_price is not None or min_price is not None
            if answer == "either":
                updates.append(TurnUpdate(no_preference=[pending]))
            elif not stated:  # an amount the message states wins over yes / no
                updates.append(TurnUpdate(include=[pending]) if answer == "yes" else TurnUpdate(exclude=[pending]))
        else:  # as the answer's button would: firm
            updates.append(TurnUpdate(include=[pending]) if answer == "yes"
                           else TurnUpdate(exclude=[pending]) if answer == "no"
                           else TurnUpdate(no_preference=[pending]))

    after = base
    for update in updates:
        after = apply_update(after, update)
    if max_price is not None or min_price is not None:
        data = after.model_dump()
        if max_price is not None:
            data["max_price"] = max_price
            if data.get("min_price") is not None and data["min_price"] >= max_price:
                data["min_price"] = None
        if min_price is not None:
            data["min_price"] = min_price
            if data.get("max_price") is not None and data["max_price"] <= min_price:
                data["max_price"] = None
        after = ChatState(**data)
    after = after.model_copy(update={"turn": state.turn})
    changes = {"vetoed": vetoed, "answer_vetoed": answer_vetoed, "ungrounded": [l["text"] for l in ungrounded],
               "removed": removed, "reversed": reversed_, "dropped_anchors": dropped_anchors, "cleared": cleared,
               "answer": answer, "added": {"include": include, "exclude": exclude, "anchors": anchors},
               "relation": relation if anchors else None, "max_price": max_price, "min_price": min_price}
    return after, changes


# ---- the reader ----

# the Ollama calls of the reading in progress: main.py's complete appends each call's timings here (per thread)
TIMINGS: ContextVar[list | None] = ContextVar("chat_context_timings", default=None)


@dataclass
class ContextReading:
    """What a message read in context does.

    - state: the state after the message (its `turn` unchanged: DialogueEngine.apply counts it; pending and recent
      as they were)
    - read: what the message put into the state, the effect of its answer to the question included
    - answered: the question the message answered (yes / no / no_preference), or None
    - changes: reconcile's changes (removed, reversed, dropped_anchors, cleared, answer, added, relation, the
      stated prices), the conditions it speaks for that were there before (kept); and for the log vetoed, answer_vetoed, ungrounded
    - unmatched: the wishes no tag can hold and the mentions nothing was linked to, to say they were not read
    - fallback: why the message could not be read (the state is then unchanged), or None
    - info: for the log (path, meaning, the raw review, the links, the prompt's length, the calls' timings)
    """

    state: ChatState
    read: RecentRead = field(default_factory=RecentRead)
    answered: RecentAnswer | None = None
    changes: dict = field(default_factory=dict)
    unmatched: list[str] = field(default_factory=list)
    fallback: str | None = None
    info: dict = field(default_factory=dict)


class ContextReader:
    """Reads a later message with the conversation in view. `parser` shares the first message's indexes but links
    with this reader's model (Parser(base.indexes, complete, embed)); `complete` is the review's call."""

    def __init__(self, parser: nlu.Parser, names, complete: Complete) -> None:
        self.parser = parser
        self.names = names
        self.complete = complete

    def read(self, state: ChatState, pending: str | None, text: str, lang: Lang) -> ContextReading:
        """The reading of `text` sent with `state`, while the question `pending` is on screen (None when none, or
        when a button in the same request answered it)."""
        message = text.strip()
        turns = [turn.model_dump() for turn in state.recent]  # history: those the message is read with
        history = turns[-MAX_RECENT:]
        items = ledger(state, self.names, lang, history)
        if START_OVER.fullmatch(_plain(message)):
            return self._start_over(state, items, message)
        offer = state.offer if state.offer is not None and state.offer.key == pending else None
        messages = [{"role": "system", "content": REVIEW_PROMPT},
                    {"role": "user", "content": render(history, items, pending, message, self.names, lang, offer)}]
        calls: list[dict] = []
        info: dict = {"path": "review", "prompt_chars": sum(len(m["content"]) for m in messages), "calls": calls}
        token = TIMINGS.set(calls)
        try:
            schema = review_schema(items, pending, offer)
            review = None
            for _ in range(TRIES):  # an output cut off at the token cap is no JSON: once more
                try:
                    raw = self.complete(messages, schema)
                except (OSError, ValueError) as error:  # Ollama failed or timed out: change nothing
                    return _unchanged(state, info, repr(error))
                info["raw"] = raw
                review = read_review(raw, items, pending, offer)
                if review is not None:
                    break
            if review is None:
                return _unchanged(state, info, "invalid review")
            info["meaning"] = review.meaning
            try:
                linked = self.parser.link_mentions(message, review.mentions)
                info.update({name: linked.pop(name) for name in ("instead", "unread") if name in linked})  # CheckedParser's
            except (OSError, ValueError) as error:
                return _unchanged(state, info, repr(error))
            if ONE_NAME_ONE_TAG:
                linked = one_name(linked, state.include + state.exclude + ([pending] if pending else []), self.names)
            decided = self._offer_reply(offer, message, lang, info) if offer else None
            if decided:
                review.answer = {"accept": BUTTON_TO_ANSWER[offer.answer("yes")],
                                 "decline": BUTTON_TO_ANSWER[offer.answer("no")], "other": "none"}[decided]
                if decided != "other" and not grounded(review.quote, "", message):
                    review.quote = message
            if offer and names_item([_label(self.names, offer.key, name) for name in ("ja", "en")], message):
                for item in items:  # "2Dなんて頼んだっけ？" is about the 2D offered for "3D", not about avoiding 3D
                    if offer.words in item.labels and not names_item(item.labels, message):
                        review.verdicts[item.id] = "keep"
            answered, budget = self._on_budget(pending, turns, items, review, linked, message, info)
            review.verdicts.update(budget)
            if (pending or "").startswith("price:") and review.answer == "no" and PAY_IS_FINE.search(_plain(message)) \
                    and not WRITTEN_AMOUNT.search(_plain(message)):
                review.answer = "either"
            known, unsaid = {}, set()
            if REREAD:
                linked, known, unsaid = self._reread(state, pending, history, items, review, linked, message, lang,
                                                     decided, answered, set(budget), info)
            if answered and review.answer == "none":  # the message was a protest about something else
                review.verdicts.update(dict.fromkeys(budget, "keep"))
                budget = {}
            known |= budget
            confirmed = known | self._confirm(state, pending, history, [i for i in items if i.id not in known], review,
                                              linked, message, lang, info)
            confirmed |= {i: "remove" for i in unsaid if confirmed.get(i, "keep") == "keep"}
        finally:
            TIMINGS.reset(token)
        info["links"] = linked["links"]
        pending_names = [_label(self.names, pending, "ja"), _label(self.names, pending, "en")] if pending else []
        if offer:  # "3Dじゃなければいい" answers the offer of 2D for "3D"
            pending_names.append(offer.words)
        after, changes = reconcile(state, pending, items, review, linked, message,
                                   confirmed, pending_names, decided is not None or bool(answered))
        if review.no_budget_questions:
            after = after.model_copy(update={"asked": list(dict.fromkeys(after.asked + PRICE_QUESTIONS))})
            if (pending or "").startswith("price:") and changes["answer"] == "either":
                changes["answer"] = "none"
            if review.restored is not None:  # not in `changes`: the message does not say this amount
                after = after.model_copy(update={"max_price": review.restored})
        changes["kept_budget"] = (review.no_budget_questions or bool(info.get("not_meant"))) and \
            (after.max_price, after.min_price) == (state.max_price, state.min_price)
        changes["kept"] = [i.value for i in items if i.id in info.get("agrees", []) and i.kind in ("include", "exclude")
                           and i.value in getattr(after, i.kind)]
        read, answered = _what_was_read(state, pending, changes)
        read.dropped = [kind for kind in changes["cleared"] if getattr(after, kind) is None]
        return ContextReading(state=after, read=read, answered=answered, changes=changes,
                              unmatched=list(linked["unmatched"]), info=info)

    def _start_over(self, state: ChatState, items: list[Item], message: str) -> ContextReading:
        """Every condition goes; only the games the user turned down stay away. The LLM is not asked: it said "やり直しますね"
        and kept them all."""
        gone = {item.id: "remove" for item in items}
        linked = {"include": [], "exclude": [], "anchors": [], "links": [], "others": [], "unmatched": []}
        after, changes = reconcile(state, None, items, Review(verdicts=gone), linked, message, gone)
        changes["kept_budget"], changes["kept"] = False, []
        after = ChatState(rejected=after.rejected, covers=after.covers, turn=after.turn)
        return ContextReading(state=after, read=RecentRead(dropped=changes["cleared"]), answered=None, changes=changes,
                              unmatched=[], info={"path": "start_over"})

    def _listed(self, items: list[Item], pending: str | None) -> list[tuple[str, list[str]]]:
        """The conditions and the asked thing (q) for TOPIC_PROMPT. A budget question stands for the budget that is
        set."""
        price = (pending or "").startswith("price:")
        listed = [(item.id, item.labels if item.kind in PRESENT else [_price_text(item.kind, item.value, "ja")])
                  for item in items if item.kind in PRESENT or not price]
        asked = ["予算、値段"] if price else [_label(self.names, pending, lang) for lang in ("ja", "en")] if pending else []
        return [*listed, ("q", asked)] if asked else listed

    def _topic(self, about: list[tuple[str, list[str]]], message: str, info: dict) -> str:
        """Which of the listed things (id, names) the message is about (TOPIC_PROMPT): an id, "none", or "" when the
        call fails."""
        if "about" in info:  # asked before
            return info["about"] if info["about"] in ["none", *(key for key, _ in about)] else ""
        listed = "\n".join(f"{key}: {'／'.join(dict.fromkeys(names))}" for key, names in about)
        return choose(self.complete, "about", TOPIC_PROMPT, f"一覧:\n{listed}\n発言: 「{message}」",
                      [key for key, _ in about] + ["none"], info)

    def _money(self, pending: str | None, history: list[dict], items: list[Item], message: str, info: dict) -> str:
        """Which way the message leans on money (MONEY_PROMPT), asked once a turn; "" when the call fails."""
        if "money" in info:
            return info["money"] if info["money"] in MONEY else ""
        return choose(self.complete, "money", MONEY_PROMPT, money_text(history, items, pending, message),
                      [value for value in MONEY if value != "ok" or (pending or "").startswith("price:")], info)

    def _on_budget(self, pending: str | None, turns: list[dict], items: list[Item], review: Review, linked: dict,
                   message: str, info: dict) -> tuple[str, dict[str, str]]:
        """What the message does to the budget: what a complaint does (_budget_complaint), or else what _budget makes of
        it, unless its change is not what the user means (_not_meant). An amount that is no budget is left out, and the
        rest of the message decides ("うん、それで。友達は60ドルのやつ買ってたけど"). Otherwise it was a complaint after all, and when
        that settles nothing either, the budget stays as it is."""
        heard = replace(review, verdicts=dict(review.verdicts))
        settled = self._budget_complaint(pending, turns, items, review, linked, message, info)
        if settled:
            return settled

        def as_heard() -> None:
            for name in ("answer", "filled", "max_price", "min_price", "currency", "budget_settled"):
                setattr(review, name, getattr(heard, name))

        history = turns[-MAX_RECENT:]
        kept = {item.id: "keep" for item in items if item.kind == "max_price"}  # never a lower limit
        settled = self._budget(pending, history, items, review, message, info)
        doubt = self._not_meant(pending, history, items, review, settled[1], message, info)
        if doubt == "aside":
            info["limit"] = "none"
            as_heard()
            review.max_price = review.min_price = None
            answered, verdicts = self._budget(pending, history, items, review, message, info, stray=True)
            settled = answered, kept | verdicts
            doubt = self._not_meant(pending, history, items, review, settled[1], message, info)
        if not doubt:
            return settled
        info["not_meant"] = doubt
        if doubt == "hides":  # it may be a protest about another condition: _reread finds out ("え、逆なんだけど")
            review.min_price, review.answer = None, "either"
            return settled
        as_heard()
        settled = self._budget_complaint(pending, turns, items, review, linked, message, info, doubt)
        if settled:
            return settled
        review.max_price = review.min_price = review.currency = None
        review.budget_settled = review.no_budget_questions = True
        if not (pending or "").startswith("price:"):
            return "", kept
        review.filled, review.answer = review.answer == "none", "either"
        return "sure", kept

    def _not_meant(self, pending: str | None, history: list[dict], items: list[Item], review: Review,
                   settled: dict[str, str], message: str, info: dict) -> str:
        """Why the user does not mean the change that _budget (`review`, `settled`) makes: the amount in the message is
        one that the system put there ("system") or no budget at all ("aside"; DECIDED_PROMPT), or the change allows
        dearer games ("dear") or hides the cheap ones ("hides") and the user wants no dear ones (DEAR_PROMPT). "" when
        nothing speaks against it, when nothing changes, or when the call fails."""
        held = {item.kind: item.value for item in items if item.kind.endswith("_price")}
        cap, floor = held.get("max_price"), held.get("min_price")
        text = re.sub(r"(?<=\d),(?=\d)", "", _plain(message))
        stated = [amount for amount in (review.max_price, review.min_price) if amount is not None]
        most, least = (_written_amount(_usd(amount, review.currency), message, len(stated) == 1)
                       for amount in (review.max_price, review.min_price))
        asked = float(pending.split(":", 1)[1]) if (pending or "").startswith("price:") else None
        if asked is not None and not stated:
            most, least = asked if review.answer == "yes" else None, asked if review.answer == "no" else None
        if least is not None and info.get("amount") == "minimum":
            return ""  # "20ドル以上って言ったじゃん！": LIMIT_PROMPT and AMOUNT_PROMPT have both heard it
        # an amount of money, or the number itself ("15で"), but not that of "うん、3人で遊べるの" to "$10 or less?"
        written = MONEY_AMOUNT.search(text) or any(float(number) in (*stated, most, least)
                                                   for number in re.findall(r"\d+(?:\.\d+)?", text))
        dropped = any(settled.get(item.id, review.verdicts.get(item.id, "keep")) != "keep"
                      for item in items if item.kind == "max_price")
        changed = most is not None and most != cap or least is not None and least != floor or \
            dropped and info.get("tone") != "changes"  # "さっきの5ドルってのやっぱ忘れて" names the limit it takes back
        if changed and written and info.get("limit") != "none":
            by = self._decided_by(message, info)
            if by == "other":
                return "aside"
            # "10ドルはちょっと高いかなぁ" to "$10 or less?" is about the system's amount, and an answer; so is "10ドル以下のって
            # チープなの多いイメージだからパスで", but cheap games are hidden only when the amount is too little to the user
            if by == "system" and not (
                    asked is not None and asked in (most, least)
                    and self._speaks_to(pending, history, items, message, info) in ("question", "both")
                    and (asked == most or self._said_amount(message, "", info) == "too_little")):
                return "system"
        # irony is a wish for dearer games to _budget: "10ドル以下っていうの、もういいや" and "予算の話なんてしてないよ" are none
        dearer = info.get("money") in ("more", "any")
        lifts = most > cap if None not in (most, cap) else most is None and dropped and dearer
        hides = bool(least) and least > (floor or 0)
        dear = self._dear(message, info) if lifts or hides else ""
        if lifts and dear == "no":
            # "さっきの3000円、聞かなかったことにして" is no wish for dear games to this question alone, but a change of mind to two
            # others; "やっぱり20ドルまで出す。それより高いのは無理" is none either, and asks for that amount
            means_it = dearer and info.get("tone") == "changes" or \
                bool(stated) and self._said_amount(message, "", info) == "at_most"
            return "" if means_it else "dear"
        if lifts and dear == "never_said":
            return "dear"
        # "金持ちに見えるんだ、へえ" to "$10 or less?". A plain "いいえ" is a "no", and so is "10ドル以下のってチープなの多いイメージだからパスで",
        # which says why it means it
        doubted = hides and (dear == "never_said" or dear == "no" and (dearer or bool(stated)) and not (
            written and self._said_amount(message, "", info) == "too_little"))
        return "hides" if doubted else ""

    def _dear(self, message: str, info: dict) -> str:
        """Whether the user would buy dear games (DEAR_PROMPT), asked once a turn; "" when the call fails."""
        if "dear" not in info:
            choose(self.complete, "dear", DEAR_PROMPT, f"発言: 「{message}」", DEAR, info)
        return info["dear"] if info["dear"] in DEAR else ""

    def _decided_by(self, message: str, info: dict) -> str:
        """Who made the amount in the message the budget (DECIDED_PROMPT), asked once a turn; "" when the call fails."""
        if "decided_by" in info:
            return info["decided_by"] if info["decided_by"] in DECIDED_BY else ""
        return choose(self.complete, "decided_by", DECIDED_PROMPT, f"発言: 「{message}」", DECIDED_BY, info)

    def _budget_complaint(self, pending: str | None, turns: list[dict], items: list[Item], review: Review,
                          linked: dict, message: str, info: dict, doubt: str = "") -> tuple[str, dict[str, str]] | None:
        """What a complaint about the budget does ("10ドル以下なんて頼んだっけ？", "誰が3000円も出すって言った？"), as _budget gives
        it; None when the message is none, or when what the user said before cannot be told (its turn is no longer
        there, or a call failed). A complaint seldom says which limit it wants, and a rhetorical question reads the wrong
        way round, but what the user said before tells: a limit that the user's own words ask for stays, whatever the
        complaint, and one that nobody asked for goes, back to a higher one that was set before it. One that the user
        only agreed to ("はい" to "$10 or less?") goes unless the complaint is about dear games (a lower limit, a no to
        that question: about cheap ones). The complaint does not answer the question on screen, and never hides cheap
        games; the budget is not asked about again. With `doubt` (_not_meant) it is known to be a complaint: "金持ちに見えるんだ、へえ"
        is none to TONE_PROMPT."""
        history = turns[-MAX_RECENT:]
        asked = float(pending.split(":", 1)[1]) if (pending or "").startswith("price:") else None
        held = {item.kind: item for item in items if item.kind.endswith("_price")}
        held = {kind: item for kind, item in held.items() if kind == "max_price" or item.value}  # as in _budget
        text = _plain(message)
        given = dict(_complained_amounts(review, message))  # dollars -> as written
        touched = [item for item in held.values() if review.verdicts.get(item.id, "keep") != "keep"]
        quiet = review.answer == "none" and not linked.get("links") and \
            all(verdict == "keep" for verdict in review.verdicts.values())
        if asked is None and not (held and (given or touched or quiet)):
            return None
        if asked is not None and not held and review.answer == "yes":
            return None
        if not doubt and choose(self.complete, "tone", TONE_PROMPT, money_text(history, items, pending, message), TONES,
                                info) != "complains":
            return None
        about = ["q"] if asked is not None else [item.id for item in held.values()]
        topic, money = self._topic(self._listed(items, pending), message, info), \
            self._money(pending, history, items, message, info)
        money = "less" if doubt == "dear" else money
        if not doubt and topic not in about and (money in ("", "other") or asked is not None and topic == "none"):
            return None  # "怖いの無理なんだってば、なんでホラー入れるの", "え、逆なんだけど" to "$10 or less?"
        if asked in given and review.answer == "yes" and money in ("less", "ok"):
            return None  # "だから5ドル以下がいいって言ってるじゃん" to "$5 or less?", with $10 set
        new = [amount for amount in given if amount not in (asked, *(item.value for item in held.values()))]
        if "max_price" not in held and not (doubt and held) and (new or money in ("less", "ok")):
            return None  # "安いのって何回言わせるの" to "$10 or less?"
        several = len(set(AMOUNT_WORDS.findall(text))) > 1  # "10ドルじゃなくて20ドルまでって言ったじゃん"
        name = given[(new or list(given))[0]] if given and several else ""
        if len(given) == 2 and new:
            return None  # "10ドルから20ドルって言ったじゃん"
        if "max_price" in held and given and self._said_amount(message, name, info) == "minimum":
            # "20ドル以上って言ったじゃん！" when that message was read as "$20 or less"; "10ドルより高くていいなんて言った？" sounds
            # the same, so the earlier message decides
            wrote = [turn for turn in turns if turn["user"] and turn["read"].get("max_price") == held["max_price"].value
                     and WRITTEN_AMOUNT.search(_plain(turn["user"]))]
            if any(self._own_amount(turn, "max_price", True, info) is None for turn in wrote):
                return None
        if not held and review.answer == "no" and self._speaks_to(
                pending, history, items, message, info) in ("question", "both"):
            return None  # "10ドル以下のってチープなの多いイメージだからパスで" and "いえ、それはちょっと…" are answers
        least = held.get("min_price")
        one = [item for item in held.values() if item.id == topic] or touched
        if len(one) == 1:  # of the two
            held = {one[0].kind: one[0]}
        floor, cap = held.get("min_price"), held.get("max_price")
        # "「ものによる」が10ドル以下に化けるの？", also when a vague answer passed for a yes or for a wish for cheap games
        wrote = {amount for amount, _ in _money_written(re.sub(r"(?<=\d),(?=\d)", "", text))}
        disowned = cap is not None and doubt != "dear" and wrote == {cap.value} and \
            self._decided_by(message, info) == "system"
        settled: dict[str, str] = {}
        most = None
        for item in held.values():
            # "値段は気にしないって言ったよね？": the limit may be one that the user has taken back since
            denied = item.value in given and money != "less" or disowned and item is cap
            own = self._own_limit(item, turns, denied, money in ("any", "more"), info)
            if own is None:
                return None
            settled[item.id] = "keep" if own else "remove"
        if floor and settled[floor.id] == "remove" and money == "more":  # "なんで安いのばっかり出すの" after a no to "$10 or less?"
            agreed = self._agreed_to(floor, turns, info)
            if agreed is None:
                return None
            settled[floor.id] = "keep" if agreed else "remove"
        if cap and settled[cap.id] == "keep":
            # "15ドルまでって言ったじゃん" sets it; "誰が3000円も出すって言った？" does not
            if new and self._said_amount(message, name, info) in ("at_most", "can_pay"):
                most = self._set_by_complaint(new[0], message, doubt, info)
        elif cap:
            agreed = self._agreed_to(cap, turns, info)
            if agreed is None:
                return None
            says = self._said_amount(message, name, info) \
                if new or agreed and money != "less" and MONEY_AMOUNT.search(text) else ""
            # "誰が2000円も出すって言った？", and "10ドルまでって言ったよね？" but not "10ドルまでなんて言ってないよ"
            above = bool(new) and new[0] > cap.value
            dear = says == ("too_much" if above else "at_most") or bool(doubt) and above
            if agreed and not (disowned and not cap.pressed) and (  # (a button is no vague answer)
                    money == "less" or dear or asked in given):  # the one on screen, not the set one
                settled[cap.id] = "keep"
            if new and says == "at_most":  # not "I'd happily pay triple that" (can_pay)
                most = self._set_by_complaint(new[0], message, doubt, info)
            if most is None and settled[cap.id] == "remove":
                review.restored = self._limit_before(cap, turns, info)
                if least and settled.get(least.id) != "remove" and (review.restored or 0) <= least.value:
                    review.restored = None
        review.max_price, review.min_price, review.currency = most, None, None
        review.budget_settled = review.no_budget_questions = True
        if asked is not None:  # its words take nothing else back; read() does not report it as an answer
            review.filled, review.answer = review.answer == "none", "either"
        return "sure" if asked is not None else "", settled

    def _set_by_complaint(self, amount: float, message: str, doubt: str, info: dict) -> float | None:
        """The amount that a complaint asks for ("15ドルまでって言ったじゃん"), None when it is the system's: "勝手に10ドル以下にされてて草"
        with $20 or less, "いつから60ドルも出せる人になったの私" with $10 or less. (Not DEAR_PROMPT: "1万円までって言ったじゃん" is a
        "never_said" to it.)"""
        return None if doubt or self._decided_by(message, info) in ("system", "other") else amount

    def _said_amount(self, message: str, amount: str, info: dict) -> str:
        """What the message says of the amount it writes (`amount`, when it writes several; AMOUNT_PROMPT), asked once a
        turn; "" when the call fails."""
        if "amount" in info:
            return info["amount"] if info["amount"] in AMOUNTS else ""
        return choose(self.complete, "amount", AMOUNT_PROMPT, f"発言: 「{message}」" + (f"\n金額: {amount}" if amount else ""),
                      list(AMOUNTS), info)

    def _speaks_to(self, pending: str, history: list[dict], items: list[Item], message: str, info: dict) -> str:
        """Whom the message speaks to (ADDRESS_PROMPT), asked once a turn; "" when the call fails."""
        found = info.setdefault("address", {})
        if "to" not in found:
            choose(self.complete, "to", ADDRESS_PROMPT, address_text(history, items, self.names, pending, message),
                   ADDRESSED, found)
        return found["to"] if found["to"] in ADDRESSED else ""

    def _agreed_to(self, limit: Item, turns: list[dict], info: dict) -> bool | None:
        """Whether the user's answer to the system's question set this limit: with the button, or in words that lean the
        same way when asked about alone ("うん、それで"; "うーん、どうだろう" was only taken for a yes). None when that cannot
        be told."""
        for number in range(len(turns) - 1, -1, -1):
            turn = turns[number]
            if turn["read"].get(limit.kind) != limit.value:
                continue
            if (turn.get("button") or {}).get("key") != price_key(limit.value):
                return False
            if not turn.get("user"):
                return True
            way = choose(self.complete, "agreed", MONEY_PROMPT, money_text(turns[:number], [], price_key(limit.value),
                                                                          turn["user"]), MONEY, info)
            return way in (("ok", "less") if limit.kind == "max_price" else ("more",)) if way else None
        return None

    def _own_amount(self, turn: dict, kind: str, sure: bool, info: dict) -> float | None:
        """The limit of this kind that the user's words in the turn wrote. A number without a currency may be no money
        ("15で" and "予算10以内", but "5人で"): that is asked (LIMIT_PROMPT), and with `sure` of any amount ("前に5ドルで買った
        Portalみたいなの" asks for none). When the call fails it counts."""
        amount, text = turn["read"].get(kind), turn.get("user") or ""
        if amount is None or not WRITTEN_AMOUNT.search(_plain(text)):
            return None
        if MONEY_AMOUNT.search(_plain(text)) and not sure:
            return amount
        said = info.setdefault("earlier", {}).setdefault(text, {})  # each is asked once a turn
        for name, prompt, values in (("limit", LIMIT_PROMPT, LIMITS), ("amount", AMOUNT_PROMPT, list(AMOUNTS)))[:1 + sure]:
            if name not in said:
                choose(self.complete, name, prompt, f"発言: 「{text}」", values, said)
        if not sure:
            return None if said["limit"] == "none" else amount
        against = ("none", "at_least" if kind == "max_price" else "at_most")  # both questions must say so
        return None if said["limit"] in against and AMOUNTS.get(said["amount"]) in against else amount

    def _takes_back(self, number: int, turns: list[dict], limit: Item, info: dict) -> bool:
        """Whether the message of this turn is a change of mind about the budget ("やっぱり値段は気にしない"; TONE_PROMPT) that
        was not read as one."""
        text = turns[number].get("user")
        if not text:
            return False
        said = info.setdefault("earlier", {}).setdefault(text, {})
        if "tone" not in said:
            choose(self.complete, "tone", TONE_PROMPT, money_text(turns[:number], [limit], None, text), TONES, said)
        # nor was "高いのでもいいって言ったっけ" one when it was sent (_not_meant)
        return said["tone"] == "changes" and self._dear(text, said) != "never_said"

    def _own_limit(self, limit: Item, turns: list[dict], denied: bool, back: bool, info: dict) -> bool | None:
        """Whether the user's own words, in an earlier message, ask for the limit: an amount that was read as this one,
        or a wish for cheap games (of a lower limit: a dislike of them). Not when the complaint names the amount and
        speaks against it (`denied`: "5ドル以下なんて頼んだっけ？" after "安めのパズル"), when the limit was dropped since, or when
        a later message took it back (looked for only when `back`). None when that cannot be told."""
        turns = _since_dropped(turns, limit.kind)
        typed = [number for number in range(len(turns) - 1, -1, -1) if turns[number].get("user")]
        found = next((n for n in typed if turns[n]["read"].get(limit.kind) == limit.value
                      and self._own_amount(turns[n], limit.kind, denied, info) is not None), None)
        failed = False
        if found is None and not denied:
            for number in typed:
                if self._own_amount(turns[number], limit.kind, False, info) is not None:
                    break  # "やっぱり20ドル以下で" asks for that limit, not for this one
                stance = self._stances(turns[number]["user"], [CHEAP_GAMES], info)[0]
                failed = failed or not stance
                if stance == ("want" if limit.kind == "max_price" else "avoid"):
                    found = number
                    break
        if found is not None:
            return not (back and any(self._takes_back(number, turns, limit, info) for number in typed if number > found))
        return False if not failed and any(turn["read"].get(limit.kind) == limit.value for turn in turns) else None

    def _limit_before(self, cap: Item, turns: list[dict], info: dict) -> float | None:
        """The upper limit that was set before `cap`, which nobody asked for: the last one that the user's words or a
        button set, when it is higher, was not dropped, and no later message took it back."""
        turns = _since_dropped(turns, cap.kind)
        for number in range(len(turns) - 1, -1, -1):
            turn = turns[number]
            if turn["read"].get(cap.kind) in (None, cap.value):
                continue
            amount = self._own_amount(turn, cap.kind, False, info) if turn.get("user") else turn["read"][cap.kind]
            if amount is None:
                continue
            later = [n for n in range(number + 1, len(turns)) if turns[n]["read"].get(cap.kind) is None]
            lost = amount <= cap.value or any(self._takes_back(n, turns, cap, info) for n in later)
            return None if lost else amount
        return None

    def _budget(self, pending: str | None, history: list[dict], items: list[Item], review: Review, message: str,
                info: dict, stray: bool = False) -> tuple[str, dict[str, str]]:
        """Puts right what the review made of the budget, which it turns round: a no to "$20 or less?" is a wish for
        dearer games to it, whatever the words. Gives whether this settles the answer to the budget question ("sure",
        "check" when the message can still be a protest about another condition, "" when it does not), and the verdicts
        on the budget that is set (item id -> "remove" / "keep"). The prices and the answer in `review` change with it.

        - An amount the message writes: whether it is the most or the least to pay (limit_of). One that is not about
          paying is no budget.
        - Otherwise, with a budget question on screen, which way the message leans on money (MONEY_PROMPT): for less is
          a yes, also when the asked amount is still too much. Cheap games are hidden (a no) only when the review heard
          a no as well.
        - With a budget set and another question on screen or none, the same question, but the message may be about any
          of the conditions, so it must be about the budget (TOPIC_PROMPT). An upper limit goes only when the review
          changes the budget too, a lower one ("more than $10"), which the user seldom asked for, also when it does not.
        - A lower limit turns into an upper one only when the user's own words ask for cheap games.

        `stray`: the message writes an amount that is no budget (it is not in `review`)."""
        asked = float(pending.split(":", 1)[1]) if (pending or "").startswith("price:") else None
        held = {item.kind: item for item in items if item.kind.endswith("_price")}
        floor, cap = held.get("min_price"), held.get("max_price")
        floor = floor if floor and floor.value else None  # "no" to free games hides no cheap one
        text = _plain(message)
        written, numbers = WRITTEN_AMOUNT.search(text), set(re.findall(r"\d[\d,.]*", text))
        restated = floor is not None and _usd(review.min_price, review.currency) == floor.value
        if review.min_price is not None and not restated and not (
                written if review.max_price is None else len(numbers) > 1):
            # "評価高いのを優先して" gave "$0 to $10", "音楽がいいゲームがやりたい" 0 to 0 yen: a least to pay that the
            # message does not write, and without an amount in it the most to pay is no better
            review.min_price = None
            review.max_price = review.max_price if written else None
        given = [amount for amount in (review.max_price, review.min_price) if amount is not None]
        if written and len(set(given)) == 2:
            most, least = _usd(review.max_price, review.currency), _usd(review.min_price, review.currency)
            if asked is None or least >= most or least < asked < most:
                return "", {}
            # "10ドルから25ドルの間" to "$10 or less?" was heard as a yes, against its own amounts
            review.filled, review.answer = review.answer == "none", "no" if least >= asked else "yes"
            return "sure", {}
        if written and given:
            several = len(set(AMOUNT_WORDS.findall(text))) > 1
            name = f"{given[0]:g}{'円' if review.currency == 'JPY' else 'ドル'}" if several else ""
            limit = limit_of(message, self.complete, info, name)
            amount = _usd(given[0], review.currency)
            if limit == "can_pay" and (asked is None or amount > asked):
                limit = "at_most"
            if limit == "can_pay":  # "20ドル以上でもいいよ" to "$20 or less?"
                review.max_price = review.min_price = None
                review.filled, review.answer = review.answer == "none", "either"
                return "sure", {}
            if limit in ("at_most", "at_least"):
                review.max_price, review.min_price = (given[0], None) if limit == "at_most" else (None, given[0])
                # "だから安いのだって！20ドルまで" with a lower limit that the user's earlier words speak against
                settled = {floor.id: "remove"} if limit == "at_most" and floor and amount > floor.value \
                    and self._wants_cheap(history, "", info) else {}
                if asked is None or (amount > asked if limit == "at_most" else amount < asked):
                    if limit == "at_least" and review.answer == "yes":  # "15ドル以上なら" to "$20 or less?"
                        review.answer = "none"
                    return "", settled
                review.filled, review.answer = review.answer == "none", "yes" if limit == "at_most" else "no"
                return "sure", settled
            if limit != "none":
                return "", {}
            # "友達は60ドルのやつ買ってた"; "基本無料のしか触ってない" says something of money all the same
            stray, given, review.max_price, review.min_price = True, [], None, None
        if asked is None:  # an amount that is only the set one again changes nothing
            set_already = [item.value for item in held.values()]
            given = [amount for amount in given if _usd(amount, review.currency) not in set_already]
        touched = {item.id for item in held.values() if review.verdicts.get(item.id, "keep") != "keep"}
        if asked is None and not (held and (given or touched or floor)):
            return "", {}
        money = self._money(pending, history, items, message, info)
        if money in ("", "other"):
            if stray and review.answer == "no":  # the no came with an amount that is not about paying
                review.answer = "none"
            return "", {}
        if money == "more" and cap and asked is not None and review.answer == "yes":
            return "", {}  # "あ、そのくらいだとむしろ助かる！" to a lower budget: the two disagree, and the limit is not lifted
        answer = {"less": "yes", "ok": "yes", "any": "either"}.get(money, "no" if review.answer == "no" else "either")
        sure = info.get("tone") == "changes" or money != "more" and (money != "less" or review.answer == "yes")
        if asked == 0 and answer == "yes" and review.answer != "yes":  # "無料じゃなくてもいいけど、安いのがいい", "大丈夫です"
            answer = "either"
        # one of the two does not hear money in "怖いの本当に無理だからね？", and "特にこだわりない" is the answer about a tag
        doubtful = review.answer == "none" if asked is not None else not (money == "less" and touched)
        # "いいね、2番目の面白そう" is a yes to no budget: only a leaning is heard in a message that is about nothing listed
        about = [item.id for item in held.values()] if asked is None else ["q"] + ["none"] * (money in ("less", "more"))
        listed = self._listed(items, pending)
        topic = self._topic(listed, message, info) if doubtful else ""
        if doubtful and topic not in about:
            return "", {}
        settled: dict[str, str] = {}
        lower = _usd(review.max_price, review.currency)  # an amount in other words: "五百円玉ひとつなら"
        most = asked if asked is not None else cap.value if cap else None
        if money == "less" and floor:
            settled[floor.id] = "remove"
            if floor.pressed or not self._wants_cheap(history, message, info):
                if asked is not None and (topic or self._topic(listed, message, info)) != "q":
                    # "怖いの本当に無理だからね？" to the next budget question: about something else, and no wish for dearer games
                    review.answer = "none" if review.answer == "no" else review.answer
                    return "", {}
                lower, answer = None, review.answer if review.answer == "yes" else "none"
            elif asked is None and not cap:
                lower, most = floor.value, float("inf")
        elif money in ("more", "any"):
            if cap and (cap.id in touched or given and asked is None):
                settled[cap.id] = "remove"
            if floor and money == "any" and floor.id in touched:
                settled[floor.id] = "remove"
        if asked is None and not settled and not given:
            return "", {}
        review.max_price = lower if money == "less" and None not in (lower, most) and lower < most else None
        review.min_price, review.currency, review.budget_settled = None, None, True
        if asked is None:
            return "", settled
        review.filled, review.answer = review.answer == "none", answer
        return "" if answer == "none" else "sure" if sure else "check", settled

    def _wants_cheap(self, history: list[dict], message: str, info: dict) -> bool:
        """Whether the user's own words, in this message ("" to leave it out) or an earlier one, ask for cheap games.
        "高いのがいいなんて言ってない" of a lower limit takes that back and does not."""
        typed = dict.fromkeys(text for text in (message, *(turn["user"] for turn in reversed(history))) if text)
        return any(self._stances(text, [CHEAP_GAMES], info) == ["want"] for text in typed)

    def _offer_reply(self, offer: Offer, message: str, lang: str, info: dict) -> str | None:
        """Whether the message takes the offer: "accept", "decline" or "other" (OFFER_REPLY_PROMPT). None when the
        call fails: the review's own answer then stands."""
        question = question_text(self.names, offer.key, lang, offer).split("（")[0]
        try:
            raw = self.complete([{"role": "system", "content": OFFER_REPLY_PROMPT},
                                 {"role": "user", "content": f"ユーザの前の発言にあった言葉: 「{offer.words}」\n"
                                                             f"システムの提案（その言葉の代わり）: 「{question}」\n"
                                                             f"ユーザの返事: 「{message}」"}],
                                OFFER_REPLY_SCHEMA)
        except (OSError, ValueError) as error:
            info["offer_reply"] = repr(error)
            return None
        info["offer_reply"] = reply = raw.get("reply") if isinstance(raw, dict) else None
        return reply if reply in OFFER_REPLIES else None

    def _stances(self, message: str, labels: list[list[str]], info: dict) -> list[str]:
        """For each of the things, whether the message alone wants it ("want"), wants none of it ("avoid") or neither
        ("none"); "" when the call fails."""
        try:
            raw = self.complete([{"role": "system", "content": REREAD_PROMPT},
                                 {"role": "user", "content": reread_text(message, labels)}],
                                reread_schema(len(labels)))
        except (OSError, ValueError) as error:
            raw = repr(error)
        info.setdefault("reread", []).append({"message": message, "of": [names[0] for names in labels], "raw": raw})
        answers = [raw.get(f"p{number}") if isinstance(raw, dict) else None for number in range(len(labels))]
        return [answer.get("stance") if isinstance(answer, dict) and answer.get("stance") in STANCES else ""
                for answer in answers]

    def _side(self, name: str, message: str, info: dict) -> str:
        """The side of the thing that the message alone speaks on ("for", "against" or "none"); "" when the call
        fails."""
        try:
            raw = self.complete([{"role": "system", "content": SIDE_PROMPT},
                                 {"role": "user", "content": f"あるもの: 「{name}」\n発言: 「{message}」"}], SIDE_SCHEMA)
        except (OSError, ValueError) as error:
            raw = repr(error)
        info.setdefault("sides", {})[name] = raw
        side = raw.get("side") if isinstance(raw, dict) else None
        return side if side in SIDES else ""

    def _objects(self, item: Item, question: list[str], message: str, info: dict) -> bool:
        """Whether the message objects to the reading of the item; no when the call fails."""
        try:
            raw = self.complete([{"role": "system", "content": OBJECTION_PROMPT},
                                 {"role": "user", "content": objection_text(item, question, message)}],
                                OBJECTION_SCHEMA)
        except (OSError, ValueError) as error:
            raw = repr(error)
        info.setdefault("objects", {})[item.id] = raw
        return isinstance(raw, dict) and raw.get("objects") == "yes"

    def _protests(self, pending: str, answer: str, answered: str, history: list[dict], items: list[Item], message: str,
                  info: dict, misread: Callable[[], bool]) -> bool:
        """Whether the message, which the review took for this answer to the question on screen, is no answer but a
        protest about how the system took the user. No when a call fails. It must not speak to the question
        (ADDRESS_PROMPT), and it must object (OBJECTION_PROMPT); and as "なんでそんなケチらなきゃいけないの" to "$10 or less?" does
        that too, one of these as well:
        - There is something to object to: the message is about one of the conditions (TOPIC_PROMPT), or about nothing it
          names while one of them was `misread`.
        - The answer goes the wrong way: "友達とって書いたよね？" to "Co-op?" repeats a wish, and the review heard a no. For a
          tag or a studio, the side the message speaks on (SIDE_PROMPT) says so. For a budget that is settled before
          (_budget; `answered`), and what is left is a no that points out a misreading ("え、逆なんだけど"), and a protest
          that names nothing ("無理って言ったじゃん")."""
        text = address_text(history, items, self.names, pending, message)
        to, found = self._speaks_to(pending, history, items, message, info), info["address"]
        if to not in ("reading", "other") or \
                choose(self.complete, "objects", OBJECTION_PROMPT, text, ["yes", "no"], found) != "yes":
            return False
        listed = self._listed(items, pending)
        if "about" in info:  # asked before (_budget)
            topic = found["about"] = info["about"] if info["about"] in ["none", *(key for key, _ in listed)] else ""
        else:
            topic = self._topic(listed, message, found)
        if not topic:
            return False
        if topic not in ("q", "none") or topic == "none" and misread():
            return True
        if pending.startswith("price:"):
            return answer == "no" and to == "reading" or bool(answered) and topic == "none"
        found["side"] = self._side(_label(self.names, pending, "ja"), message, info)
        return found["side"] == {"no": "for", "yes": "against"}.get(answer)

    def _reread(self, state: ChatState, pending: str | None, history: list[dict], items: list[Item], review: Review,
                linked: dict, message: str, lang: str, decided: str | None, answered: str, settled: set[str],
                info: dict) -> tuple[dict, dict[str, str], set[str]]:
        """Reads the user's own words again, one message at a time and without the conversation, and compares: the
        links with the polarity put right, the conditions this settles (item id -> "reverse" / "remove" / "keep"),
        and those that at least go.

        - A condition the review would change, against the messages it was read from. When one says the opposite and
          none speaks for it, the system had misread it, whatever the review makes of the protest: it turns round (a
          base game goes), and what was read right from the same message stays. When they say nothing of the condition
          and the user now objects to it by name, it goes. The words of such a protest do not also answer the
          question on screen, unless they name it.
          A base game goes only when the second look agrees. That a message says the opposite needs two answers: the
          reread, and the side it speaks on (SIDE_PROMPT), which hears the protests among the earlier messages.
        - An answer that does not name the question, before anything else: the review takes "え、逆なんだけど" for a no to the
          budget on screen ("more than $5"). When it is a protest (_protests), it answers nothing, and what it protests
          about is looked for as after any other message the review makes nothing of.
        - Every condition, when the review makes nothing of the message, or only a no to the question about a tag or
          studio that does not name it, or a condition said once more: this can be a protest it did not take for one,
          or small talk. So a condition the user's words speak against turns round only when the message, asked about
          alone (OBJECTION_PROMPT), objects to how the system took them.
        - A condition the message speaks of (speaks_of), against the side the message alone takes (SIDE_PROMPT). The
          review sees 嫌 in "インディー嫌だなんて言った？" and drops the wish it defends: that stays when the message objects to
          something (OBJECTION_PROMPT) and speaks for the condition as it is. (Not for a budget: qwen3.5:9b puts
          "10ドルより高くていいなんて言った？" into a plain sentence the wrong way round.) And one that the review leaves although
          the message speaks against it goes if the second look agrees.
        - A thing the message is said to rule out, or to turn round: when the message alone wants it, it is wanted.
          "やっぱり一人用がいい" gives up co-op, and the review took it for a dislike of both."""
        changing = {item.id for item in items if review.verdicts.get(item.id, "keep") != "keep"} - settled
        sides: dict[str, str] = {}
        sources: dict[str, dict[str, str]] = {}

        def side(item: Item) -> str:
            if item.id not in sides and lifted(item, message, linked["links"]):  # the LLM turned "3Dでもいいよ" into "3Dでなくていい"
                sides[item.id] = "for"
            if item.id not in sides:
                sides[item.id] = self._side(item.labels[0], message, info)
            return sides[item.id]

        def heard(source: str) -> dict[str, str]:
            """What an earlier message says of each condition read from it, read once."""
            if source not in sources:
                read = [item for item in items if source in item.origin]
                sources[source] = {}
                for item, stance in zip(read, self._stances(source, [item.labels for item in read], info)):
                    if _other_number(item.labels, source):  # "3Dゲームが苦手です" says nothing of 2D
                        stance = "none"
                    # an earlier protest that put the condition right ("インディー嫌だなんて言った？") reads here like the dislike
                    # it denies, and the next message turned the condition round again
                    elif item.kind in PRESENT and stance == AGAINST[item.kind] and self._side(
                            item.labels[0], source, info["reread"][-1]) == SIDE_OF[item.kind]:
                        stance = PRESENT[item.kind]
                        info.setdefault("defended", {}).setdefault(item.id, []).append(source)
                    sources[source][item.id] = stance
            return sources[source]

        def misread(some: list[Item]) -> list[Item]:
            """Those that a message of the user says the opposite of, while none speaks for them."""
            stances = {item.id: [heard(source)[item.id] for source in item.origin] for item in some if item.kind in PRESENT}
            return [item for item in some if item.id in stances and AGAINST[item.kind] in stances[item.id]
                    and PRESENT[item.kind] not in stances[item.id]]

        def grounded_links() -> tuple[list[dict], list[dict]]:
            """The links whose words are in the message, and those of them that are no games."""
            said = [link for link in linked.get("links") or [] if link["ids"]
                    and grounded(link["text"], link.get("english", ""), message)]
            return said, [link for link in said if not link["ids"][0].isdigit()]

        said, links = grounded_links()
        protest = False
        asked = [_label(self.names, pending, "ja"), _label(self.names, pending, "en")] if pending else []
        price_words = (pending or "").startswith("price:") and nlu.is_price(review.quote) \
            and grounded(review.quote, "", message)
        named = names_item(asked, review.quote) or price_words or \
            any(grounded(name, "", review.quote) for name in asked)
        if review.answer != "none" and not decided and answered != "sure" and (review.quote or answered) and not (
                names_item(asked, message) or price_words) \
                and self._protests(pending, review.answer, answered, history, items, message, info,
                                   lambda: bool(misread(items))):
            protest = True
            linked = self._unanswered(review, linked, pending, [], message, info)
            said, links = grounded_links()
        beside_question = review.answer == "no" and not named and not (pending or "").startswith("price:")
        # a condition named as it stands: said once more, or "インディー嫌だなんて言った？" of one that is excluded
        standing = {(item.kind, item.value) for item in items}
        others = [link for link in linked.get("links") or [] if link["ids"] and pending not in link["ids"]
                  and not any((link["polarity"], key) in standing for key in link["ids"])]
        spoken = {item.id for item in items if item.kind in PRESENT and speaks_of(item, message, said, asked)}
        if spoken & changing:
            # "ゾンビはやっぱりいてもいい" with horror excluded too: the review marked horror "want", to say that it stays, and
            # the second look agreed. What the message does not speak of does not turn into a wish beside what it does
            for item in items:
                if item.kind == "exclude" and item.id in changing - spoken and review.verdicts[item.id] == "reverse":
                    review.verdicts[item.id] = "keep"
                    changing.discard(item.id)
                    info.setdefault("not_spoken_of", []).append(item.id)
        for item in items:  # not a base game: one that the message names goes without a second look (_confirm)
            if item.kind == "anchor" or item.id not in spoken - changing:
                continue
            if side(item) == OTHER_SIDE[item.kind]:
                review.verdicts[item.id] = "remove"  # if the second look agrees
                changing.add(item.id)
            elif side(item) == SIDE_OF[item.kind]:  # for the reply: said again, not new
                info.setdefault("agrees", []).append(item.id)
        if protest:  # the words of the protest take back only what they are about
            about = spoken | {info["address"]["about"]}
            for item in items:
                if item.id in changing - about and not (item.kind.endswith("_price") and nlu.is_price(message)):
                    review.verdicts[item.id] = "keep"
                    changing.discard(item.id)
        quiet = not changing and not settled and not decided and not others and \
            (review.answer == "none" or review.filled or beside_question)
        known: dict[str, str] = {}
        unsaid: set[str] = set()
        seen: dict[str, list[str]] = {item.id: [] for item in items}
        asked_of = [item for item in items if item.kind in PRESENT and (item.id in changing or quiet or protest)]
        for item in asked_of:
            seen[item.id] = [heard(source)[item.id] for source in item.origin]
        wrong = {item.id: item for item in misread(asked_of)}
        # one wrong answer must not turn a right condition round. Of a game the reread is less sure ("Rustっぽいの"
        # came back as "avoid"): the second look must agree
        games = [item for item in wrong.values() if item.kind == "anchor"]
        if games:  # read as a protest, not as an answer, whose words would count for the question only
            as_protest = replace(review, answer="none", verdicts={item.id: "reverse" for item in games})
            agreed = self._confirm(state, pending, history, games, as_protest, {}, message, lang, info)
            for item in games:
                if agreed.get(item.id) != "remove":
                    del wrong[item.id]
        question = asked[:1] if pending and not pending.startswith("price:") else []
        if quiet:  # nothing else says that the message is a protest, so that is asked
            for item in [item for item in wrong.values() if item.kind != "anchor"]:
                if not self._objects(item, question, message, info):
                    del wrong[item.id]
        known.update({i: "remove" if item.kind == "anchor" else "reverse" for i, item in wrong.items()})
        # "インディー嫌だなんて言った？" of one that is wanted: it was right all along. Not so one that the user's words never
        # spoke of, nor when the message is no protest ("推理系は昨日クリアして満足した")
        changed = [item for item in asked_of if item.id in changing and item.id not in wrong]
        stays = [item for item in changed if item.id in spoken and set(seen[item.id]) != {"none"}
                 and side(item) == SIDE_OF[item.kind]
                 and self._objects(item, question, message, info)]
        for item in changed:
            if item in stays:
                continue
            if set(seen[item.id]) == {"none"} and names_item(item.labels, message):
                unsaid.add(item.id)
            # one that was read right and that the message does not speak of stays when it is a protest about another
            # of the same words, or when it takes another back and says nothing against this one
            elif PRESENT[item.kind] in seen[item.id] and item.id not in spoken and (
                    any(set(item.origin) & set(other.origin) for other in [*wrong.values(), *stays])
                    or any(other.id in spoken for other in changed) and side(item) != OTHER_SIDE[item.kind]):
                known[item.id] = "keep"
        review.verdicts.update(known)
        if wrong:
            info["misread"] = {"quiet": quiet, "items": dict(known)}
        about_kept = any(speaks_of(item, review.quote, [], []) for item in stays)  # its words are no answer
        if (wrong or about_kept) and not decided and answered != "sure" and review.answer != "none" and not named \
                and info.get("address", {}).get("to") != "both":
            linked = self._unanswered(review, linked, pending, asked, message, info)
            links = grounded_links()[1]
        for item in stays:
            known[item.id] = review.verdicts[item.id] = "keep"
            info.setdefault("agrees", []).append(item.id)
        if known:  # the words of the protest name the misread condition, not a new one beside it ("ストーリー")
            settled = [item for item in items if item.id in known]
            beside = [link for link in links if not set(link["ids"]) & {item.value for item in settled} and any(
                same_words(words, item.labels) for item in settled for words in (link["text"], link.get("english", "")))]
            # nor do they put it back on the side it was wrongly on ("インディーは別に嫌じゃないよ？")
            beside += [link for link in linked["links"] if any(item.value in link["ids"] and item.kind == link["polarity"]
                                                              for item in settled if known[item.id] == "reverse")]
            # nor do they say anything new of one that stays ("協力嫌いって言ったっけ？", linked to online co-op too)
            beside += [link for link in linked["links"] if any(item.value in link["ids"] and (
                item.kind != "anchor" or link["polarity"] == "exclude") for item in stays)]
            gone = {key for link in beside for key in link["ids"]}
            linked = {**linked, "links": [link for link in linked["links"] if link not in beside],
                      "include": [k for k in linked["include"] if k not in gone],
                      "exclude": [k for k in linked["exclude"] if k not in gone]}
            links = [link for link in links if link not in beside]
        held = {item.value: item for item in items if item.kind in ("include", "exclude") and item.id not in known}
        settled_no = {item.value for item in items if item.kind == "exclude" or item.id in known} | {pending}
        in_doubt = [link for link in links if link["polarity"] == "exclude" and not set(link["ids"]) & settled_no or any(
            held[key].id in changing and held[key].kind == "exclude" for key in link["ids"] if key in held)]
        if in_doubt:
            labels = [[_label(self.names, link["ids"][0], "ja"), _label(self.names, link["ids"][0], "en")] for link in links]
            wanted = [link for link, stance in zip(links, self._stances(message, labels, info)) if stance == "want"]
            # "ホラーが好きなんて言った？" of a condition is no wish for it
            wanted = [link for link in wanted if link not in in_doubt or not set(link["ids"]) & set(held)
                      or self._side(link["text"], message, info) != "against"]
            keys = {key for link in wanted if link in in_doubt for key in link["ids"]}
            keys -= {item.value for item in items if only_lifted(item, message, links)}
            for item in items:
                if item.id not in known and item.kind in ("include", "exclude") and item.value in keys:
                    known[item.id] = "keep" if item.kind == "include" else "reverse"
                    review.verdicts[item.id] = known[item.id]
            if keys:
                new = [{**link, "polarity": "include"} if set(link["ids"]) & keys else link for link in linked["links"]]
                include = list(dict.fromkeys(linked["include"] + [k for k in linked["exclude"] if k in keys]))
                linked = {**linked, "links": new, "include": include,
                          "exclude": [k for k in linked["exclude"] if k not in keys]}
                info["wished"] = sorted(keys)
        return linked, known, unsaid

    def _unanswered(self, review: Review, linked: dict, pending: str | None, names: list[str], message: str,
                    info: dict) -> dict:
        """The links when the message, a protest, answers nothing: without the asked thing, which the review took from
        the question, unless the message has its words (one of `names`). An amount that the message does not write is
        the question's too."""
        review.answer = "none"
        info["answer_of_protest"] = True
        if not pending:
            return linked
        if pending.startswith("price:") and not nlu.is_price(message):
            written = {float(number) for number in re.findall(r"\d+(?:\.\d+)?", _plain(message))}
            review.max_price, review.min_price = (amount if amount in written else None
                                                  for amount in (review.max_price, review.min_price))
        links = []
        for link in linked["links"]:
            if pending in link["ids"] and not (names_item(names, link["text"]) and quoted(link["text"], message)):
                link = {**link, "ids": [key for key in link["ids"] if key != pending]}
                if not link["ids"]:
                    continue
            links.append(link)
        kept = {key for link in links for key in link["ids"]}
        return {**linked, "links": links, "include": [k for k in linked["include"] if k != pending or k in kept],
                "exclude": [k for k in linked["exclude"] if k != pending or k in kept]}

    def _confirm(self, state: ChatState, pending: str | None, history: list[dict], items: list[Item], review: Review,
                 linked: dict, message: str, lang: str, info: dict) -> dict[str, str]:
        """The second look (read_confirm) at what the review would change and the message would exclude; {} and no
        call when there is nothing. When the call fails, what the message names goes and the rest stays."""
        changing = [item for item in items if review.verdicts.get(item.id, "keep") != "keep"]
        named = {item.id: "remove" for item in changing if names_item(item.labels, message)}
        # a base game the message names is dropped on the review's word
        settled = {item.id: "remove" for item in changing if item.kind == "anchor" and item.id in named}
        # an exclusion that the message lifts in plain words, and the wish for the other of two that came with it
        free = [item for item in items if lifted(item, message, linked.get("links") or [])]
        settled.update({item.id: "remove" for item in changing if item in free or item.kind == "include" and any(
            _other_number(item.labels, label) for other in free for label in other.labels)})
        doubtful = [item for item in changing if item.id not in settled]
        if CONFIRM_EXCLUSIONS:
            doubtful += new_exclusions(linked, state, pending, message)
        if not doubtful:
            return settled
        messages = [{"role": "system", "content": CONFIRM_PROMPT},
                    {"role": "user", "content": confirm_text(history, doubtful, message, self.names, lang)}]
        schema = confirm_schema(doubtful)
        said = [turn["user"] for turn in history if turn.get("user")] + [message]
        for _ in range(TRIES):
            try:
                info["confirm"] = self.complete(messages, schema)
            except (OSError, ValueError) as error:
                info["confirm_failed"] = repr(error)
                return named
            if isinstance(info["confirm"], dict) and info["confirm"]:
                return settled | read_confirm(info["confirm"], doubtful, message, said, review, pending,
                                              info.get("defended"), new_wishes(linked, state, pending, message))
        info["confirm_failed"] = "invalid output"
        return named


def _unchanged(state: ChatState, info: dict, reason: str) -> ContextReading:
    return ContextReading(state=state, fallback=reason, info={**info, "path": "fallback"})


def _what_was_read(state: ChatState, pending: str | None, changes: dict) -> tuple[RecentRead, RecentAnswer | None]:
    """What the message put into the state (the new mentions, the keys turned round on their new side, the answer's
    effect, the stated prices), and the question it answered."""
    include = list(dict.fromkeys(changes["added"]["include"] + [k for k in changes["reversed"] if k in state.exclude]))
    exclude = list(dict.fromkeys(changes["added"]["exclude"] + [k for k in changes["reversed"] if k in state.include]))
    max_price, min_price = changes["max_price"], changes["min_price"]
    answer = changes["answer"]
    answered = None
    if pending and answer in ANSWER_TO_BUTTON:
        answered = RecentAnswer(key=pending, answer=ANSWER_TO_BUTTON[answer])
        if pending.startswith("price:"):
            if max_price is None and min_price is None and answer in ("yes", "no"):
                amount = float(pending.split(":", 1)[1])
                max_price, min_price = (amount, None) if answer == "yes" else (None, amount)
        elif answer == "yes":
            include.append(pending)
        elif answer == "no":
            exclude.append(pending)
    read = RecentRead(include=include, exclude=exclude, anchors=changes["added"]["anchors"],
                      relation=changes["relation"], max_price=max_price, min_price=min_price)
    return read, answered
