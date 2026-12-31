import { createContext, useContext, useState, type ReactNode } from "react";
import type { Lang } from "./types/recommend";
import type { Answer, Attribute, Offer, Relation } from "./types/dialogue";

interface DialogueDict {
  modeLive: string;
  modeReplay: string;
  welcomeTitle: string; // said by the concierge
  welcomeBody: string;
  examplesLabel: string;
  livePlaceholder: string;
  examples: string[]; // what to try first, as buttons under the greeting
  answerPlaceholder: string; // the input's hint while a question waits for its answer
  answerHint: string;
  reading: string; // while the server reads a typed message
  searching: string; // ... and then looks for games, up to its reply
  noAnswer: string; // the connection ended before the reply
  newChat: string;
  stateEmpty: string;
  stateHelp: string;
  change: {
    want: (label: string) => string;
    avoid: (label: string) => string;
    confirmed: (label: string) => string;
    removed: (label: string) => string;
    budget: (range: string) => string;
    anchor: (name: string, relation: string) => string;
    anchorCleared: string;
  };
  readNothing: string;
  readFailed: string; // the server could not read the message (turn.user.fallback): the conditions are unchanged
  unmatched: (words: string[]) => string;
  weighed: (words: string[], picks: number) => string; // no tag either, but the LLM's picks took the words into account
  covered: (word: string, tags: string[]) => string; // avoided by the tags that go with the word
  coveredWanted: (word: string, tags: string[]) => string; // wanted: any one of those tags will do
  cardSaid: Record<"similar" | "same_developer" | "reject", (name: string) => string>;
  confirmSaid: (labels: string[]) => string;
  removeSaid: (labels: string[]) => string;
  confirmRelationSaid: string;
  confirm: string;
  remove: string;
  tentative: string;
  tentativeHelp: string;
  noMoreQuestions: string;
  relaxIntro: string;
  relaxNone: string;
  relaxOption: (what: string, count: number, capped: boolean) => string;
  relaxBudget: string;
  relaxAnchor: string;
  clearBudgetSaid: string;
  clearAnchorSaid: string;
  replayNote: string;
  pick: string;
  relationName: Record<Relation | "none", string>;
  opening: (tags: string[], anchor: string | null, relation: Relation | null) => string;
  answers: Record<Answer, string>;
  question: (attribute: Attribute) => string;
  offer: (offer: Offer, label: string) => string; // the question when it offers another tag for the user's words
  offerCovered: (label: string) => string; // the same when the word is already avoided by other tags
  offerYes: (offer: Offer, label: string) => string;
  offerNo: string;
  listIntro: (count: number) => string;
  closeOnes: (count: number) => string; // follows the reply when some of the cards meet only some conditions
  picked: (count: number, close: number) => string; // heading of the games the LLM put first
  allMet: (count: number) => string; // the list's two parts, when some games meet only some of the conditions
  someMet: (count: number) => string;
  noneMetAll: string;
  listHit: (rank: number) => string;
  stopped: string;
  passed: string;
  state: string;
  want: string;
  avoid: string;
  budget: string;
  anchor: string;
  priceRange: (min: number | null, max: number | null) => string;
  evidenceTag: string;
  evidenceAnchorTag: (anchor: string) => string;
  evidenceStudio: (anchor: string) => string;
  evidenceCoPlay: (anchor: string) => string;
  fans: (count: number, share: number) => string;
  target: string;
  prev: string;
  next: string;
  turnOf: (turn: number, total: number) => string;
  showAll: (count: number) => string;
  showLess: string;
  showMore: (count: number, partial: number) => string; // the live list starts with the top games only
  simulatedAnswer: string;
  why: {
    title: string;
    summary: (pool: number, yesLabel: string, yes: number, no: number) => string;
    reason: string;
    yes: (attribute: Attribute) => string;
    no: (attribute: Attribute) => string;
    entropy: string;
    alternatives: string;
  };
  card: {
    reasonStudio: (anchor: string, studio: string) => string;
    reasonCoPlay: (anchor: string, count: number, share: number) => string;
    reasonAnchorTags: (anchor: string, tags: string[]) => string;
    reasonTags: (tags: string[]) => string;
    released: (year: number) => string;
    players: (count: number) => string;
    hours: (hours: number) => string;
    positive: (share: number, count: number) => string;
    noReviews: string;
    reviewCount: (count: number) => string;
    without: (label: string) => string;
    missing: (label: string) => string;
    more: string;
    details: (reviews: number) => string;
    like: string;
    sameDeveloper: string;
    notThis: string;
    tentative: string;
    tentativeTitle: string;
    writing: string; // in place of a reason the LLM is still writing
  };
}

interface Dict {
  appTitle: string;
  tabRecommend: string;
  recommendForPlayer: string;
  recommendAnonymous: string;
  greeting: string;
  devView: string;
  playerLabel: string;
  anonymous: string;
  player: (index: number, playedCount: number) => string;
  send: string;
  thinking: string;
  empty: string;
  emptyHint: string;
  recommendations: (count: number) => string;
  reasons: string;
  reasonKinds: Record<"tag" | "aspect" | "game" | "studio", string>;
  priceUnknown: string;
  free: string;
  showDescription: string;
  description: string;
  showReviews: string;
  reviews: string;
  loading: string;
  reviewsError: string;
  noReviews: string;
  reviewsShown: (shown: number, total: number) => string;
  reviewsPartial: string;
  machineTranslated: string;
  originalText: string;
  showOriginal: string;
  showTranslation: string;
  recommended: string;
  notRecommended: string;
  played: (hours: number) => string;
  votesUp: (count: number) => string;
  close: string;
  openStore: string;
  tabDialogue: string;
  help: string;
  dialogue: DialogueDict;
  homePath: {
    choosing: string;
    title: string;
    source: Record<"candidate" | "composed" | "default", string>;
    taste: string;
    grounds: string;
    first: string;
  };
}

const ja: Dict = {
  appTitle: "ゲームコンシェルジュ",
  tabRecommend: "おすすめ",
  recommendForPlayer: "選んだプレイヤーの履歴から、遊んでいないゲームをおすすめします。",
  recommendAnonymous: "履歴がないので、遊んだプレイヤーが多い順に表示しています。上でプレイヤーを選ぶと、その履歴からおすすめします。",
  greeting: "こんにちは！どんなゲームをお探しですか？",
  devView: "開発者ビュー",
  playerLabel: "プレイヤー",
  anonymous: "履歴なし（匿名）",
  player: (index, playedCount) => `プレイヤー ${index}（${playedCount}本プレイ）`,
  send: "送信",
  thinking: "考え中…",
  empty: "おすすめできるゲームが見つかりませんでした。",
  emptyHint: "上で別のプレイヤーを選んでみてください。",
  recommendations: (count) => `おすすめ（${count}件）`,
  reasons: "根拠",
  reasonKinds: { tag: "タグ", aspect: "観点", game: "遊んだゲーム", studio: "開発元" },
  priceUnknown: "価格未登録",
  free: "無料",
  showDescription: "ゲームの説明を見る",
  description: "ゲームの説明",
  showReviews: "レビューを見る",
  reviews: "レビュー",
  loading: "読み込み中…",
  reviewsError: "レビューを取得できませんでした",
  noReviews: "レビューがありません",
  reviewsShown: (shown, total) => `${shown}件表示 / 取り込み済み${total.toLocaleString()}件`,
  reviewsPartial: "※ 取り込み済みのレビューのうち一部を表示しています",
  machineTranslated: "機械翻訳",
  originalText: "原文",
  showOriginal: "原文を見る",
  showTranslation: "日本語訳に戻す",
  recommended: "おすすめする",
  notRecommended: "おすすめしない",
  played: (hours) => `プレイ時間 ${hours.toFixed(1)}時間`,
  votesUp: (count) => `参考になった ${count}件`,
  close: "閉じる",
  openStore: "Steamで見る",
  tabDialogue: "対話",
  help: "使い方",
  dialogue: {
    modeLive: "話してみる",
    modeReplay: "評価の記録を再生",
    welcomeTitle: "どんなゲームをお探しですか？",
    welcomeBody:
      "ジャンルや遊び方、予算、似ているゲームを文章で伝えてください。ゲームどうしのつながり（グラフ）から候補を探し、質問しながら一緒に絞り込みます。",
    examplesLabel: "たとえば",
    livePlaceholder: "例：協力プレイできるホラーで、2000円以下のもの",
    answerPlaceholder: "文章でも答えられます（例：いらない、どちらでも、はい。あと安いもの）",
    answerHint: "下の欄に文章で答えても大丈夫です",
    reading: "文章を読み取っています",
    searching: "合うゲームを探しています",
    noAnswer: "途中で接続が切れました。もう一度送ってください。",
    newChat: "新しい会話",
    stateEmpty: "まだありません",
    stateHelp: "話しかけると、読み取った条件がここに集まります。",
    change: {
      want: (label) => `＋ ${label}`,
      avoid: (label) => `避ける：${label}`,
      confirmed: (label) => `確定：${label}`,
      removed: (label) => `外した：${label}`,
      budget: (range) => `予算：${range}`,
      anchor: (name, relation) => `基準：${name}（${relation}）`,
      anchorCleared: "基準のゲームを外した",
    },
    examples: ["協力プレイできるホラーゲーム", "Portalみたいなパズルゲーム", "1000円以下で遊べる短いゲーム"],
    readNothing: "条件を読み取れませんでした。ジャンルやゲーム名を入れて言い直してください。",
    readFailed: "うまく読み取れませんでした。条件はそのままです。",
    weighed: (words, picks) =>
      `${words.map((w) => `「${w}」`).join("")}に合うタグがないので絞り込みには使えませんが、上位 ${picks} 本を選ぶときに考えに入れました。`,
    covered: (word, tags) =>
      `「${word}」というタグはないので、近いタグ（${tags.join("、")}）が付いたゲームを避けて探します。`,
    coveredWanted: (word, tags) =>
      `「${word}」というタグはないので、近いタグ（${tags.join("、")}）のどれかが付いたゲームを探します。`,
    unmatched: (words) =>
      `${words.map((w) => `「${w}」`).join("")}に当てはまるタグが見つからなかったので、条件には入れていません。`,
    cardSaid: {
      similar: (name) => `${name}に近いものがいい`,
      same_developer: (name) => `${name}と同じ開発元のものがいい`,
      reject: (name) => `${name}は違う`,
    },
    confirmSaid: (labels) => `${labels.map((l) => `「${l}」`).join("")}で合っています`,
    removeSaid: (labels) => `${labels.map((l) => `「${l}」`).join("")}は外して`,
    confirmRelationSaid: "基準のゲームとの関係は合っています",
    confirm: "合っている",
    remove: "外す",
    tentative: "仮",
    tentativeHelp: "点線の「仮」は、文章から読み取った条件です。合っていれば ✓、違っていれば ✕ を押してください。",
    noMoreQuestions: "質問ではこれ以上絞り込めません。文章で条件を足すか、カードのボタンで伝えてください。",
    relaxIntro: "条件に合うゲームが見つかりませんでした。どれか1つを外すと、次の本数が見つかります。",
    relaxNone: "条件に合うゲームが見つかりませんでした。条件を1つ外すだけでは見つからないので、言い直すか「新しい会話」で始め直してください。",
    relaxOption: (what, count, capped) => `${what}を外す（${count}${capped ? " 本以上" : " 本"}）`,
    relaxBudget: "予算",
    relaxAnchor: "基準のゲーム",
    clearBudgetSaid: "予算は気にしない",
    clearAnchorSaid: "基準のゲームは外して",
    replayNote:
      "評価用に記録した対話を再生しています。ユーザ役は模擬ユーザ、検索はグラフ（G）です。「次へ」でターンを進めます。自分で話すときは「話してみる」へ。",
    pick: "対話を選ぶ",
    relationName: {
      none: "アンカーなし",
      similar: "似ている",
      same_developer: "同じ開発元",
      co_played: "よく遊ぶ人が遊ぶ",
    },
    opening: (tags, anchor, relation) => {
      const want = tags.map((tag) => `「${tag}」`).join("");
      if (!anchor) return `${want}のゲームを探しています。`;
      if (relation === "same_developer") return `${want}のゲームで、${anchor}と同じ開発元のものがいいです。`;
      if (relation === "co_played") return `${want}のゲームで、${anchor}をよく遊ぶ人が遊んでいるものがいいです。`;
      return `${want}のゲームで、${anchor}みたいなものがいいです。`;
    },
    answers: { yes: "はい", no: "いいえ", no_preference: "どちらでもいい" },
    question: (attribute) => {
      if (attribute.kind === "price") return `${attribute.label} 以下がいいですか？`;
      if (attribute.kind === "studio") return `開発元が ${attribute.label} のゲームがいいですか？`;
      return `「${attribute.label}」のゲームがいいですか？`;
    },
    offer: (offer, label) =>
      `「${label}」のゲーム${offer.side === "include" ? "だけに絞り" : "を外し"}ますか？（「${offer.words}」に合うタグがないので、代わりに）`,
    offerCovered: (label) => `「${label}」のゲームだけに絞りますか？`,
    offerYes: (offer, label) => (offer.side === "include" ? `「${label}」に絞る` : `「${label}」を外す`),
    offerNo: "このままでいい",
    listIntro: (count) => `条件に合いそうなゲームを ${count} 本選びました。`,
    closeOnes: (count) => `近いゲーム（一部の条件だけ合うもの）も ${count} 本、一緒に見せます。`,
    picked: (count, close) => `特におすすめ（${count} 本${close > 0 ? `、うち ${close} 本は一部の条件だけ合うゲーム` : ""}）`,
    allMet: (count) => `すべての条件に合うゲーム（${count} 本）`,
    someMet: (count) => `一部の条件だけ合うゲーム（${count} 本）`,
    noneMetAll: "すべての条件に合うゲームは見つかりませんでした。",
    listHit: (rank) => `探していたゲームが ${rank} 番目に入っていました。`,
    stopped: "質問ではこれ以上絞り込めないので、次の候補を見せます。",
    passed: "見送り",
    state: "いまの条件",
    want: "欲しい",
    avoid: "避けたい",
    budget: "予算",
    anchor: "基準のゲーム",
    priceRange: (min, max) =>
      min != null && max != null
        ? `$${min}〜$${max}`
        : max != null
          ? (max === 0 ? "無料" : `$${max} 以下`)
          : min != null
            ? `$${min} より高い`
            : "指定なし",
    evidenceTag: "タグ",
    evidenceAnchorTag: (anchor) => `${anchor}と共通`,
    evidenceStudio: (anchor) => `${anchor}と同じ開発元`,
    evidenceCoPlay: (anchor) => `${anchor}のファン`,
    fans: (count, share) => `${count.toLocaleString()}人が遊んだ（${(share * 100).toFixed(1)}%）`,
    target: "目標",
    prev: "前へ",
    next: "次へ",
    turnOf: (turn, total) => `ターン ${turn} / ${total}`,
    showAll: (count) => `根拠をすべて見る（${count}）`,
    showMore: (count, partial) =>
      `ほか ${count} 本も見る` + (partial > 0 && partial < count ? `（うち ${partial} 本は一部の条件だけ合うゲーム）` : ""),
    showLess: "閉じる",
    simulatedAnswer: "模擬ユーザの答え",
    why: {
      title: "なぜこの質問？",
      summary: (pool, yesLabel, yes, no) =>
        `いまの候補 ${pool} 本のうち、${yesLabel}は ${yes} 本、そうでないものは ${no} 本です。`,
      reason: "「はい」でも「いいえ」でも候補がほぼ半分に減る質問を、グラフ上の候補の分かれ方から選んでいます。",
      yes: (a) => (a.kind === "price" ? `${a.label} 以下` : a.kind === "studio" ? `開発元 ${a.label}` : `「${a.label}」`),
      no: (a) => (a.kind === "price" ? `${a.label} より高い` : a.kind === "studio" ? "ほかの開発元" : `「${a.label}」なし`),
      entropy: "分かれ方（1 で半々）",
      alternatives: "次点の質問",
    },
    card: {
      reasonStudio: (anchor, studio) => `${anchor}と同じ ${studio} の作品です。`,
      reasonCoPlay: (anchor, count, share) =>
        `${anchor}をよく遊ぶ人の ${(share * 100).toFixed(1)}%（${count.toLocaleString()} 人）が遊んでいます。`,
      reasonAnchorTags: (anchor, tags) => `${anchor}と${tags.map((tag) => `「${tag}」`).join("")}が共通です。`,
      reasonTags: (tags) => `${tags.map((tag) => `「${tag}」`).join("")}に当てはまります。`,
      released: (year) => `${year}年`,
      players: (count) => `${count.toLocaleString()} 人がプレイ`,
      hours: (hours) => `標準プレイ時間 ${hours} 時間`,
      positive: (share, count) => `好評 ${Math.round(share * 100)}%（${count.toLocaleString()} 件）`,
      noReviews: "レビューなし",
      reviewCount: (count) => `レビュー ${count} 件`,
      without: (label) => `${label}なし`,
      missing: (label) => `合わない条件：${label}`,
      more: "もっと見る",
      details: (reviews) => (reviews > 0 ? `レビュー ${reviews} 件・詳細` : "詳細"),
      like: "これに近いもの",
      sameDeveloper: "同じ開発元で",
      notThis: "これは違う",
      tentative: "仮",
      tentativeTitle: "文章から読み取った仮の条件です。合わないゲームも、近い候補として出ることがあります。",
      writing: "おすすめの理由を書いています",
    },
  },
  homePath: {
    choosing: "遊んだゲームから好みを読んで、グラフのたどり方を選んでいます…",
    title: "おすすめの探し方",
    source: {
      candidate: "LLM が候補から選んだ経路",
      composed: "LLM が条件を足して作った経路",
      default: "基本の経路（LLM の答えなし）",
    },
    taste: "読み取った好み",
    grounds: "手がかりのゲーム",
    first: "先に並べる",
  },
};

const en: Dict = {
  appTitle: "Game Concierge",
  tabRecommend: "Recommended",
  recommendForPlayer: "Games this player has not played yet, based on their play history.",
  recommendAnonymous: "No history, so games are shown by number of players. Pick a player above to get recommendations from their history.",
  greeting: "Hi! What kind of game are you looking for?",
  devView: "Developer view",
  playerLabel: "Player",
  anonymous: "No history (anonymous)",
  player: (index, playedCount) => `Player ${index} (${playedCount} games played)`,
  send: "Send",
  thinking: "Thinking…",
  empty: "No games to recommend.",
  emptyHint: "Try another player above.",
  recommendations: (count) => `Recommendations (${count})`,
  reasons: "Reasons",
  reasonKinds: { tag: "Tag", aspect: "Aspect", game: "Played", studio: "Studio" },
  priceUnknown: "No price",
  free: "Free",
  showDescription: "Show description",
  description: "Description",
  showReviews: "Show reviews",
  reviews: "Reviews",
  loading: "Loading…",
  reviewsError: "Could not load reviews",
  noReviews: "No reviews",
  reviewsShown: (shown, total) => `${shown} shown / ${total.toLocaleString()} imported`,
  reviewsPartial: "※ Showing only some of the imported reviews",
  machineTranslated: "Machine translation",
  originalText: "Original",
  showOriginal: "Show the original",
  showTranslation: "Back to the translation",
  recommended: "Recommended",
  notRecommended: "Not recommended",
  played: (hours) => `${hours.toFixed(1)} h played`,
  votesUp: (count) => `${count} helpful`,
  close: "Close",
  openStore: "Open on Steam",
  tabDialogue: "Dialogue",
  help: "How to use",
  dialogue: {
    modeLive: "Talk",
    modeReplay: "Replay an evaluation",
    welcomeTitle: "What kind of game are you looking for?",
    welcomeBody:
      "Tell me a genre, how you like to play, a budget or a game you liked. I search the links between games (a graph) and narrow the list down with you by asking questions.",
    examplesLabel: "For example",
    livePlaceholder: "e.g. a co-op horror game under $15",
    answerPlaceholder: "You can also type an answer (e.g. no, either is fine, yes, and cheap)",
    answerHint: "Or type your answer below",
    reading: "Reading your message",
    searching: "Looking for games",
    noAnswer: "The connection ended early. Please send it again.",
    newChat: "New chat",
    stateEmpty: "None yet",
    stateHelp: "Tell me what you want and the conditions I read gather here.",
    change: {
      want: (label) => `+ ${label}`,
      avoid: (label) => `Avoid: ${label}`,
      confirmed: (label) => `Confirmed: ${label}`,
      removed: (label) => `Dropped: ${label}`,
      budget: (range) => `Budget: ${range}`,
      anchor: (name, relation) => `Base: ${name} (${relation})`,
      anchorCleared: "Dropped the base game",
    },
    examples: ["A co-op horror game", "A puzzle game like Portal", "A short game under $5"],
    readNothing: "No condition could be read. Try again with a genre or a game's name.",
    readFailed: "Sorry, I couldn't read that. Your conditions are unchanged.",
    weighed: (words, picks) =>
      `There is no tag for ${words.map((w) => `"${w}"`).join(", ")}, so it does not narrow the list, but I had it in mind when choosing the top ${picks}.`,
    covered: (word, tags) =>
      `There is no tag for "${word}", so I leave out games with the tags close to it (${tags.join(", ")}).`,
    coveredWanted: (word, tags) =>
      `There is no tag for "${word}", so I look for games with any of the tags close to it (${tags.join(", ")}).`,
    unmatched: (words) => `I found no tag for ${words.map((w) => `"${w}"`).join(", ")}, so it is not one of the conditions.`,
    cardSaid: {
      similar: (name) => `Something like ${name}`,
      same_developer: (name) => `By the same developer as ${name}`,
      reject: (name) => `Not ${name}`,
    },
    confirmSaid: (labels) => `Yes, ${labels.join(", ")}`,
    removeSaid: (labels) => `Drop ${labels.join(", ")}`,
    confirmRelationSaid: "Yes, that relation to the reference game",
    confirm: "Right",
    remove: "Remove",
    tentative: "tentative",
    tentativeHelp: "Dashed conditions were read from your text and are tentative. ✓ if right, ✕ if wrong.",
    noMoreQuestions: "Questions can't narrow it down further. Add a condition in words, or use a card's buttons.",
    relaxIntro: "No game fits. Dropping one of these would find:",
    relaxNone: "No game fits, and dropping one condition is not enough. Say it another way, or start over.",
    relaxOption: (what, count, capped) => `Drop ${what} (${count}${capped ? "+" : ""})`,
    relaxBudget: "the budget",
    relaxAnchor: "the reference game",
    clearBudgetSaid: "Any price is fine",
    clearAnchorSaid: "Drop the reference game",
    replayNote:
      "Replaying a dialogue recorded for evaluation: a simulated user talks to the graph retriever (G). 'Next' moves on a turn. To talk yourself, go to 'Talk'.",
    pick: "Choose a dialogue",
    relationName: {
      none: "No anchor",
      similar: "Similar",
      same_developer: "Same developer",
      co_played: "Played by its fans",
    },
    opening: (tags, anchor, relation) => {
      const want = tags.join(", ");
      if (!anchor) return `I'm looking for a game tagged ${want}.`;
      if (relation === "same_developer") return `A game tagged ${want}, by the same developer as ${anchor}.`;
      if (relation === "co_played") return `A game tagged ${want} that people who play ${anchor} a lot also play.`;
      return `A game tagged ${want}, something like ${anchor}.`;
    },
    answers: { yes: "Yes", no: "No", no_preference: "Doesn't matter" },
    question: (attribute) => {
      if (attribute.kind === "price") return `Should it cost ${attribute.label} or less?`;
      if (attribute.kind === "studio") return `Should it be made by ${attribute.label}?`;
      return `Do you want it to be "${attribute.label}"?`;
    },
    offer: (offer, label) =>
      `${offer.side === "include" ? "Show only" : "Leave out"} games tagged "${label}"? (There is no tag for "${offer.words}".)`,
    offerCovered: (label) => `Show only games tagged "${label}"?`,
    offerYes: (offer, label) => (offer.side === "include" ? `Only "${label}"` : `Leave out "${label}"`),
    offerNo: "Keep it as it is",
    listIntro: (count) => `Here are ${count} games that may fit.`,
    closeOnes: (count) => ` I also show ${count} close ${count === 1 ? "game that meets" : "games that meet"} only some of them.`,
    picked: (count, close) => `Top picks (${count}${close > 0 ? `, ${close} of them meeting only some conditions` : ""})`,
    allMet: (count) => `Meets every condition (${count})`,
    someMet: (count) => `Meets only some conditions (${count})`,
    noneMetAll: "No game meets every condition.",
    listHit: (rank) => `The game you wanted is number ${rank}.`,
    stopped: "Questions can't narrow it down further, so here are the next games.",
    passed: "Passed",
    state: "Current conditions",
    want: "Want",
    avoid: "Avoid",
    budget: "Budget",
    anchor: "Reference game",
    priceRange: (min, max) =>
      min != null && max != null
        ? `$${min}–$${max}`
        : max != null
          ? (max === 0 ? "free" : `up to $${max}`)
          : min != null
            ? `over $${min}`
            : "any",
    evidenceTag: "Tag",
    evidenceAnchorTag: (anchor) => `Shared with ${anchor}`,
    evidenceStudio: (anchor) => `Same developer as ${anchor}`,
    evidenceCoPlay: (anchor) => `Fans of ${anchor}`,
    fans: (count, share) => `${count.toLocaleString()} played it (${(share * 100).toFixed(1)}%)`,
    target: "Target",
    prev: "Back",
    next: "Next",
    turnOf: (turn, total) => `Turn ${turn} / ${total}`,
    showAll: (count) => `All evidence (${count})`,
    showMore: (count, partial) =>
      `Show ${count} more` + (partial > 0 && partial < count ? ` (${partial} meet only some conditions)` : ""),
    showLess: "Close",
    simulatedAnswer: "Simulated user's answer",
    why: {
      title: "Why this question?",
      summary: (pool, yesLabel, yes, no) =>
        `Of the ${pool} candidates, ${yes} are ${yesLabel} and ${no} are not.`,
      reason: "It picks the question that cuts the candidates about in half whether you say yes or no, from how they split on the graph.",
      yes: (a) => (a.kind === "price" ? `${a.label} or less` : a.kind === "studio" ? `by ${a.label}` : `"${a.label}"`),
      no: (a) => (a.kind === "price" ? `over ${a.label}` : a.kind === "studio" ? "by others" : `not "${a.label}"`),
      entropy: "Split (1 = half and half)",
      alternatives: "Runner-ups",
    },
    card: {
      reasonStudio: (anchor, studio) => `Made by ${studio}, like ${anchor}.`,
      reasonCoPlay: (anchor, count, share) =>
        `${(share * 100).toFixed(1)}% of ${anchor}'s regular players (${count.toLocaleString()}) play it.`,
      reasonAnchorTags: (anchor, tags) => `Shares ${tags.join(", ")} with ${anchor}.`,
      reasonTags: (tags) => `Matches ${tags.join(", ")}.`,
      released: (year) => `${year}`,
      players: (count) => `${count.toLocaleString()} players`,
      hours: (hours) => `typical playtime ${hours} h`,
      positive: (share, count) => `${Math.round(share * 100)}% positive (${count.toLocaleString()})`,
      noReviews: "No reviews",
      reviewCount: (count) => `${count} review${count === 1 ? "" : "s"}`,
      without: (label) => `no ${label}`,
      missing: (label) => `not met: ${label}`,
      more: "More",
      details: (reviews) => (reviews > 0 ? `${reviews} review${reviews === 1 ? "" : "s"} · details` : "Details"),
      like: "More like this",
      sameDeveloper: "Same developer",
      notThis: "Not this",
      tentative: "tentative",
      tentativeTitle: "Read from your text, not confirmed: games without it may be shown as close matches.",
      writing: "Writing why it fits",
    },
  },
  homePath: {
    choosing: "Reading this player's taste and choosing a path through the graph…",
    title: "How these were found",
    source: {
      candidate: "A path the LLM picked",
      composed: "A path the LLM made by adding conditions",
      default: "The basic path (no answer from the LLM)",
    },
    taste: "Taste",
    grounds: "Read from",
    first: "First",
  },
};

const DICTS: Record<Lang, Dict> = { ja, en };

interface Ctx {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: Dict;
}

const LangContext = createContext<Ctx | null>(null);

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>("ja");
  return (
    <LangContext.Provider value={{ lang, setLang, t: DICTS[lang] }}>
      {children}
    </LangContext.Provider>
  );
}

export function useI18n(): Ctx {
  const ctx = useContext(LangContext);
  if (!ctx) throw new Error("useI18n must be used within LangProvider");
  return ctx;
}
