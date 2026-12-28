import { useEffect } from "react";
import { createPortal } from "react-dom";
import { useI18n } from "../i18n";
import styles from "./HelpModal.module.css";

interface Props {
  onClose: () => void;
}

interface Step {
  icon: string;
  title: string;
  body: string;
  examples?: string[]; // things to type, as they are
}

const STEPS_JA: Step[] = [
  {
    icon: "💬",
    title: "遊びたいゲームを文章で伝える",
    body: "ジャンル、遊び方、予算、好きなゲームなどを、思いつくまま書いてください。合いそうなゲームを理由つきで見せます。",
    examples: ["協力プレイできるホラーで、2000円以下", "Portalみたいなパズル", "10ドルから30ドルのRPG"],
  },
  {
    icon: "❓",
    title: "質問に答えて絞り込む",
    body: "候補を絞るための質問が出ます。ボタンでも、文章でも答えられます。質問に答えず、別の希望を書いてもかまいません。",
    examples: ["はい", "どっちでもいい", "いらない。あと10ドル以下で"],
  },
  {
    icon: "🔄",
    title: "途中で気が変わっても大丈夫",
    body: "前に言ったことは、いつでも言い直せます。条件が入れかわり、選び直します。",
    examples: ["やっぱり一人で遊びたい", "3Dでもいいよ", "グロいのは避けたい", "最初からやり直したい"],
  },
  {
    icon: "📋",
    title: "「いまの条件」を確かめる",
    body: "読み取った条件は「いまの条件」に並びます。点線の「仮」は文章から読み取ったものです。合っていれば ✓、違っていれば ✕ を押してください。予算や基準のゲームも ✕ で外せます。",
  },
  {
    icon: "🎮",
    title: "カードのボタンで伝える",
    body: "「これに近いもの」「同じ開発元で」を押すと、そのゲームを基準に探し直します。「これは違う」を押したゲームは、もう出しません。「詳細」では、ゲームの詳しい情報やレビューを見られます。",
  },
  {
    icon: "⭐",
    title: "「おすすめ」タブ",
    body: "会話をせずに、選んだプレイヤーの履歴から、まだ遊んでいないゲームを一覧にします。",
  },
];

const STEPS_EN: Step[] = [
  {
    icon: "💬",
    title: "Say what you want to play",
    body: "Write whatever comes to mind: a genre, a way to play, a budget, a game you liked. You get games that may fit, with reasons.",
    examples: ["A co-op horror game under $15", "A puzzle game like Portal", "An RPG from $10 to $30"],
  },
  {
    icon: "❓",
    title: "Answer questions to narrow down",
    body: "Each question narrows the list. Use the buttons or type your answer. You can also ignore the question and ask for something else.",
    examples: ["Yes", "Either is fine", "No"],
  },
  {
    icon: "🔄",
    title: "Change your mind at any time",
    body: "You can take back what you said earlier. The conditions change and the games are chosen again.",
    examples: ["Actually, I want to play alone", "3D is fine too", "Nothing gory", "Start over"],
  },
  {
    icon: "📋",
    title: 'Check "Current conditions"',
    body: "The conditions I read are listed there. Dashed ones are tentative: they come from your text. Press ✓ if right, ✕ if wrong. ✕ also drops the budget or the reference game.",
  },
  {
    icon: "🎮",
    title: "Use the buttons on a card",
    body: '"More like this" and "Same developer" search again from that game. A game marked "Not this" does not come back. The details show more about the game and its reviews.',
  },
  {
    icon: "⭐",
    title: "The Recommended tab",
    body: "Without a conversation: games the chosen player has not played yet, based on their history.",
  },
];

const TIPS_JA = [
  "返事には数秒かかります。ゲームが先に出て、理由はあとから表示されます。",
  "条件に使えなかった言葉があるときは、返事の中でお知らせします。",
  "価格はドルです。円で書いた予算は、1ドル150円として計算します。",
  "会話は、ブラウザのタブを閉じるまで残ります。新しく始めるときは「新しい会話」を押してください。",
];

const TIPS_EN = [
  "A reply takes a few seconds. The games come first and the reasons follow.",
  "If a word could not be used as a condition, the reply says so.",
  "Prices are in US dollars. A budget in yen is converted at 150 yen to the dollar.",
  'The conversation stays until you close the browser tab. Press "New chat" to start a new one.',
];

export default function HelpModal({ onClose }: Props) {
  const { lang } = useI18n();
  const steps = lang === "ja" ? STEPS_JA : STEPS_EN;
  const tips = lang === "ja" ? TIPS_JA : TIPS_EN;

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // on the body: the top bar's blur would otherwise hold the fixed overlay inside the bar
  return createPortal(
    <div className={styles.overlay} onClick={onClose} role="dialog" aria-modal="true"
         aria-label={lang === "ja" ? "使い方" : "How to use"}>
      <div className={styles.panel} onClick={(e) => e.stopPropagation()}>
        <div className={styles.panelHeader}>
          <h2 className={styles.panelTitle}>
            {lang === "ja" ? "使い方" : "How to use"}
          </h2>
          <button type="button" className={styles.closeBtn} onClick={onClose} aria-label="close">
            ✕
          </button>
        </div>

        <ol className={styles.steps}>
          {steps.map((s) => (
            <li key={s.title} className={styles.step}>
              <span className={styles.stepIcon} aria-hidden="true">{s.icon}</span>
              <div>
                <p className={styles.stepTitle}>{s.title}</p>
                <p className={styles.stepBody}>{s.body}</p>
                {s.examples && (
                  <ul className={styles.examples}>
                    {s.examples.map((example) => <li key={example}>{example}</li>)}
                  </ul>
                )}
              </div>
            </li>
          ))}
        </ol>

        <div className={styles.tipsBlock}>
          <p className={styles.tipsHeading}>
            {lang === "ja" ? "補足" : "Notes"}
          </p>
          <ul className={styles.tips}>
            {tips.map((tip) => (
              <li key={tip} className={styles.tip}>{tip}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>,
    document.body,
  );
}
