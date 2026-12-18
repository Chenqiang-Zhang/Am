import { useEffect } from "react";
import { createPortal } from "react-dom";
import { useI18n } from "../i18n";
import styles from "./HelpModal.module.css";

interface Props {
  onClose: () => void;
}

const STEPS_JA = [
  {
    icon: "💬",
    title: "遊びたいゲームを文章で伝える",
    body: "「対話」タブで、「協力プレイできるホラーで、2000円以下」「Portalみたいなパズル」のように話しかけてください。ゲームどうしのつながり（グラフ）から候補を探し、理由つきで見せます。",
  },
  {
    icon: "❓",
    title: "質問に答えて絞り込む",
    body: "システムが、候補をほぼ半分に分ける質問をします。「はい／いいえ／どちらでもいい」のボタンのほか、「いらない」「どっちでもいい」のように文章でも答えられます。",
  },
  {
    icon: "🧭",
    title: "条件を確かめる",
    body: "文章から読み取った条件は「仮」（点線）です。「いまの条件」の ✓ で確定、✕ で外せます。カードの「これに近いもの」「同じ開発元で」「これは違う」でも伝えられます。",
  },
  {
    icon: "★",
    title: "ほかのタブ",
    body: "「おすすめ」は、選んだプレイヤーの履歴から、まだ遊んでいないゲームを一覧にします。「チャット」は、LLM だけで答える以前の版です（比較用）。",
  },
];

const STEPS_EN = [
  {
    icon: "💬",
    title: "Say what you want to play",
    body: 'In the Dialogue tab, type something like "a co-op horror game under $15" or "a puzzle game like Portal". Candidates come from the links between games (a graph), with reasons.',
  },
  {
    icon: "❓",
    title: "Answer questions to narrow down",
    body: 'The system asks a question that splits the candidates about in half. Use the Yes / No / Either buttons, or type an answer such as "no" or "either is fine".',
  },
  {
    icon: "🧭",
    title: "Check the conditions",
    body: 'Conditions read from your text are tentative (dashed). In "Current conditions", ✓ confirms one and ✕ drops it. The buttons on a card ("More like this", "Same developer", "Not this") work too.',
  },
  {
    icon: "★",
    title: "The other tabs",
    body: "Recommended lists games the chosen player has not played yet. Chat is the earlier version that answers with an LLM only (for comparison).",
  },
];

const TIPS_JA = [
  "1回の返事には、文章の読み取りと理由の作成で数秒かかります",
  "レビューは、取り込み済みのものだけが表示されます",
];

const TIPS_EN = [
  "Each reply takes a few seconds: the system reads your text and writes the reasons",
  "Only imported reviews are shown",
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
    <div className={styles.overlay} onClick={onClose} role="dialog" aria-modal="true">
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
              <span className={styles.stepIcon}>{s.icon}</span>
              <div>
                <p className={styles.stepTitle}>{s.title}</p>
                <p className={styles.stepBody}>{s.body}</p>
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
