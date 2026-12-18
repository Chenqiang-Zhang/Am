import { useState } from "react";
import { useI18n } from "../i18n";
import HelpModal from "./HelpModal";
import Mascot from "./Mascot";
import styles from "./PageHeader.module.css";

export type Tab = "chat" | "dialogue" | "recommend";

// The dialogue first: it is the system the research is about. The chat is the earlier LLM-only chat.
export const TAB_ORDER: Tab[] = ["dialogue", "recommend", "chat"];

export interface PageControls {
  tab: Tab;
  onTabChange: (tab: Tab) => void;
  devMode: boolean;
  onDevModeChange: (devMode: boolean) => void;
  playerId: string;
  onPlayerChange: (playerId: string) => void;
}

function TabIcon({ tab }: { tab: Tab }) {
  const common = { width: 16, height: 16, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
    strokeWidth: 2, strokeLinecap: "round" as const, strokeLinejoin: "round" as const, "aria-hidden": true };
  if (tab === "dialogue") {
    return (
      <svg {...common}>
        <path d="M4 5h11a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H9l-4 3v-3H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z" />
        <path d="M17 9h3a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-1v3l-4-3h-3" />
      </svg>
    );
  }
  if (tab === "recommend") {
    return (
      <svg {...common}>
        <path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1-4.4-4.3 6.1-.9z" />
      </svg>
    );
  }
  return (
    <svg {...common}>
      <path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z" />
    </svg>
  );
}

// The same bar on every tab. The player to recommend for is chosen on the tabs that use one.
export default function PageHeader({ tab, onTabChange, devMode, onDevModeChange }: PageControls) {
  const { t, lang, setLang } = useI18n();
  const [helpOpen, setHelpOpen] = useState(false);
  const label: Record<Tab, string> = { dialogue: t.tabDialogue, recommend: t.tabRecommend, chat: t.tabChat };

  return (
    <header className={styles.header}>
      {helpOpen && <HelpModal onClose={() => setHelpOpen(false)} />}
      <div className={styles.brand}>
        <Mascot variant="avatar" />
        <h1 className={styles.title}>{t.appTitle}</h1>
      </div>

      <nav className={styles.tabs} aria-label={t.appTitle}>
        <div className={styles.tabBar} role="tablist">
          {TAB_ORDER.map((name) => (
            <button
              key={name}
              type="button"
              role="tab"
              aria-selected={tab === name}
              className={tab === name ? styles.tabActive : styles.tab}
              onClick={() => onTabChange(name)}
            >
              <TabIcon tab={name} />
              {label[name]}
            </button>
          ))}
        </div>
      </nav>

      <div className={styles.controls}>
        <button type="button" className={styles.helpBtn} onClick={() => setHelpOpen(true)} aria-label={t.help}
                title={t.help}>
          ?
        </button>
        <div className={styles.segmented} role="group" aria-label="language">
          <button type="button" className={lang === "ja" ? styles.segmentActive : styles.segment}
                  onClick={() => setLang("ja")} aria-pressed={lang === "ja"}>
            日本語
          </button>
          <button type="button" className={lang === "en" ? styles.segmentActive : styles.segment}
                  onClick={() => setLang("en")} aria-pressed={lang === "en"}>
            EN
          </button>
        </div>
        <label className={devMode ? styles.devToggleOn : styles.devToggle}>
          <input type="checkbox" checked={devMode} onChange={(e) => onDevModeChange(e.target.checked)} />
          <span className={styles.switch} aria-hidden="true" />
          {t.devView}
        </label>
      </div>
    </header>
  );
}
