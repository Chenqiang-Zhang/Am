import { useState } from "react";
import { LangProvider } from "./i18n";
import DialoguePage from "./pages/DialoguePage";
import RecommendPage from "./pages/RecommendPage";
import SplashScreen from "./components/SplashScreen";
import PageHeader, { TAB_ORDER, type PageControls, type Tab } from "./components/PageHeader";
import { loadTalk } from "./components/savedTalk";
import styles from "./App.module.css";
import { useStoredPlayerId } from "./components/TestUserSelect";

// A link with #dialogue (or #recommend) opens that tab after the splash screen; ?nosplash skips the
// splash (for screenshots and quick reloads while developing). A reload in the middle of a conversation goes on with it.
function tabFromHash(): Tab | null {
  const hash = window.location.hash.slice(1);
  return TAB_ORDER.includes(hash as Tab) ? (hash as Tab) : null;
}

const SKIP_SPLASH = new URLSearchParams(window.location.search).has("nosplash");

export default function App() {
  const linked = tabFromHash();
  const [showSplash, setShowSplash] = useState(() => !SKIP_SPLASH && loadTalk() === null);
  const [heroEntrance, setHeroEntrance] = useState(false);
  const [tab, setTab] = useState<Tab>(linked ?? "dialogue");
  const [devMode, setDevMode] = useState(false);
  const [playerId, setPlayerId] = useStoredPlayerId();

  const controls: PageControls = {
    tab,
    onTabChange: setTab,
    devMode,
    onDevModeChange: setDevMode,
    playerId,
    onPlayerChange: setPlayerId,
  };

  return (
    <LangProvider>
      {showSplash && (
        <SplashScreen
          onStart={() => setHeroEntrance(true)}
          onDone={() => setShowSplash(false)}
        />
      )}
      {/* One header for every tab, in a frame of fixed width, so its controls never move between tabs. */}
      <div className={styles.headerFrame}>
        <PageHeader {...controls} />
      </div>
      <DialoguePage shown={tab === "dialogue"} heroEntrance={heroEntrance} {...controls} />
      {tab === "recommend" && <RecommendPage {...controls} />}
    </LangProvider>
  );
}
