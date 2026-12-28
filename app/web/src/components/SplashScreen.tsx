import { useEffect, useState } from "react";
import RunnerStage from "./RunnerStage";
import styles from "./SplashScreen.module.css";

interface Props {
  onDone: () => void;
  onStart?: () => void;
  minDurationMs?: number;
}

// The title screen: the runner collects its five items while it "loads", then the menu starts the app. A click or Enter
// skips the run.
export default function SplashScreen({ onDone, onStart, minDurationMs = 4200 }: Props) {
  const [showMenu, setShowMenu] = useState(false);
  const [fadingOut, setFadingOut] = useState(false);

  useEffect(() => {
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const showTimer = setTimeout(() => setShowMenu(true), reduceMotion ? 700 : minDurationMs);
    return () => clearTimeout(showTimer);
  }, [minDurationMs]);

  useEffect(() => {
    if (!fadingOut) return;
    const doneTimer = setTimeout(onDone, 520);
    return () => clearTimeout(doneTimer);
  }, [fadingOut, onDone]);

  function startGame() {
    if (!fadingOut) {
      onStart?.();
      setFadingOut(true);
    }
  }

  useEffect(() => {
    if (fadingOut) return;
    function onKeyDown(event: KeyboardEvent) {
      if ((event.key === "Enter" || event.key === " ") && !event.repeat) {
        event.preventDefault();
        if (showMenu) startGame();
        else setShowMenu(true);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showMenu, fadingOut]);

  return (
    <div
      className={`${styles.overlay} ${fadingOut ? styles.fadeOut : ""}`}
      onClick={() => setShowMenu(true)}
      role="dialog"
      aria-label="Game Concierge title screen"
    >
      <div className={styles.pixelGrid} />
      <div className={styles.stars}>
        <i /><i /><i /><i /><i /><i />
      </div>

      <div className={styles.brand}>
        <span className={styles.eyebrow}>GAME SELECT SYSTEM</span>
        <strong>GAME CONCIERGE</strong>
      </div>

      <div className={styles.scene}>
        <RunnerStage phase={fadingOut ? "exit" : showMenu ? "menu" : "run"} courseMs={minDurationMs - 200} />
      </div>

      <div className={styles.foot}>
        {!showMenu ? (
          <div className={styles.loadingRow}>
            <span>NOW LOADING</span>
            <span className={styles.dots}>...</span>
          </div>
        ) : (
          <div className={styles.menu}>
            <button
              type="button"
              className={styles.menuItem}
              onClick={startGame}
              autoFocus
            >
              <span className={styles.cursor} aria-hidden="true">▶</span>
              はじめる
            </button>
            <p className={styles.menuHint}>クリック または Enter で すすむ</p>
          </div>
        )}
      </div>
    </div>
  );
}
