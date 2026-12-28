import type { CSSProperties } from "react";
import face from "../assets/pixel-runner-v2.png";
import sheet from "../assets/runner-sheet.png";
import styles from "./Mascot.module.css";

// The splash screen's runner, as the concierge: its face beside the system's words, standing on the
// welcome screen, and running on a track while a turn is worked out.
type Variant = "avatar" | "hero" | "run";

interface Props {
  variant: Variant;
  entering?: boolean; // hero only: runs in from the left, as if from the splash screen, then turns to the user
  className?: string;
}

const sprites = { "--face": `url(${face})`, "--sheet": `url(${sheet})` } as CSSProperties;

export default function Mascot({ variant, entering = false, className = "" }: Props) {
  if (variant === "avatar") {
    return <span className={`${styles.avatar} ${className}`} style={sprites} aria-hidden="true" />;
  }
  if (variant === "run") {
    return (
      <span className={`${styles.track} ${className}`} style={sprites} aria-hidden="true">
        <span className={styles.runner} />
        <span className={styles.ground} />
      </span>
    );
  }
  return (
    <span className={`${styles.hero} ${entering ? styles.enter : ""} ${className}`} style={sprites} aria-hidden="true">
      <span className={styles.halo} />
      <span className={styles.shadow} />
      {/* the key: standing began behind the splash screen, and an animation that goes on keeps its old start */}
      <span key={entering ? "enter" : "stand"} className={styles.heroRunner} />
    </span>
  );
}
