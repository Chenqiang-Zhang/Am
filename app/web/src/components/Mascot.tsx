import type { CSSProperties } from "react";
import runner from "../assets/pixel-runner-v2.png";
import styles from "./Mascot.module.css";

// The splash screen's runner, as the concierge: its face beside the system's words, the whole runner on the
// welcome screen, and running on a track while a turn is worked out.
type Variant = "avatar" | "hero" | "run";

interface Props {
  variant: Variant;
  entering?: boolean; // hero only: runs in from the left, as if from the splash screen
  className?: string;
}

const sprite = { "--sprite": `url(${runner})` } as CSSProperties;

export default function Mascot({ variant, entering = false, className = "" }: Props) {
  if (variant === "avatar") {
    return <span className={`${styles.avatar} ${className}`} style={sprite} aria-hidden="true" />;
  }
  if (variant === "run") {
    return (
      <span className={`${styles.track} ${className}`} aria-hidden="true">
        <img className={styles.runner} src={runner} alt="" />
        <span className={styles.ground} />
      </span>
    );
  }
  return (
    <span className={`${styles.hero} ${entering ? styles.enter : ""} ${className}`} aria-hidden="true">
      <span className={styles.halo} />
      <img className={styles.heroImg} src={runner} alt="" />
      <span className={styles.shadow} />
    </span>
  );
}
