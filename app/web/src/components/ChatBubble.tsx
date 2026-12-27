import type { ReactNode } from "react";
import { useI18n } from "../i18n";
import Mascot from "./Mascot";
import styles from "./ChatBubble.module.css";

interface Props {
  role: "user" | "assistant";
  content: ReactNode;
  loading?: boolean;
  avatar?: boolean; // assistant only: the concierge's face; without it the bubble lines up under the one above
  tone?: "plain" | "question";
  children?: ReactNode; // under the words, inside the bubble (the answer buttons of a question)
}

export default function ChatBubble({ role, content, loading, avatar = false, tone = "plain", children }: Props) {
  const { t } = useI18n();
  if (role === "user") {
    return (
      <div className={styles.userRow}>
        <div className={styles.userBubble}>{content}</div>
      </div>
    );
  }
  return (
    <div className={styles.assistantRow}>
      <span className={styles.avatarSlot}>{avatar && <Mascot variant="avatar" />}</span>
      <div className={tone === "question" ? styles.questionBubble : styles.assistantBubble}>
        {loading ? <Thinking step={t.thinking} /> : content}
        {children}
      </div>
    </div>
  );
}

export function Dots() {
  return <span className={styles.dots} aria-hidden="true"><span /><span /><span /></span>;
}

// The runner on its track, with what the system is doing.
export function Thinking({ step }: { step: string }) {
  return (
    <span className={styles.thinking} role="status" aria-live="polite">
      <Mascot variant="run" />
      <span key={step} className={styles.step}>
        {step}
        <Dots />
      </span>
    </span>
  );
}

export function ThinkingBubble({ step }: { step: string }) {
  return (
    <div className={styles.assistantRow}>
      <span className={styles.avatarSlot}><Mascot variant="avatar" /></span>
      <div className={styles.assistantBubble}>
        <Thinking step={step} />
      </div>
    </div>
  );
}
