import { useEffect, useState, type ReactNode } from "react";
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
        {loading ? <Thinking steps={[t.thinking]} /> : content}
        {children}
      </div>
    </div>
  );
}

// The runner on its track, with what the system is doing. The steps follow the order of the server's work and
// move on by time: the screen cannot see the server's progress.
export function Thinking({ steps, stepMs = 2200 }: { steps: string[]; stepMs?: number }) {
  const [step, setStep] = useState(0);
  useEffect(() => {
    setStep(0);
    if (steps.length < 2) return;
    const timer = setInterval(() => setStep((s) => Math.min(s + 1, steps.length - 1)), stepMs);
    return () => clearInterval(timer);
  }, [steps, stepMs]);
  return (
    <span className={styles.thinking} role="status" aria-live="polite">
      <Mascot variant="run" />
      <span key={step} className={styles.step}>
        {steps[step]}
        <span className={styles.dots} aria-hidden="true"><span /><span /><span /></span>
      </span>
    </span>
  );
}

export function ThinkingBubble({ steps }: { steps: string[] }) {
  return (
    <div className={styles.assistantRow}>
      <span className={styles.avatarSlot}><Mascot variant="avatar" /></span>
      <div className={styles.assistantBubble}>
        <Thinking steps={steps} />
      </div>
    </div>
  );
}
