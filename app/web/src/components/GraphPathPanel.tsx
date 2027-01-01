import type { GraphPath } from "../types/recommend";
import { useI18n } from "../i18n";
import styles from "./GraphPathPanel.module.css";

interface Props {
  path: GraphPath;
  devMode: boolean;
}

// The path of the graph a player's recommendations were searched along: the taste the LLM read and from which
// games, the steps it picked, the conditions it added, and how the list came out of that.
export default function GraphPathPanel({ path, devMode }: Props) {
  const { t } = useI18n();
  const d = t.graphPath;
  return (
    <section className={styles.panel} aria-label={d.title}>
      <div className={styles.top}>
        <h2 className={styles.title}>{d.title}</h2>
        <span className={styles.source}>{d.source[path.source]}</span>
      </div>
      {path.taste && (
        <p className={styles.taste}>
          <span className={styles.label}>{d.taste}</span>
          {path.taste}
        </p>
      )}
      {path.grounds.length > 0 && (
        <div className={styles.grounds}>
          <span className={styles.label}>{d.grounds}</span>
          {path.grounds.map((name) => (
            <span key={name} className={styles.game}>
              {name}
            </span>
          ))}
        </div>
      )}
      <ol className={styles.steps}>
        {path.steps.map((step) => (
          <li key={step} className={styles.step}>
            {step}
          </li>
        ))}
        {path.conditions.length > 0 && (
          <li className={`${styles.step} ${styles.condition}`}>
            <span className={styles.label}>{d.first}</span>
            {path.conditions.join(" / ")}
          </li>
        )}
      </ol>
      <p className={styles.explanation}>{path.explanation}</p>
      {devMode && <code className={styles.pattern}>{path.pattern}</code>}
    </section>
  );
}
