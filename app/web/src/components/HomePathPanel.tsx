import type { HomePath } from "../types/recommend";
import { useI18n } from "../i18n";
import styles from "./HomePathPanel.module.css";

interface Props {
  path: HomePath;
  total: number;
  devMode: boolean;
}

// The path of the graph a player's recommendations were searched along, and why the LLM picked it.
export default function HomePathPanel({ path, total, devMode }: Props) {
  const { t } = useI18n();
  const d = t.homePath;
  return (
    <section className={styles.panel} aria-label={d.title}>
      <div className={styles.top}>
        <h2 className={styles.title}>{d.title}</h2>
        <span className={styles.source}>{d.source[path.source]}</span>
      </div>
      {path.taste && (
        <p className={styles.row}>
          <span className={styles.label}>{d.taste}</span>
          {path.taste}
        </p>
      )}
      <ol className={styles.steps}>
        {path.steps.map((step) => (
          <li key={step} className={styles.step}>
            {step}
          </li>
        ))}
      </ol>
      {path.conditions.length > 0 && (
        <p className={styles.row}>
          <span className={styles.label}>{d.conditions}</span>
          {path.conditions.join(" / ")}
        </p>
      )}
      {path.reason && <p className={styles.reason}>{path.reason}</p>}
      {path.conditions.length > 0 && path.on_path < total && (
        <p className={styles.note}>{d.filled(path.on_path, total)}</p>
      )}
      {devMode && <code className={styles.pattern}>{path.pattern}</code>}
    </section>
  );
}
