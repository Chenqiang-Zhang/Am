import { useEffect, useState } from "react";
import { recommend, ApiError } from "../api/client";
import type { Recommendation } from "../types/recommend";
import { useI18n } from "../i18n";
import type { PageControls } from "../components/PageHeader";
import RecommendationList from "../components/RecommendationList";
import TestUserSelect from "../components/TestUserSelect";
import styles from "./RecommendPage.module.css";

const LIMIT = 10;

export default function RecommendPage(controls: PageControls) {
  const { t, lang } = useI18n();
  const { playerId, devMode, onPlayerChange } = controls;
  const [recommendations, setRecommendations] = useState<Recommendation[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    recommend({ player_id: playerId || null, limit: LIMIT, lang })
      .then((response) => {
        if (!cancelled) setRecommendations(response.recommendations);
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof ApiError ? e.message : "Error");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [playerId, lang]);

  return (
    <div className={styles.page}>
      <div className={styles.toolbar}>
        <TestUserSelect playerId={playerId} onChange={onPlayerChange} />
        <p className={styles.intro}>{playerId ? t.recommendForPlayer : t.recommendAnonymous}</p>
      </div>
      {loading && <p className={styles.loading}>{t.loading}</p>}
      {error && (
        <div className={styles.error} role="alert">
          {error}
        </div>
      )}
      {!loading && recommendations && <RecommendationList items={recommendations} devMode={devMode} />}
    </div>
  );
}
