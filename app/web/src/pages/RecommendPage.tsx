import { useEffect, useState } from "react";
import { recommend, ApiError } from "../api/client";
import type { RecommendResponse } from "../types/recommend";
import { useI18n } from "../i18n";
import type { PageControls } from "../components/PageHeader";
import HomePathPanel from "../components/HomePathPanel";
import RecommendationList from "../components/RecommendationList";
import TestUserSelect from "../components/TestUserSelect";
import styles from "./RecommendPage.module.css";

const LIMIT = 10;

export default function RecommendPage(controls: PageControls) {
  const { t, lang } = useI18n();
  const { playerId, devMode, onPlayerChange } = controls;
  const [result, setResult] = useState<RecommendResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    recommend({ player_id: playerId || null, limit: LIMIT, lang })
      .then((response) => {
        if (!cancelled) setResult(response);
      })
      .catch((e) => {
        if (cancelled) return;
        setResult(null); // or the last player's games would stay under this player's name
        setError(e instanceof ApiError ? e.message : "Error");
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
      {loading && <p className={styles.loading}>{playerId ? t.homePath.choosing : t.loading}</p>}
      {error && (
        <div className={styles.error} role="alert">
          {error}
        </div>
      )}
      {!loading && result?.path && (
        <HomePathPanel path={result.path} devMode={devMode} />
      )}
      {!loading && result && <RecommendationList items={result.recommendations} devMode={devMode} />}
    </div>
  );
}
