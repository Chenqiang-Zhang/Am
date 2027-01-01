import Dialogue from "../components/Dialogue";
import type { PageControls } from "../components/PageHeader";
import styles from "./DialoguePage.module.css";

interface Props extends PageControls {
  heroEntrance?: boolean;
  shown: boolean; // false while another tab of the page is open: the conversation goes on behind it
}

export default function DialoguePage({ devMode, heroEntrance = false, shown }: Props) {
  return (
    <div className={styles.page} hidden={!shown}>
      <Dialogue devMode={devMode} shown={shown} heroEntrance={heroEntrance} />
    </div>
  );
}
