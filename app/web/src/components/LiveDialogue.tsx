import { useEffect, useRef, useState } from "react";
import { ApiError, dialogueTurn } from "../api/client";
import type {
  Answer,
  Attribute,
  CardActionKind,
  DialogueCandidate,
  DialogueState,
  DialogueTurn,
  DialogueTurnRequest,
  Relaxation,
} from "../types/dialogue";
import { useI18n } from "../i18n";
import ChatBubble from "./ChatBubble";
import DialogueStatePanel from "./DialogueStatePanel";
import GameCard from "./GameCard";
import { cardFromCandidate } from "./cardData";
import QuestionWhy from "./QuestionWhy";
import styles from "../pages/DialoguePage.module.css";

const ANSWERS: Answer[] = ["yes", "no", "no_preference"];
const FIRST_CARDS = 3; // the games with reasons; the rest open on demand, so the question stays near the reply
const EMPTY_STATE: DialogueState = { include: [], exclude: [], anchors: [], relation: null, max_price: null, min_price: null };

type Input = Omit<DialogueTurnRequest, "lang" | "state" | "dialogue_id">;

interface LiveTurn {
  said: string; // the user's bubble: what they typed, or what their button means
  turn: DialogueTurn;
}

// A real dialogue with POST /dialogue/turn. The browser keeps the server's state and sends it back each turn.
export default function LiveDialogue({ devMode }: { devMode: boolean }) {
  const { t, lang } = useI18n();
  const d = t.dialogue;
  const [turns, setTurns] = useState<LiveTurn[]>([]);
  const [serverState, setServerState] = useState<unknown>(undefined);
  const [dialogueId, setDialogueId] = useState<string | undefined>(undefined);
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [retriever, setRetriever] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const loading = pending !== null;
  const latest = turns[turns.length - 1];
  const panelState = latest?.turn.state ?? EMPTY_STATE;

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns.length, pending]);

  async function send(body: Input, said: string) {
    if (loading) return;
    setPending(said);
    setError(null);
    try {
      const res = await dialogueTurn({ ...body, state: serverState, dialogue_id: dialogueId, lang });
      setServerState(res.state);
      setDialogueId(res.dialogue_id);
      setRetriever(res.retriever);
      setTurns((prev) => [...prev, { said, turn: res.turn }]);
      if (body.text) setInput("");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setPending(null);
    }
  }

  function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    const text = input.trim();
    if (text) send({ text }, text);
  }

  function reset() {
    setTurns([]);
    setServerState(undefined);
    setDialogueId(undefined);
    setError(null);
    setInput("");
  }

  const onAnswer = (question: Attribute, answer: Answer) =>
    send({ answer: { key: question.key, answer } }, d.answers[answer]);
  const onCard = (game: DialogueCandidate, action: CardActionKind) =>
    send({ card: { appid: game.appid, action } }, d.cardSaid[action](game.name));
  const onConfirm = (a: Attribute) => send({ confirm: [a.key] }, d.confirmSaid([a.label]));
  const onRemove = (a: Attribute) => send({ remove: [a.key] }, d.removeSaid([a.label]));
  const onConfirmRelation = () => send({ confirm_relation: true }, d.confirmRelationSaid);
  const onRelax = (r: Relaxation) => {
    if (r.kind === "budget") send({ clear_budget: true }, d.clearBudgetSaid);
    else if (r.kind === "anchor") send({ clear_anchor: true }, d.clearAnchorSaid);
    else if (r.attribute) send({ remove: [r.attribute.key] }, d.removeSaid([r.attribute.label]));
  };

  return (
    <>
      <p className={styles.note}>
        {d.liveNote}
        {devMode && retriever && <span className={styles.devTag}> retriever: {retriever}</span>}
      </p>
      <div className={styles.layout}>
        <section className={styles.conversation}>
          <ChatBubble role="assistant" content={t.greeting} />
          {turns.length === 0 && !loading && (
            <div className={styles.answers}>
              {d.examples.map((example) => (
                <button key={example} type="button" className={styles.answerButton}
                        onClick={() => send({ text: example }, example)}>
                  {example}
                </button>
              ))}
            </div>
          )}
          {turns.map((item, i) => (
            <LiveTurnView key={`${dialogueId}-${i}`} item={item} latest={i === turns.length - 1 && !loading}
                          devMode={devMode} onAnswer={onAnswer} onCard={onCard} onRelax={onRelax} />
          ))}
          {pending && <ChatBubble role="user" content={pending} />}
          {pending && <ChatBubble role="assistant" content="" loading />}
          {error && <div className={styles.error} role="alert">{error}</div>}
          <div ref={endRef} />
        </section>
        <div className={styles.side}>
          <DialogueStatePanel state={panelState} onConfirm={onConfirm} onRemove={onRemove}
                              onConfirmRelation={onConfirmRelation} disabled={loading} />
        </div>
      </div>
      <form className={styles.inputBar} onSubmit={onSubmit}>
        <input className={styles.input} type="text" value={input} maxLength={300}
               onChange={(e) => setInput(e.target.value)} placeholder={d.livePlaceholder} aria-label="message"
               disabled={loading} />
        <button className={styles.send} type="submit" disabled={loading || !input.trim()}>{t.send}</button>
        {turns.length > 0 && (
          <button className={styles.reset} type="button" onClick={reset} disabled={loading}>{t.reset}</button>
        )}
      </form>
    </>
  );
}

interface TurnProps {
  item: LiveTurn;
  latest: boolean;
  devMode: boolean;
  onAnswer: (question: Attribute, answer: Answer) => void;
  onCard: (game: DialogueCandidate, action: CardActionKind) => void;
  onRelax: (relaxation: Relaxation) => void;
}

function LiveTurnView({ item, latest, devMode, onAnswer, onCard, onRelax }: TurnProps) {
  const { t } = useI18n();
  const d = t.dialogue;
  const { said, turn } = item;
  const [expanded, setExpanded] = useState(false);
  const [allCards, setAllCards] = useState(false);
  const open = latest || expanded;
  const cards = allCards ? turn.candidates : turn.candidates.slice(0, FIRST_CARDS);
  const hidden = turn.candidates.length - cards.length;
  const user = turn.user;
  const readSomething = user.include.length + user.exclude.length + user.anchors.length > 0 || user.max_price != null;
  const reply = turn.reply;

  return (
    <div className={styles.turn}>
      <ChatBubble role="user" content={said} />
      {!reply && user.text && (user.unmatched?.length ?? 0) > 0 && (
        <ChatBubble role="assistant" content={d.unmatched(user.unmatched ?? [])} />
      )}
      {!reply && user.text && !readSomething && (user.unmatched?.length ?? 0) === 0 && (
        <ChatBubble role="assistant" content={d.readNothing} />
      )}

      {turn.candidates.length === 0 ? (
        <>
          <ChatBubble role="assistant"
                      content={reply?.intro ?? ((turn.relax?.length ?? 0) > 0 ? d.relaxIntro : d.relaxNone)} />
          {latest && (turn.relax?.length ?? 0) > 0 && (
            <div className={styles.answers}>
              {turn.relax?.map((r) => (
                <button key={`${r.kind}-${r.key ?? ""}`} type="button" className={styles.answerButton}
                        onClick={() => onRelax(r)}>
                  {d.relaxOption(
                    r.kind === "budget" ? d.relaxBudget : r.kind === "anchor" ? d.relaxAnchor : `「${r.attribute?.label}」`,
                    r.count, r.capped)}
                </button>
              ))}
            </div>
          )}
        </>
      ) : (
        <>
          <ChatBubble role="assistant" content={reply?.intro ?? d.listIntro(turn.candidates.length)} />
          {open ? (
            <>
              <div className={styles.list}>
                {cards.map((game, i) => (
                  <GameCard key={game.appid} data={cardFromCandidate(game, i + 1, t, devMode)} rank={i + 1}
                            devMode={devMode} onAction={latest ? (action) => onCard(game, action) : undefined} />
                ))}
              </div>
              {hidden > 0 && (
                <button type="button" className={styles.collapsed} onClick={() => setAllCards(true)}>
                  {d.showMore(hidden)}
                  <span className={styles.passed}>{turn.candidates.slice(FIRST_CARDS).map((g) => g.name).join(" · ")}</span>
                </button>
              )}
            </>
          ) : (
            <button type="button" className={styles.collapsed} onClick={() => setExpanded(true)}>
              <span className={styles.passed}>{d.passed}</span>
              {turn.candidates.map((game) => game.name).join(" · ")}
            </button>
          )}
          {!latest && expanded && (
            <button type="button" className={styles.collapse} onClick={() => setExpanded(false)}>{d.showLess}</button>
          )}
        </>
      )}

      {turn.question && <ChatBubble role="assistant" content={reply?.ask ?? d.question(turn.question)} />}
      {turn.question && turn.why && (
        <QuestionWhy key={`${turn.turn}-${latest}`} question={turn.question} why={turn.why} initiallyOpen={false} />
      )}
      {turn.question && latest && (
        <div className={styles.answers}>
          {ANSWERS.map((answer) => (
            <button key={answer} type="button" className={styles.answerButton}
                    onClick={() => onAnswer(turn.question as Attribute, answer)}>
              {d.answers[answer]}
            </button>
          ))}
        </div>
      )}
      {!turn.question && latest && turn.candidates.length > 0 && (
        <ChatBubble role="assistant" content={d.noMoreQuestions} />
      )}
    </div>
  );
}
