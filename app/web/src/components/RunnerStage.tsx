import { useEffect, useRef } from "react";
import sheetUrl from "../assets/runner-sheet.png";

// "run": the course; "menu": it is over, the runner goes on; "exit": the runner dashes off to the right.
export type StagePhase = "run" | "menu" | "exit";

interface Props {
  phase: StagePhase;
  courseMs: number; // from the start to the last item
  className?: string;
}

// Everything is drawn on a small canvas, one unit per pixel of the pixel art, and scaled up by whole numbers.
const HEIGHT = 128;
const GROUND = 100; // the top of the ground
const FRAME_W = 40;
const FRAME_H = 50;
const FEET = 48; // the ground's line in a frame
const RUN_FRAMES = 6;
const JUMP_FRAME = 6;
const SPEED = 118; // units per second
const JUMP_S = 0.66;
const JUMP_H = 36;
const BLOCK = 14;

const COLORS: Record<string, string> = {
  w: "#f7f4ff", k: "#160a33", c: "#65f4ff", b: "#2aa7bd", g: "#4ade80", d: "#15803d", r: "#f87171", y: "#fbbf24",
  o: "#d08a3c",
};

// What the runner collects: horror, puzzle, role-playing, playing together, and a favourite.
const ITEMS = [
  ["..wwwww..", ".wwwwwww.", ".wkkwkkw.", ".wkkwkkw.", ".wwwwwww.", ".wwwwwww.", ".wwwwwww.", ".wwwwwww.", ".w.www.w."],
  ["...gg....", "..gggg...", "gggggggg.", "gggggggg.", "..ggggggg", "..ggggggg", "gggggggg.", "ggg..ggg.", "ddd..ddd."],
  [".......cc", "......ccc", ".....ccb.", "....ccb..", "o..ccb...", "ooccb....", ".ooo.....", ".oooo....", "oo..o...."],
  [".rr...rr.", "rrrr.rrrr", "rwrrrrrrr", "rrrrrrrrr", "rrrrrrrrr", ".rrrrrrr.", "..rrrrr..", "...rrr...", "....r...."],
  ["....y....", "....y....", "...yyy...", "yyyyyyyyy", ".yyywyyy.", "..yyyyy..", "..yyyyy..", ".yyy.yyy.", ".y.....y."],
];
// When the runner reaches each item, as a share of the course, and whether a block stands under it.
const COURSE = [
  { at: 0.3, block: false }, { at: 0.46, block: true }, { at: 0.64, block: false }, { at: 0.8, block: true },
  { at: 0.97, block: false },
];
const LAP_S = 2.6; // after the course: a block every so often

function drawIcon(ctx: CanvasRenderingContext2D, rows: string[], x: number, y: number) {
  rows.forEach((row, j) => [...row].forEach((c, i) => {
    if (c === ".") return;
    ctx.fillStyle = COLORS[c];
    ctx.fillRect(x + i, y + j, 1, 1);
  }));
}

// The frames as a black shape with a bright edge: how the runner starts out.
function silhouette(sheet: HTMLImageElement): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = sheet.width;
  canvas.height = sheet.height;
  const ctx = canvas.getContext("2d")!;
  for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) ctx.drawImage(sheet, dx, dy);
  ctx.globalCompositeOperation = "source-in";
  ctx.fillStyle = COLORS.c;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const shape = document.createElement("canvas");
  shape.width = sheet.width;
  shape.height = sheet.height;
  const inner = shape.getContext("2d")!;
  inner.drawImage(sheet, 0, 0);
  inner.globalCompositeOperation = "source-in";
  inner.fillStyle = "#05030d";
  inner.fillRect(0, 0, shape.width, shape.height);
  ctx.globalCompositeOperation = "source-over";
  ctx.drawImage(shape, 0, 0);
  return canvas;
}

const noise = (n: number) => { // the same "random" number for the same n
  const x = Math.sin(n * 127.1) * 43758.5453;
  return x - Math.floor(x);
};

function drawBackdrop(ctx: CanvasRenderingContext2D, width: number, travelled: number) {
  // hills, a town and the ground, each faster than the one behind it
  ctx.fillStyle = "#1a1044";
  for (let x = 0; x < width; x += 2) {
    const w = Math.floor((x + travelled * 0.12) / 2) * 2;
    const h = 34 + 12 * Math.sin(w / 37) + 7 * Math.sin(w / 13 + 1);
    ctx.fillRect(x, GROUND - Math.round(h / 2) * 2, 2, h + 2);
  }
  const step = 22;
  const from = Math.floor((travelled * 0.35) / step);
  for (let i = from; i <= from + Math.ceil(width / step) + 1; i++) {
    const x = Math.round(i * step - travelled * 0.35);
    const h = 12 + Math.floor(noise(i) * 24);
    const w = 13 + Math.floor(noise(i + 50) * 8);
    ctx.fillStyle = "#2a1766";
    ctx.fillRect(x, GROUND - h, w, h);
    for (let wy = GROUND - h + 3; wy < GROUND - 4; wy += 5) {
      for (let wx = x + 3; wx < x + w - 3; wx += 4) {
        ctx.fillStyle = noise(i * 31 + wx - x + wy * 7) > 0.62 ? "#e0b34e" : "#1d0f4b";
        ctx.fillRect(wx, wy, 2, 2);
      }
    }
  }
  ctx.fillStyle = "#7c5cff";
  ctx.fillRect(0, GROUND, width, 3);
  ctx.fillStyle = "#3b1d78";
  ctx.fillRect(0, GROUND + 3, width, 5);
  ctx.fillStyle = "#221148";
  ctx.fillRect(0, GROUND + 8, width, 2);
  const offset = travelled % 20;
  ctx.fillStyle = COLORS.c;
  for (let x = -offset; x < width; x += 20) ctx.fillRect(Math.round(x), GROUND, 4, 3);
  ctx.fillStyle = "#28125a";
  for (let x = -offset; x < width; x += 10) ctx.fillRect(Math.round(x), GROUND + 3, 1, 5);
}

function drawBlock(ctx: CanvasRenderingContext2D, x: number) {
  const y = GROUND - BLOCK;
  ctx.fillStyle = "#160a33";
  ctx.fillRect(x, y, BLOCK, BLOCK);
  ctx.fillStyle = "#a36cff";
  ctx.fillRect(x + 1, y + 1, BLOCK - 2, BLOCK - 2);
  ctx.fillStyle = "#6034b9";
  ctx.fillRect(x + 3, y + 3, BLOCK - 4, BLOCK - 4);
  ctx.fillStyle = "#d9ceff";
  for (const [dx, dy] of [[2, 2], [BLOCK - 3, 2], [2, BLOCK - 3], [BLOCK - 3, BLOCK - 3]]) ctx.fillRect(x + dx, y + dy, 1, 1);
}

// A stage of a side-scrolling game: a black shape runs, jumps the blocks and collects five kinds of games. Each one
// brings back a part of its colours; with all five it is the concierge, and the app is ready.
// Where everything is follows from the time alone, so nothing has to be kept from frame to frame.
export default function RunnerStage({ phase, courseMs, className }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const phaseRef = useRef(phase);
  phaseRef.current = phase;

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const course = courseMs / 1000;
    const stops = COURSE.map(({ at, block }) => ({ time: at * course, block }));
    const sheet = new Image();
    let shape: HTMLCanvasElement | null = null;
    let request = 0;
    let last: number | null = null;
    let time = 0;
    let left: number | null = null; // when the runner set off to the right
    let coloured = 0; // how much of the runner has its colours, following the items

    function resize() {
      const scale = window.innerWidth >= 700 ? 3 : 2;
      canvas.width = Math.ceil(canvas.parentElement!.clientWidth / scale);
      canvas.height = HEIGHT;
      canvas.style.width = `${canvas.width * scale}px`;
      canvas.style.height = `${HEIGHT * scale}px`;
    }

    // the height of the jump over a block reached at `at`, now
    const jump = (at: number) => {
      const u = (time - at) / JUMP_S + 0.5;
      return u > 0 && u < 1 ? 4 * JUMP_H * u * (1 - u) : 0;
    };

    function draw() {
      const width = canvas.width;
      ctx.clearRect(0, 0, width, HEIGHT);
      drawBackdrop(ctx, width, time * SPEED);

      const stand = Math.round(width * (0.32 + 0.18 * Math.min(1, Math.max(0, (time - course) / 0.6)))) - FRAME_W / 2;
      const enter = still ? 1 : Math.min(1, time / (0.2 * course));
      const dash = left === null ? 0 : 1500 * (time - left) ** 2;
      const x = Math.round(-FRAME_W + (stand + FRAME_W) * (1 - (1 - enter) ** 2) + dash);
      const reach = (at: number) => Math.round(stand + FRAME_W / 2 + (at - time) * SPEED); // where a thing on the road is

      const lap = Math.max(1, Math.round((time - course) / LAP_S));
      const blocks = stops.filter((stop) => stop.block).map((stop) => stop.time);
      if (time > course - JUMP_S && !still) blocks.push(course + lap * LAP_S, course + (lap + 1) * LAP_S);
      blocks.forEach((at) => drawBlock(ctx, reach(at) - BLOCK / 2));
      const height = Math.max(0, ...blocks.map(jump));

      const got = still ? ITEMS.length : stops.filter((stop) => time >= stop.time).length;
      stops.forEach((stop, i) => {
        const itemY = GROUND - (stop.block ? 60 : 24) - 4;
        if (time < stop.time && !still) {
          drawIcon(ctx, ITEMS[i], reach(stop.time) - 4, itemY + Math.round(Math.sin(time * 6 + i)));
        }
        const since = time - stop.time;
        if (since >= 0 && since < 0.4 && !still) { // sparks where it was
          ctx.fillStyle = since < 0.2 ? "#ffffff" : COLORS.y;
          for (let k = 0; k < 8; k++) {
            const angle = (k * Math.PI) / 4;
            const r = 6 + since * 60;
            ctx.fillRect(Math.round(stand + FRAME_W / 2 + Math.cos(angle) * r), Math.round(itemY + 4 + Math.sin(angle) * r), 2, 2);
          }
        }
      });

      // dust behind the feet, and the runner's shadow
      if (height === 0 && !still && enter > 0) {
        for (let k = 0; k < 4; k++) {
          const age = (time * 3 + k / 4) % 1;
          const size = age < 0.5 ? 3 : 2;
          ctx.fillStyle = k % 2 ? "#a36cff" : "#6034b9";
          ctx.globalAlpha = 1 - age;
          ctx.fillRect(Math.round(x + 6 - age * 22), Math.round(GROUND - 3 - age * 6 - noise(k) * 3), size, size);
        }
        ctx.globalAlpha = 1;
      }
      ctx.fillStyle = "rgba(5, 3, 13, 0.55)";
      const shadow = 24 - Math.round(height / 4);
      ctx.fillRect(x + FRAME_W / 2 - shadow / 2, GROUND + 1, shadow, 2);

      const frame = still ? 0 : height > 0 ? JUMP_FRAME : Math.floor(time * 11) % RUN_FRAMES;
      const y = GROUND - FEET - Math.round(height) + 1;
      const cut = Math.round(FRAME_H * (1 - coloured)); // above it the runner is still a shape
      if (cut > 0) ctx.drawImage(shape!, frame * FRAME_W, 0, FRAME_W, cut, x, y, FRAME_W, cut);
      if (cut < FRAME_H) {
        ctx.drawImage(sheet, frame * FRAME_W, cut, FRAME_W, FRAME_H - cut, x, y + cut, FRAME_W, FRAME_H - cut);
      }

      // what has been collected; this is the loading bar
      const slot = 15;
      const first = Math.round(width / 2 - (ITEMS.length * slot - 2) / 2);
      ITEMS.forEach((item, i) => {
        const sx = first + i * slot;
        const sy = HEIGHT - 14;
        ctx.fillStyle = i < got ? "#65f4ff" : "#46307d";
        ctx.fillRect(sx, sy, 13, 13);
        ctx.fillStyle = "#100724";
        ctx.fillRect(sx + 1, sy + 1, 11, 11);
        if (i < got) drawIcon(ctx, item, sx + 2, sy + 2);
      });
      return got;
    }

    function tick(now: number) {
      time += last === null ? 0 : Math.min(0.05, (now - last) / 1000);
      last = now;
      if (phaseRef.current !== "run" && time < course) time = course; // skipped
      if (phaseRef.current === "exit" && left === null) left = time;
      const got = draw();
      coloured += (got / ITEMS.length - coloured) * 0.2;
      if (got === ITEMS.length && coloured > 0.98) coloured = 1;
      request = requestAnimationFrame(tick);
    }

    function start() {
      shape = silhouette(sheet);
      resize();
      if (still) {
        coloured = 1;
        draw();
      } else {
        request = requestAnimationFrame(tick);
      }
    }

    function onResize() {
      if (!shape) return;
      resize();
      draw();
    }

    sheet.onload = start;
    sheet.src = sheetUrl;
    window.addEventListener("resize", onResize);
    return () => {
      sheet.onload = null;
      cancelAnimationFrame(request);
      window.removeEventListener("resize", onResize);
    };
  }, [courseMs]);

  return <canvas ref={canvasRef} className={className} aria-hidden="true" />;
}
