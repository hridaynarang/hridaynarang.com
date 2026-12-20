import type { Metadata } from "next";
import { Frame } from "@/components/frame";
import { TicTacToeLab } from "@/components/tictactoe-lab";

const DESCRIPTION =
  "One small network learns tic-tac-toe from wins and losses alone, trained four ways: REINFORCE, A2C, PPO and GRPO. Play each one at any point in training.";

export const metadata: Metadata = {
  title: "tic-tac-toe with RL · hriday narang",
  description: DESCRIPTION,
  openGraph: { title: "Teaching an MLP tic-tac-toe with RL", description: DESCRIPTION },
};

const METHODS = [
  {
    name: "REINFORCE",
    text: "Every move in a game gets the game’s result: +1, 0 or −1. Simple, but a blunder in a game it went on to win still gets credit.",
  },
  {
    name: "A2C",
    text: "Adds a critic, a second output that estimates how good the board is. A move’s score is how much it changed that estimate, so a blunder gets punished even in a win.",
  },
  {
    name: "PPO",
    text: "A2C, but each batch of games is reused for four updates. Clipping stops any move’s probability from drifting more than 20% from where it was when the games were played, which keeps the reuse safe.",
  },
  {
    name: "GRPO",
    text: "Drops the critic. It plays games in groups of 16 and scores each game against its group’s average, then trains with PPO’s clipping and reuse.",
  },
];

export default function TicTacToe() {
  return (
    <Frame active="projects">
      <article className="flex flex-col gap-8 px-6 py-10 sm:px-10">
        <header className="flex flex-col gap-3">
          <h1 className="text-2xl font-medium tracking-tight text-balance">Teaching an MLP tic-tac-toe with RL</h1>
          <p className="text-[17px] leading-relaxed text-muted">
            <span className="text-fg">A tiny network (9 squares in, a score for each square out) plays X against an opponent that moves at random.</span>{" "}
            It never sees a correct move. It only finds out whether each game ended in a win, draw or loss. I trained it four ways, and you can play any of them at five points in training.
          </p>
        </header>

        <TicTacToeLab />

        <section className="flex flex-col gap-3">
          <h2 className="font-mono text-[13px] tracking-wider text-faint uppercase">How it learns</h2>
          <p className="text-[17px] leading-relaxed text-muted">
            <span className="text-fg">All four use the same update: make moves that turned out better than expected more likely, and moves that turned out worse less likely.</span>{" "}
            In code it’s cross-entropy on the agent’s own moves, weighted by a score called the advantage. The methods differ in how they compute that score and how many times they reuse each batch of games.
          </p>
          <dl className="flex flex-col gap-3">
            {METHODS.map((m) => (
              <div key={m.name} className="grid gap-1 sm:grid-cols-[6.5rem_1fr] sm:gap-4">
                <dt className="font-mono text-[13px] tracking-wider uppercase sm:pt-[3px]">{m.name}</dt>
                <dd className="text-[15px] leading-relaxed text-muted">{m.text}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section className="flex flex-col gap-3">
          <h2 className="font-mono text-[13px] tracking-wider text-faint uppercase">What to notice</h2>
          <ul className="flex flex-col gap-2 text-[15px] leading-relaxed text-muted">
            <li><span className="text-fg">Untrained, the shading is flat</span> and every method plays at random. A random X still wins 58% of the time, since it moves first.</li>
            <li><span className="text-fg">PPO and GRPO learn faster.</span> After about 1,000 games they win around 80% against a random player, while REINFORCE and A2C are near 62%. Reusing each batch four times gets more out of every game.</li>
            <li><span className="text-fg">It attacks well and defends badly.</span> It only ever played a random opponent, which almost never sets up a threat, so it rarely got punished for ignoring one. Make a threat and see if it blocks. Beating a random player 99% of the time says little about playing a person.</li>
          </ul>
        </section>

        <p className="text-[15px] text-muted">
          The training code is{" "}
          <a
            href="https://github.com/hridaynarang/hridaynarang.com/blob/main/scripts/tictactoe/train.py"
            target="_blank"
            rel="noreferrer"
            className="underline decoration-faint/50 underline-offset-[3px] transition-colors hover:decoration-fg"
          >
            one Python file
          </a>
          . The network runs in your browser.
        </p>
      </article>
    </Frame>
  );
}
