import type { Metadata } from "next";
import { Frame } from "@/components/frame";
import { serif } from "@/app/writing/serif";
import { Eq, M } from "@/components/eq";
import Link from "next/link";
import { TicTacToeLab } from "@/components/tictactoe-lab";
import { methods } from "@/lib/tictactoe-methods";

const DESCRIPTION =
  "An MLP learns tic-tac-toe from wins and losses alone, trained four ways: REINFORCE, A2C, PPO and GRPO.";

export const metadata: Metadata = {
  title: "tic-tac-toe · hriday narang",
  description: DESCRIPTION,
  openGraph: { title: "Tic-Tac-Toe", description: DESCRIPTION },
};

/** A labeled example position: square index in the corner, its value in the vector below. */
function ExampleBoard() {
  const board = [1, 0, -1, 0, -1, 0, 0, 0, 1];
  return (
    <div className="mx-auto grid w-40 grid-cols-3 border-l border-t border-fg" role="img" aria-label="Example board with squares numbered 0 to 8">
      {board.map((v, i) => (
        <div key={i} className="relative flex aspect-square items-center justify-center border-r border-b border-fg text-xl font-medium text-fg">
          <span className={`${serif.className} absolute top-0.5 left-1 text-[12px] font-normal text-faint italic`}>
            b<sub>{i}</sub>
          </span>
          {v === 1 ? "X" : v === -1 ? "O" : null}
        </div>
      ))}
    </div>
  );
}

export default function TicTacToe() {
  return (
    <Frame active="projects">
      <article className="flex flex-col gap-8 px-6 py-10 sm:px-10">
        <header className="flex flex-col gap-1.5">
          <h1 className="text-2xl font-medium tracking-tight">Tic-Tac-Toe</h1>
          <p className="font-mono text-[13px] tracking-wider text-faint uppercase">Policy gradient algorithms</p>
        </header>

        <TicTacToeLab />

        <section className="flex flex-col gap-3 border-t border-line pt-8 text-[15px] leading-relaxed text-muted">
          <h2 className="text-lg font-medium tracking-tight text-fg">What I found</h2>
          <p>
            PPO and GRPO learned the fastest, because they train on each batch of games four times instead of once. After 4,096 games, they won 88% and 85% of games against a random player, while REINFORCE and A2C won 58% and 67%.
          </p>
          <p>
            The agent you can play above practiced against two opponents, a random player in half of its games and a perfect player in the other half. To see what each half adds, I also trained all four methods against each opponent on its own.
          </p>
          <p>
            Against a random opponent, the +1 reward for a win is common, so the policy gradient mostly pushes up moves that lead to wins. The models won 95 to 98% of games against a random player but lost 47 to 79% against a perfect one. A random opponent rarely exploits an unblocked threat, so states where the agent fails to block almost never produce a −1, and the policy gets no gradient telling it to defend.
          </p>
          <p>
            Against a perfect opponent, the best possible return is 0, so the only learning signal is the gap between a draw (0) and a loss (−1). The policy learns to avoid losing, and the models almost never lost to perfect play, but won only 57 to 69% against a random player, barely above the 58% a random X wins. A perfect opponent never lets the game reach a state where the agent can win, so a +1 never appears in training. Once the policy stops losing, every return is 0, every advantage is 0, and the gradient vanishes.
          </p>
          <p>
            Mixing the two opponents covers both cases. The random games supply the +1 rewards that teach the policy to win, and the perfect games supply the −1 rewards that teach it to block. The models won 93 to 96% of games against a random player and lost under 1% against a perfect one.
          </p>
        </section>

        <section className="flex flex-col gap-3 border-t border-line pt-8 text-[15px] leading-relaxed text-muted">
          <h2 className="text-lg font-medium tracking-tight text-fg">How it works</h2>
          <p>The board is the state. X is 1, O is −1 and an empty square is 0, read in this order.</p>
          <ExampleBoard />
          <Eq>
            <i>s</i> = (<i>b</i><sub>0</sub>, <i>b</i><sub>1</sub>, …, <i>b</i><sub>8</sub>) = (1, 0, −1, 0, −1, 0, 0, 0, 1)
          </Eq>
          <p>The policy gives a probability to each empty square.</p>
          <Eq>
            <i>π</i><sub>θ</sub>(<i>a</i> | <i>s</i>) = softmax(<i>f</i><sub>θ</sub>(<i>s</i>))
          </Eq>
          <p>The only reward is the result, at the end of the game.</p>
          <Eq>
            <i>R</i> ∈ {"{"}+1, 0, −1{"}"}
          </Eq>
          <p>
            Each method raises the probability of moves with a positive advantage <M>A</M> and lowers the rest. They differ in how they compute <M>A</M> and how many steps they take on each batch of 32 games, half against a random player and half against a perfect one.
          </p>
          <Eq>
            ∇<i>J</i> = 𝔼[ ∇ log <i>π</i><sub>θ</sub>(<i>a</i> | <i>s</i>) · <i>A</i> ]
          </Eq>
          <h3 className="mt-4 text-[15px] font-medium text-fg">MLP policy</h3>
          <p>The policy is a small multilayer perceptron.</p>
          <Eq>9 → 32 → 32 → 9</Eq>
          <p>
            The 9 inputs are the state of the board <M>s</M>, and the 9 outputs are a score for each square. Masking gives occupied squares a probability of 0, and a softmax turns the scores of the empty squares into the probabilities shaded on the board above. The forward pass is
          </p>
          <Eq>
            <i>f</i>(<i>s</i>) = <i>W</i><sub>3</sub> <i>σ</i>(<i>W</i><sub>2</sub> <i>σ</i>(<i>W</i><sub>1</sub><i>s</i> + <i>b</i><sub>1</sub>) + <i>b</i><sub>2</sub>) + <i>b</i><sub>3</sub>
          </Eq>
          <p>with ReLU activations,</p>
          <Eq>
            <i>σ</i>(<i>x</i>) = max(0, <i>x</i>)
          </Eq>
          <p>
            The policy has 1,673 parameters, takes up about 7 KB, and runs entirely in your browser in TypeScript, with no server or ML framework. A2C and PPO also train a one-number output for the critic <M>V</M>(<M>s</M>), which the browser doesn’t need. Training was done in{" "}
            <Link
              href="/projects/tictactoe/code"
              className="underline decoration-faint/50 underline-offset-[3px] transition-colors hover:text-fg hover:decoration-fg"
            >
              PyTorch
            </Link>
            .
          </p>
        </section>

        <section className="flex flex-col gap-3 border-t border-line pt-8">
          <h2 className="text-lg font-medium tracking-tight">The methods</h2>
          <ul className="flex flex-col">
            {methods.map((m) => (
              <li key={m.slug} className="border-b border-line">
                <Link
                  href={`/projects/tictactoe/${m.slug}`}
                  className="group flex items-baseline justify-between gap-4 py-3"
                >
                  <span className="flex flex-col gap-0.5 sm:flex-row sm:items-baseline sm:gap-4">
                    <span className="w-28 font-mono text-[13px] tracking-wider uppercase">{m.name}</span>
                    <span className="text-[15px] text-muted transition-colors group-hover:text-fg">{m.full}</span>
                  </span>
                  <span aria-hidden className="text-faint transition-colors group-hover:text-fg">→</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>

      </article>
    </Frame>
  );
}
