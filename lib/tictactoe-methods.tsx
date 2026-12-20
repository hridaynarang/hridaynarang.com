import { Eq, M } from "@/components/eq";

/**
 * The four methods on the tic-tac-toe project, one page each at
 * /projects/tictactoe/[slug]. Order matters: each builds on the one before.
 */

export type MethodSlug = "reinforce" | "a2c" | "ppo" | "grpo";

export type MethodPage = {
  slug: MethodSlug;
  name: string;
  full: string;
  /** One line for the front page: what it changes. */
  summary: string;
  body: React.ReactNode;
  /** The part of scripts/tictactoe/train.py that is specific to it. */
  code: string;
};

const pi = (
  <>
    <i>π</i>(<i>a</i><sub>t</sub> | <i>s</i><sub>t</sub>)
  </>
);
const A = (
  <>
    <i>A</i><sub>t</sub>
  </>
);
const rho = (
  <>
    <i>ρ</i><sub>t</sub>
  </>
);
const clipped = (
  <>
    −𝔼[ min({rho}{A}, clip({rho}, 0.8, 1.2) {A}) ]
  </>
);

export const methods: MethodPage[] = [
  {
    slug: "reinforce",
    name: "REINFORCE",
    full: "Monte Carlo policy gradient",
    summary: "Scores every move by the game’s result.",
    body: (
      <>
        <p>Every move in a game gets the game’s result as its score. A win counts for every move in it, including the bad ones.</p>
        <Eq>
          {A} = <i>R</i>,&nbsp;&nbsp;<i>R</i> ∈ {"{"}+1, 0, −1{"}"}
        </Eq>
        <p>The policy takes one gradient step on each batch of 32 games, then throws the batch away.</p>
        <Eq>
          <i>L</i> = −𝔼[ log {pi} · {A} ]
        </Eq>
        <p>
          REINFORCE is the simplest method, but the policy needs the most games to learn with it. It scores every move using only the final result of the game, so in a game the policy won, every move it made gets the same reward, including the bad ones. The other three methods are all ways of giving each move a fairer score, and REINFORCE is almost never used on its own.
        </p>
      </>
    ),
    code: `def adv_reinforce(games):
    """Every move gets its game's result."""
    return [torch.full((len(g[1]),), float(g[4])) for g in games]

# one pass per batch
policy_loss = -(log_probs * advs).mean()`,
  },
  {
    slug: "a2c",
    name: "A2C",
    full: "Advantage actor-critic",
    summary: "Adds a critic so a bad move is punished even in a won game.",
    body: (
      <>
        <p>
          A2C adds a second output to the network, the critic <M>V</M>(<M>s</M>), which predicts the result from any board. A move is scored by how much it changed that prediction.
        </p>
        <Eq>
          {A} = <i>r</i><sub>t</sub> + <i>V</i>(<i>s</i><sub>t+1</sub>) − <i>V</i>(<i>s</i><sub>t</sub>)
        </Eq>
        <p>
          Rewards are 0 until the game ends, so mid-game the score is the change in <M>V</M>. After the last move it is the result minus <M>V</M>. A bad move lowers <M>V</M>, so it gets a negative score even in a game that was won.
        </p>
        <p>The critic trains on the same games, pulled toward the value of the board that came next.</p>
        <Eq>
          <i>L</i> = −𝔼[ log {pi} · {A} ] + ½ 𝔼[ (<i>V</i>(<i>s</i><sub>t</sub>) − <i>y</i><sub>t</sub>)² ],&nbsp;&nbsp;<i>y</i><sub>t</sub> = <i>V</i>(<i>s</i><sub>t</sub>) + {A}
        </Eq>
        <p>
          A2C gives each move its own score by adding a critic, a second part of the network that predicts how likely the policy is to win from any board. A move that made the board better scores well and a move that made it worse scores badly, even in a game the policy won. A2C is almost never used in practice, though, because PPO does the same thing and learns more from every batch of games.
        </p>
      </>
    ),
    code: `def adv_td(games):
    """advantage = reward + V(next) - V(now). After the last move, V(next) is the result."""
    out = []
    for _, _, _, values, result in games:
        v = torch.stack(values)
        nxt = torch.cat([v[1:], torch.tensor([float(result)])])
        out.append(nxt - v)
    return out

targets = old_values + advs
loss = -(log_probs * advs).mean() + 0.5 * ((values - targets) ** 2).mean()`,
  },
  {
    slug: "ppo",
    name: "PPO",
    full: "Proximal policy optimization",
    summary: "Reuses each batch for 4 steps, with clipping to keep them safe.",
    body: (
      <>
        <p>PPO scores moves the same way as A2C but takes 4 gradient steps on each batch instead of 1.</p>
        <Eq>
          {A} = <i>r</i><sub>t</sub> + <i>V</i>(<i>s</i><sub>t+1</sub>) − <i>V</i>(<i>s</i><sub>t</sub>)
        </Eq>
        <p>
          After the first step, the policy is no longer the one that played the games. <M>ρ</M> tracks how much each move’s probability has changed since then.
        </p>
        <Eq>
          {rho} = <i>π</i><sub>new</sub>(<i>a</i><sub>t</sub> | <i>s</i><sub>t</sub>) / <i>π</i><sub>old</sub>(<i>a</i><sub>t</sub> | <i>s</i><sub>t</sub>)
        </Eq>
        <p>
          Once <M>ρ</M> leaves 0.8 to 1.2, the loss stops rewarding further change, so the extra steps can’t run away. If a step moves a probability the wrong way, the min keeps the full gradient so the next step can undo it.
        </p>
        <Eq>
          <i>L</i> = {clipped} + ½ 𝔼[ (<i>V</i>(<i>s</i><sub>t</sub>) − <i>y</i><sub>t</sub>)² ]
        </Eq>
        <p>
          PPO scores moves the same way A2C does, but after playing a batch of games it trains on them four times instead of once, so it learns more from the same number of games. To keep those extra passes from changing the policy too much, it limits how far any move’s probability can move from where it was when the games were played. That’s why PPO replaced A2C, and it’s still the default for training robots and game-playing agents.
        </p>
      </>
    ),
    code: `for _ in range(4):                      # reuse the batch
    logits, values = net(boards)
    log_probs = torch.distributions.Categorical(logits=logits).log_prob(moves)
    ratio = torch.exp(log_probs - old_log_probs)
    clipped = ratio.clamp(0.8, 1.2)
    policy_loss = -torch.min(ratio * advs, clipped * advs).mean()
    loss = policy_loss + 0.5 * ((values - targets) ** 2).mean()`,
  },
  {
    slug: "grpo",
    name: "GRPO",
    full: "Group relative policy optimization",
    summary: "Drops the critic and scores each game against its group.",
    body: (
      <>
        <p>
          GRPO is PPO without the critic. It plays games in groups of 16 and scores each game against the rest of its group. Every move in a game shares that score.
        </p>
        <Eq>
          <i>A</i><sub>i</sub> = (<i>R</i><sub>i</sub> − mean(<i>R</i>)) / (std(<i>R</i>) + 10<sup>−8</sup>)
        </Eq>
        <p>It keeps PPO’s 4 steps per batch and its clipping, and drops the critic’s loss.</p>
        <Eq>
          <i>L</i> = {clipped}
        </Eq>
        <p>
          A group where all 16 games end the same way gives every game a score of 0 and teaches nothing. The 10<sup>−8</sup> keeps that case from dividing by zero.
        </p>
        <p>
          GRPO is PPO without the critic. It plays several games from the same starting position and scores each game by how it did compared with the others. It’s what’s used to train LLMs, because an LLM’s critic would have to read and understand the whole answer, so it would need to be about as large as the LLM itself, which doubles the cost. In tic-tac-toe, dropping the critic didn’t slow it down.
        </p>
      </>
    ),
    code: `def adv_group(games, group_size=16):
    out = []
    for i in range(0, len(games), group_size):
        group = games[i:i + group_size]
        r = torch.tensor([float(g[4]) for g in group])
        a = (r - r.mean()) / (r.std(unbiased=False) + 1e-8)
        out += [torch.full((len(g[1]),), a[j].item()) for j, g in enumerate(group)]
    return out

# then PPO's clipped loop, without the critic term`,
  },
];

export function getMethod(slug: string) {
  return methods.find((m) => m.slug === slug);
}
