"""
Trains a tic-tac-toe policy with REINFORCE, A2C, PPO or GRPO.

A 9 -> 32 -> 32 -> 9 MLP (plus a 1-number value head for the methods that
use a critic) plays X against an O that is perfect half the time and random
the other half. It learns only from the result: win +1, draw 0, loss -1.

    pip install torch
    python scripts/tictactoe/train.py

export.py runs this for the site and saves the weights the page uses.
"""
import random
from functools import lru_cache

import torch
import torch.nn as nn

LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
    (0, 4, 8), (2, 4, 6),             # diagonals
]

# Width of each hidden layer.
HIDDEN = 32


def winner(board):
    for a, b, c in LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0 if 0 not in board else None


def random_player(board):
    return random.choice([i for i in range(9) if board[i] == 0])


@lru_cache(maxsize=None)
def value(board, player):
    """Best result `player` can force with `player` to move: +1, 0 or -1."""
    w = winner(board)
    if w is not None:
        return w * player
    return max(-value(board[:i] + (player,) + board[i + 1:], -player) for i in range(9) if board[i] == 0)


def perfect_player(board):
    """Minimax O: a random move among the best ones, so games vary."""
    b = tuple(board)
    scores = {i: -value(b[:i] + (-1,) + b[i + 1:], 1) for i in range(9) if b[i] == 0}
    return random.choice([i for i, s in scores.items() if s == max(scores.values())])


# ---------------------------------------------------------------- network


class ActorCritic(nn.Module):
    """Shared body, a policy head (9 move scores) and a value head (1 number).
    REINFORCE and GRPO only train the policy head; the value head goes unused."""

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(9, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, 9)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, boards):
        """boards: (N, 9) tensor. Returns masked logits (N, 9) and values (N,)."""
        h = self.body(boards)
        logits = self.policy_head(h).masked_fill(boards != 0, -1e9)
        return logits, self.value_head(h).squeeze(-1)


# ---------------------------------------------------------------- games


@torch.no_grad()
def play(net, opponent=random_player):
    """Agent is X vs `opponent` as O. Returns boards, moves, old log-probs, values, result."""
    board = [0] * 9
    boards, moves, log_probs, values = [], [], [], []
    player = 1
    while winner(board) is None:
        if player == 1:
            logits, value = net(torch.tensor([board], dtype=torch.float32))
            dist = torch.distributions.Categorical(logits=logits[0])
            move = dist.sample()
            boards.append(board.copy())
            moves.append(move.item())
            log_probs.append(dist.log_prob(move))
            values.append(value[0])
            move = move.item()
        else:
            move = opponent(board)
        board[move] = player
        player = -player
    return boards, moves, log_probs, values, winner(board)


def win_rate(net, games=500):
    return sum(play(net)[4] == 1 for _ in range(games)) / games


@torch.no_grad()
def losing_lines(net):
    """Plays the agent's top move against every possible O reply and counts lost games. 0 = it never loses."""
    def walk(board, player):
        w = winner(board)
        if w is not None:
            return int(w == -1)
        if player == 1:
            moves = [net(torch.tensor([board], dtype=torch.float32))[0][0].argmax().item()]
        else:
            moves = [i for i in range(9) if board[i] == 0]
        return sum(walk(board[:i] + [player] + board[i + 1:], -player) for i in moves)
    return walk([0] * 9, 1)


# ---------------------------------------------------------------- advantages


def adv_reinforce(games):
    """Every move gets its game's result."""
    return [torch.full((len(g[1]),), float(g[4])) for g in games]


def adv_td(games):
    """A2C / PPO: advantage = reward + V(next) - V(now). Mid-game the reward is 0;
    after the last move there is no next board, so V(next) is the result."""
    out = []
    for _, _, _, values, result in games:
        v = torch.stack(values)
        nxt = torch.cat([v[1:], torch.tensor([float(result)])])
        out.append(nxt - v)
    return out


def adv_group(games, group_size=16):
    """GRPO: each game's result against its group's mean and std, shared by every move.
    The 1e-8 stops a group where every game ended the same way from dividing by zero."""
    out = []
    for i in range(0, len(games), group_size):
        group = games[i:i + group_size]
        r = torch.tensor([float(g[4]) for g in group])
        a = (r - r.mean()) / (r.std(unbiased=False) + 1e-8)
        out += [torch.full((len(g[1]),), a[j].item()) for j, g in enumerate(group)]
    return out


METHODS = {
    #            advantage        critic  passes per batch  clip
    "reinforce": (adv_reinforce,  False,  1,                None),
    "a2c":       (adv_td,         True,   1,                None),
    "ppo":       (adv_td,         True,   4,                0.2),
    "grpo":      (adv_group,      False,  4,                0.2),
}


# ---------------------------------------------------------------- training


def train(method, games=65536, batch=32, lr=1e-3, seed=0, on_batch=None):
    """Train one policy. on_batch(net, games_played) runs before training and after every batch."""
    torch.manual_seed(1234)  # same starting weights for every method
    net = ActorCritic()
    torch.manual_seed(seed); random.seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    advantage, critic, passes, clip = METHODS[method]

    played = 0
    if on_batch:
        on_batch(net, played)
    while played < games:
        # 1. Play a batch of games with the current policy
        # Each group of 16 shares an opponent, so GRPO compares like with like.
        batch_games = [g for opp in random.choices([perfect_player, random_player], k=batch // 16)
                       for g in [play(net, opp) for _ in range(16)]]
        played += batch

        boards = torch.tensor([b for g in batch_games for b in g[0]], dtype=torch.float32)
        moves = torch.tensor([m for g in batch_games for m in g[1]])
        old_log_probs = torch.stack([lp for g in batch_games for lp in g[2]])
        old_values = torch.stack([v for g in batch_games for v in g[3]])
        advs = torch.cat(advantage(batch_games))
        targets = old_values + advs  # what each value guess should have been

        # 2. One or more update passes on that batch
        for _ in range(passes):
            logits, values = net(boards)
            log_probs = torch.distributions.Categorical(logits=logits).log_prob(moves)
            ratio = torch.exp(log_probs - old_log_probs)  # pi_new / pi_old, exactly 1 on the first pass
            if clip is None:
                policy_loss = -(ratio * advs).mean()  # same gradient as -(log_prob * adv)
            else:
                clipped = ratio.clamp(1 - clip, 1 + clip)
                policy_loss = -torch.min(ratio * advs, clipped * advs).mean()
            loss = policy_loss
            if critic:
                loss = loss + 0.5 * ((values - targets) ** 2).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

        if on_batch:
            on_batch(net, played)
    return net


if __name__ == "__main__":
    for method in METHODS:
        net = train(method)
        print(f"{method:9s} win rate vs random: {win_rate(net):.2f}, lost games out of every line: {losing_lines(net)}")
