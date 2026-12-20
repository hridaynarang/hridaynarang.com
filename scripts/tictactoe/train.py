"""
Trains the tic-tac-toe agents shown at /projects/tictactoe.

A 9 -> 32 -> 32 -> 9 MLP policy (plus a 1-number value head for the methods
that use a critic) plays X against a random O and learns only from the result:
win +1, draw 0, loss -1. Trained four ways: REINFORCE, A2C, PPO and GRPO.

    pip install torch numpy
    python scripts/tictactoe/train.py

Writes public/tictactoe/models.json: weights at a few points in training,
plus win-rate curves. The page runs the forward pass in the browser.
"""
import base64
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

# Width of each hidden layer.
HIDDEN = 32

# Points in training where weights are saved (multiples of the 32-game batch).
CHECKPOINTS = (0, 1024, 4096, 16384, 65536)


def winner(board):
    for a, b, c in LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0 if 0 not in board else None


def random_player(board):
    return random.choice([i for i in range(9) if board[i] == 0])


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
def play(net):
    """Agent is X vs a random O. Returns boards, moves, old log-probs, values, result."""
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
            move = random_player(board)
        board[move] = player
        player = -player
    return boards, moves, log_probs, values, winner(board)


def win_rate(net, games=500):
    return sum(play(net)[4] == 1 for _ in range(games)) / games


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


def train(method, batch=32, eval_every=2048, lr=1e-3, seed=0):
    torch.manual_seed(1234)  # same starting weights for every method
    net = ActorCritic()
    torch.manual_seed(seed); random.seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    advantage, critic, passes, clip = METHODS[method]
    saved, curve, played = {}, [], 0

    def snapshot():
        layers = {
            "W1": net.body[0].weight.T, "b1": net.body[0].bias,
            "W2": net.body[2].weight.T, "b2": net.body[2].bias,
            "Wp": net.policy_head.weight.T, "bp": net.policy_head.bias,
        }
        saved[played] = {k: v.detach().numpy().copy() for k, v in layers.items()}
        curve.append((played, win_rate(net, games=2000)))

    snapshot()
    while played < CHECKPOINTS[-1]:
        # 1. Play a batch of games with the current policy
        games = [play(net) for _ in range(batch)]
        played += batch

        boards = torch.tensor([b for g in games for b in g[0]], dtype=torch.float32)
        moves = torch.tensor([m for g in games for m in g[1]])
        old_log_probs = torch.stack([lp for g in games for lp in g[2]])
        old_values = torch.stack([v for g in games for v in g[3]])
        advs = torch.cat(advantage(games))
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

        if played in CHECKPOINTS:
            snapshot()
        elif played % eval_every == 0:
            curve.append((played, win_rate(net)))
        if played % eval_every == 0:
            print(f"{method:9s} games {played:6d}  win rate {curve[-1][1]:.2f}")
    return saved, curve


def pack(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode()


if __name__ == "__main__":
    out = {"hidden": HIDDEN, "checkpoints": list(CHECKPOINTS), "methods": {}}
    for method in METHODS:
        saved, curve = train(method)
        out["methods"][method] = {
            "curve": [[g, round(w, 3)] for g, w in sorted(curve)],
            "weights": {str(g): {k: pack(v) for k, v in w.items()} for g, w in saved.items()},
        }
    path = os.path.join(os.path.dirname(__file__), "..", "..", "public", "tictactoe", "models.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote", os.path.normpath(path), os.path.getsize(path) // 1024, "KB")
