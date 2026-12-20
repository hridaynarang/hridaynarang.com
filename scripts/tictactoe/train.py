"""
Trains the tic-tac-toe agents shown at /projects/tictactoe.

Same setup as the notebook version: a 9 -> 64 -> 64 -> 9 MLP policy (plus a
1-number value head for the methods that use a critic), playing X against a
random O, learning only from win (+1), draw (0) or loss (-1).

Written in NumPy with hand-written gradients so it runs anywhere:
    python scripts/tictactoe/train.py
Writes public/tictactoe/models.json (weights at a few points in training,
plus win-rate curves).
"""
import base64
import json
import os
import random

import numpy as np

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for x, y, z in LINES:
        if b[x] != 0 and b[x] == b[y] == b[z]:
            return b[x]
    return 0 if 0 not in b else None


# ---------------------------------------------------------------- network


class Net:
    """Shared body, a policy head (9 move scores) and a value head (1 number)."""

    def __init__(self, rng, hidden=64):
        def layer(i, o):
            k = 1 / np.sqrt(i)  # PyTorch's default init
            return rng.uniform(-k, k, (i, o)), rng.uniform(-k, k, o)

        self.p = {}
        self.p["W1"], self.p["b1"] = layer(9, hidden)
        self.p["W2"], self.p["b2"] = layer(hidden, hidden)
        self.p["Wp"], self.p["bp"] = layer(hidden, 9)
        self.p["Wv"], self.p["bv"] = layer(hidden, 1)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, X):
        """X: (N, 9) boards. Returns cache with probs (N, 9) and values (N,)."""
        p = self.p
        z1 = X @ p["W1"] + p["b1"]; h1 = np.maximum(z1, 0)
        z2 = h1 @ p["W2"] + p["b2"]; h2 = np.maximum(z2, 0)
        logits = h2 @ p["Wp"] + p["bp"]
        logits = np.where(X != 0, -1e9, logits)  # mask taken squares
        logits -= logits.max(1, keepdims=True)
        e = np.exp(logits)
        probs = e / e.sum(1, keepdims=True)
        values = (h2 @ p["Wv"] + p["bv"])[:, 0]
        return dict(X=X, z1=z1, h1=h1, z2=z2, h2=h2, probs=probs, values=values)

    def backward(self, c, dlogp, dvalue):
        """dlogp: dLoss/dlog pi(a) per sample, with the actions in self._a.
        dvalue: dLoss/dV per sample (zeros for methods without a critic)."""
        p, N = self.p, len(dlogp)
        onehot = np.zeros_like(c["probs"]); onehot[np.arange(N), self._a] = 1
        dlogits = dlogp[:, None] * (onehot - c["probs"])  # d log softmax
        g = {}
        g["Wp"] = c["h2"].T @ dlogits; g["bp"] = dlogits.sum(0)
        g["Wv"] = c["h2"].T @ dvalue[:, None]; g["bv"] = dvalue.sum(keepdims=True)
        dh2 = dlogits @ p["Wp"].T + dvalue[:, None] @ p["Wv"].T
        dz2 = dh2 * (c["z2"] > 0)
        g["W2"] = c["h1"].T @ dz2; g["b2"] = dz2.sum(0)
        dz1 = (dz2 @ p["W2"].T) * (c["z1"] > 0)
        g["W1"] = c["X"].T @ dz1; g["b1"] = dz1.sum(0)
        return g

    def adam(self, g, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k in self.p:
            self.m[k] = b1 * self.m[k] + (1 - b1) * g[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * g[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)


# ---------------------------------------------------------------- games


def play(net, rng, greedy=False):
    """Agent is X vs a random O. Returns boards, moves, log-probs, values, result."""
    board = [0] * 9
    boards, moves, logps, values = [], [], [], []
    player = 1
    while winner(board) is None:
        if player == 1:
            c = net.forward(np.array([board], dtype=np.float64))
            pr = c["probs"][0]
            m = int(pr.argmax()) if greedy else int(rng.choice(9, p=pr))
            boards.append(board.copy()); moves.append(m)
            logps.append(np.log(pr[m] + 1e-12)); values.append(c["values"][0])
        else:
            m = random.choice([i for i in range(9) if board[i] == 0])
        board[m] = player
        player = -player
    return boards, moves, logps, values, winner(board)


def win_rate(net, rng, games=500):
    return sum(play(net, rng)[4] == 1 for _ in range(games)) / games


# ---------------------------------------------------------------- advantages


def adv_reinforce(games):
    return [np.full(len(g[1]), float(g[4])) for g in games]


def adv_td(games):
    """A2C / PPO: advantage = reward + V(next) - V(now); last move uses the result."""
    out = []
    for _, _, _, vals, result in games:
        v = np.array(vals)
        nxt = np.append(v[1:], result)  # value after the move; the result at the end
        out.append(nxt - v)
    return out


def adv_group(games, group_size=16):
    """GRPO: each game's result vs its group's mean and std, shared by every move."""
    out = []
    for i in range(0, len(games), group_size):
        grp = games[i:i + group_size]
        R = np.array([g[4] for g in grp], dtype=np.float64)
        A = (R - R.mean()) / (R.std() + 1e-8)
        out += [np.full(len(g[1]), a) for g, a in zip(grp, A)]
    return out


METHODS = {
    #            advantage        critic  passes per batch  clip
    "reinforce": (adv_reinforce,  False,  1,                None),
    "a2c":       (adv_td,         True,   1,                None),
    "ppo":       (adv_td,         True,   4,                0.2),
    "grpo":      (adv_group,      False,  4,                0.2),
}


# ---------------------------------------------------------------- training

# Points in training where weights are saved (multiples of the 32-game batch).
CHECKPOINTS = (0, 1024, 4096, 16384, 65536)



def train(method, total_games=CHECKPOINTS[-1], batch=32, checkpoints=CHECKPOINTS,
          eval_every=2048, seed=0):
    rng = np.random.default_rng(seed); random.seed(seed)
    net = Net(np.random.default_rng(1234))  # same starting weights for every method
    advantage, critic, passes, clip = METHODS[method]
    saved, curve, played = {}, [], 0

    def snapshot():
        saved[played] = {k: net.p[k].copy() for k in ("W1", "b1", "W2", "b2", "Wp", "bp")}
        curve.append((played, win_rate(net, rng, games=2000)))

    snapshot()
    while played < total_games:
        games = [play(net, rng) for _ in range(batch)]
        played += batch
        A = np.concatenate(advantage(games))
        X = np.array([b for g in games for b in g[0]], dtype=np.float64)
        net._a = np.array([m for g in games for m in g[1]])
        old_logp = np.array([lp for g in games for lp in g[2]])
        old_v = np.array([v for g in games for v in g[3]])
        targets = old_v + A  # what each value guess should have been
        N = len(A)

        for _ in range(passes):
            c = net.forward(X)
            new_logp = np.log(c["probs"][np.arange(N), net._a] + 1e-12)
            ratio = np.exp(new_logp - old_logp)
            if clip is None:
                dobj = A * ratio  # = A on the only pass
            else:
                clipped = np.clip(ratio, 1 - clip, 1 + clip)
                use_unclipped = ratio * A <= clipped * A
                dobj = np.where(use_unclipped, A * ratio, 0.0)
            dlogp = -dobj / N  # loss = -mean(objective)
            dvalue = (c["values"] - targets) / N if critic else np.zeros(N)  # 0.5 * MSE
            net.adam(net.backward(c, dlogp, dvalue))

        if played in checkpoints:
            snapshot()
        elif played % eval_every == 0:
            curve.append((played, win_rate(net, rng)))
        if played % eval_every == 0:
            print(f"{method:9s} games {played:6d}  win rate {curve[-1][1]:.2f}")
    return saved, curve


def pack(arr):
    return base64.b64encode(arr.astype("<f4").tobytes()).decode()


if __name__ == "__main__":
    out = {"checkpoints": list(CHECKPOINTS), "methods": {}}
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
