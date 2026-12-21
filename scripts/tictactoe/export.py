"""
Trains all four methods with train.py and writes public/tictactoe/models.json:
the policy weights at a few points in training, plus win-rate curves.

    python scripts/tictactoe/export.py
"""
import base64
import json
import os

import numpy as np

from train import HIDDEN, METHODS, losing_lines, train, win_rate

CHECKPOINTS = (0, 1024, 4096, 16384, 65536)  # games played; multiples of the 32-game batch
POLICY = ("body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias", "policy_head.weight", "policy_head.bias")


def pack(t):
    return base64.b64encode(np.ascontiguousarray(t.detach().numpy(), dtype="<f4").tobytes()).decode()


out = {"hidden": HIDDEN, "checkpoints": list(CHECKPOINTS), "methods": {}}
for method in METHODS:
    weights, curve, losing = {}, [], {}

    def record(net, played):
        if played in CHECKPOINTS:
            state = net.state_dict()
            weights[str(played)] = {k: pack(state[k]) for k in POLICY}
            curve.append([played, round(win_rate(net, games=2000), 3)])
            losing[str(played)] = losing_lines(net)
        elif played % 2048 == 0:
            curve.append([played, round(win_rate(net), 3)])
        if played % 2048 == 0:
            print(f"{method:9s} games {played:6d}  win rate {curve[-1][1]:.2f}")

    train(method, games=CHECKPOINTS[-1], on_batch=record)
    out["methods"][method] = {"curve": curve, "weights": weights, "losing": losing}
    print(method, "lost games at each checkpoint:", losing)

path = os.path.join(os.path.dirname(__file__), "..", "..", "public", "tictactoe", "models.json")
with open(path, "w") as f:
    json.dump(out, f, separators=(",", ":"))
print("wrote", os.path.normpath(path), os.path.getsize(path) // 1024, "KB")
