"""
This is an optional training script that does a few training steps 
and shows how W_hh spectral radius changes during training, as well as how gradient flow behaves after updates. 
Not a part of the main experiment, might be used as a sanity check, or in the future experiments. 
Feel free to leave it as it is, or to use it for your own experiments. Have fun ;)
                                       
                                       - Andriy
"""

import numpy as np
import argparse
import json
from pathlib import Path
from src.model import MyRnN, scaler
from src.data import load_dataset


def spectral_radius(W):
    """
    Helper function to measure spectral radius
    """
    
    return float(np.max(np.abs(np.linalg.eigvals(W))))


def training(X_pool, Y_pool, params):
    out_dir = Path(params["output_dir"]) / params["tag"]
    out_dir.mkdir(parents=True, exist_ok=True)

    hidden = params["hidden_size"]
    lr = params["train_lr"]
    rho = params["rho"]
    steps = params["train_steps"]
    M = params["M"]
    seed = params["seed"]

    rng = np.random.default_rng(seed)

    model = MyRnN(
        input_size=params["input_size"],
        hidden_size=hidden,
        output_size=params["output_size"],
        learning_rate=lr
    )

    W = rng.standard_normal((hidden, hidden)).astype(np.float64)
    W = scaler(W, rho)
    model.W_hhMatrix(W)

    model.W_xh = (np.random.default_rng(seed+1).standard_normal((hidden, params["input_size"])) * 0.01)
    model.W_hy = (np.random.default_rng(seed+2).standard_normal((params["output_size"], hidden)) * 0.01)
    model.b_h = np.zeros((hidden, 1))
    model.b_y = np.zeros((params["output_size"], 1))
    model.h0 = np.zeros((hidden, 1))

    idxs = rng.choice(len(X_pool), size=min(M, len(X_pool)), replace=False)

    print(f"Initial spectral radius: {spectral_radius(model.W_hh):.6f}")

    history = []
    probe = []
    
    for idx in idxs:
        grads, _, _ = model.no_update(X_pool[idx], Y_pool[idx])
        probe.append(np.array(grads))

    probe_mean = np.mean(np.stack(probe), axis=0)
    history.append({"step": 0, 
                    "rho": spectral_radius(model.W_hh), 
                    "mean_grad_norm": float(probe_mean.mean())})

    for step in range(1, steps + 1):
        for idx in idxs:
            model.backward(X_pool[idx], Y_pool[idx])

        probe = []
        for idx in idxs:
            grads, _, _ = model.no_update(X_pool[idx], Y_pool[idx])
            probe.append(np.array(grads))

        probe_mean = np.mean(np.stack(probe), axis=0)
        cur_rho = spectral_radius(model.W_hh)

        print(f"Step {step}: spectral radius = {cur_rho:.6f}, mean_grad_norm = {probe_mean.mean():.6f}")

        history.append({"step": step, 
                        "rho": cur_rho, 
                        "mean_grad_norm": float(probe_mean.mean())})

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
        
        save_models_dir = out_dir / "models"
        save_models_dir.mkdir(parents=True, exist_ok=True)

        model_fname = save_models_dir / f"model_rho{rho}_seed_{seed}.npz"
        np.savez_compressed(model_fname, W_xh = np.array(model.W_xh, dtype=np.float64), 
    W_hh = np.array(model.W_hh, dtype=np.float64),
    W_hy = np.array(model.W_hy, dtype=np.float64),
    b_h  = np.array(model.b_h,  dtype=np.float64),
    b_y  = np.array(model.b_y,  dtype=np.float64),
    h0   = np.array(model.h0,   dtype=np.float64)
)
    print(f"[SAVE] model saved to {model_fname}")

    print(f"Results saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="synthetic")
    parser.add_argument("--seq-len", type=int, default=50)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--train-steps", type=int, default=5)
    parser.add_argument("--M", type=int, default=5)
    parser.add_argument("--rho", type=float, default=0.99)
    parser.add_argument("--train-lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="results")

    args = parser.parse_args()

    X_pool, Y_pool = load_dataset(
        args.data,
        seq_len=args.seq_len,
        n_seqs=args.M * 3,
        seed=args.seed
    )

    params = vars(args)
    params["input_size"] = 1
    params["output_size"] = 1
    params["tag"] = f"probe_{args.data}_rho{args.rho}"

    training(X_pool, Y_pool, params)


if __name__ == "__main__":
    main()