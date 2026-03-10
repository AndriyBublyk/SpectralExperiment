"""
Script for running the main experiment
"""



import argparse
import json
import time
import numpy as np
import shutil
import matplotlib.pyplot as plt
import scienceplots
import csv
from pathlib import Path
from datetime import datetime, timezone
from src.model import MyRnN, scaler
from src.data import load_dataset
from training.io import param_loaDer
from training.train import training as training_fn
plt.style.use('science')

try:
    from scipy.stats import pearsonr
except Exception:
    pearsonr = None
    
    

def direction(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def compute_r2(y, y_pred):
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    
    if ss_tot == 0:
        return 1.0
    return 1.0 - ss_res / ss_tot

def spectral_radius(W):
    return float(np.max(np.abs(np.linalg.eigvals(W))))

def run_experiment(args, dataset_name,
                        X_pool, Y_pool, res_dir):
    """
    Computes post and input grad norms for each rho and seed, then saves results
    """
    
    direction(res_dir)
    params = vars(args)
    
    with open(Path(res_dir) / "params.json", "w") as f:
        json.dump(params, f, indent=2)

    total_windows = len(X_pool)
    
    if total_windows == 0:
        raise RuntimeError("No windows in X_pool.")

    rng = np.random.default_rng(args.global_seed or 0)
    K = min(args.K, args.seq_len - 1)

    avg_grads_by_rho = {}
    avg_input_by_rho = {}
    slope_rows = []


    for rho in args.rho_values:
        print(f"[INFO] rho={rho}")
        seed_accum_post = []
        seed_accum_input = []

        for seed_i in range(args.n_seeds):
            seed = (args.global_seed or 0) + seed_i + int(1000 * rho)
            rng_seed = np.random.default_rng(seed)
    
            model = MyRnN(input_size=args.input_size, hidden_size=args.hidden_size, 
                          output_size=args.output_size, dtype=np.float64)
            
            loaded, info = param_loaDer(args.load_model, rho, seed, model,
                                        expected_pattern=f"model_rho{rho}_seed_{seed}.npz" if args.load_model else None)
            if loaded:
                print(f"[LOAD] loaded keys: {info.get('loaded_keys', [])} from {info.get('path')}")
            else:
                if info.get("reason"):
                 print(f"[LOAD] not loaded: {info.get('reason')} ({info.get('path', '')})")
                 
                 
            if not hasattr(model, "W_hh") or getattr(model, "W_hh") is None:
                
             W = rng_seed.standard_normal((args.hidden_size, args.hidden_size)).astype(np.float64)
             W = scaler(W, rho)
             model.W_hhMatrix(W)

            if not hasattr(model, "W_xh") or model.W_xh is None:
               model.W_xh = (np.random.default_rng(seed + 1).standard_normal((args.hidden_size, args.input_size)) * 0.01).astype(np.float64)
            if not hasattr(model, "W_hy") or model.W_hy is None:
                model.W_hy = (np.random.default_rng(seed + 2).standard_normal((args.output_size, args.hidden_size)) * 0.01).astype(np.float64)
            if not hasattr(model, "b_h") or model.b_h is None:
                model.b_h = np.zeros((args.hidden_size, 1), dtype=np.float64)
            if not hasattr(model, "b_y") or model.b_y is None:
                model.b_y = np.zeros((args.output_size, 1), dtype=np.float64)
            if not hasattr(model, "h0") or model.h0 is None:
                model.h0 = np.zeros((args.hidden_size, 1), dtype=np.float64)

            if args.M >= total_windows:
                idxs = np.arange(total_windows)
            else:
                idxs = rng.choice(total_windows, size=args.M, replace=False)

            window_grads_post = []
            window_grads_input = []
            
            for idx in idxs:
                x_seq = X_pool[idx]
                y_seq = Y_pool[idx]
                grad_post_norms, grad_input_norms, _ = model.no_update(x_seq, y_seq)
                window_grads_post.append(np.array(grad_post_norms[:K+1], dtype=np.float64))
                window_grads_input.append(np.array(grad_input_norms[:K+1], dtype=np.float64))
                
            seed_avg_post = np.mean(np.stack(window_grads_post, axis=0), axis=0)
            seed_avg_input = np.mean(np.stack(window_grads_input, axis=0), axis=0)
            seed_accum_post.append(seed_avg_post)
            seed_accum_input.append(seed_avg_input)

        accum_post = np.stack(seed_accum_post, axis=0) 
        accum_input = np.stack(seed_accum_input, axis=0)

        avg = np.mean(accum_post, axis=0)
        std = np.std(accum_post, axis=0)
        avg_grads_by_rho[float(rho)] = {"avg": avg.tolist(), "std": std.tolist()}

        avg_in = np.mean(accum_input, axis=0)
        std_in = np.std(accum_input, axis=0)
        avg_input_by_rho[float(rho)] = {"avg": avg_in.tolist(), "std": std_in.tolist()}

        eps = 1e-12
        logg = np.log(avg + eps)
        k_arr = np.arange(len(logg))
        b, a = np.polyfit(k_arr, logg, 1)
        pred = a + b * k_arr
        r2 = compute_r2(logg, pred)
        slope_rows.append({"rho": float(rho), "slope": float(b), 
                           "intercept": float(a), "r2": float(r2)})

        np.save(Path(res_dir) / f"accum_post_rho_{rho}.npy", accum_post)
        np.save(Path(res_dir) / f"accum_input_rho_{rho}.npy", accum_input)

    with open(Path(res_dir) / "avg_grads_by_rho.json", "w") as f:
        json.dump(avg_grads_by_rho, f, indent=2)
        
    with open(Path(res_dir) / "avg_input_by_rho.json", "w") as f:
        json.dump(avg_input_by_rho, f, indent=2)
        
    slope_csv = Path(res_dir) / "slope_table.csv"
    
    with open(slope_csv, "w", newline='') as csvfile:
        fieldnames = ["rho", "slope", "intercept", "r2"]
        
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for row in slope_rows:
            writer.writerow(row)

    Kplus = len(next(iter(avg_grads_by_rho.values()))["avg"])
    k_arr = np.arange(Kplus)
    k_rev = -k_arr            

    plt.figure(figsize=(8, 5))
    
    for rho, obj in avg_grads_by_rho.items():
        avg = np.array(obj["avg"])
        std = np.array(obj["std"])
        n = args.n_seeds
        se = std / np.sqrt(max(1, n))
        ci95 = 1.96 * se
        mean_log = np.log(avg + 1e-12)
        
        plt.plot(k_rev, mean_log, label=f"rho={rho}")
        plt.fill_between(k_rev, mean_log - ci95, mean_log + ci95, alpha=0.15)
    plt.xlabel("time (t − k)")
    plt.ylabel("log dL/dh_(t-k)")
    plt.title(f"Vanishing gradient on log scale — {dataset_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(res_dir) / "vanishing_grad_log_rev_ci.pdf", dpi=200)
    plt.savefig(Path(res_dir) / "vanishing_grad_log_rev_ci.svg", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    
    for rho, obj in avg_grads_by_rho.items():
        avg = np.array(obj["avg"])
        std = np.array(obj["std"])
        plt.plot(k_rev, avg, label=f"rho={rho}")
        plt.fill_between(k_rev, avg - std, avg + std, alpha=0.15)
        
    plt.xlabel("time (t − k)")
    plt.ylabel("mean dL/dh_(t-k)")
    plt.title(f"Vanishing gradient (linear) — {dataset_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(res_dir) / "vanishing_grad_linear_rev_ci.pdf", dpi=200)
    plt.savefig(Path(res_dir) / "vanishing_grad_linear_rev_ci.svg", dpi=200)
    plt.close()

    if args.do_saliency:
        plt.figure(figsize=(8, 5))
        for rho, obj in avg_input_by_rho.items():
            avg_in = np.array(obj["avg"])
            plt.plot(k_rev, avg_in / (np.max(avg_in) + 1e-12), label=f"rho={rho}")
        plt.xlabel("time (t − k)")
        plt.ylabel("normalized mean dL/dx_(t-k)")
        plt.title(f"Saliency (ERF) - normalized - {dataset_name}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(Path(res_dir) / "saliency_erf_norm.pdf", dpi=200)
        plt.savefig(Path(res_dir) / "saliency_erf_norm.svg", dpi=200)
        plt.close()

    rhos = np.array([r['rho'] for r in slope_rows])
    slopes = np.array([r['slope'] for r in slope_rows])
    plt.figure(figsize=(6, 4))
    plt.scatter(np.log(rhos + 1e-12), slopes)
    m, c = np.polyfit(np.log(rhos + 1e-12), slopes, 1)
    xs = np.linspace(np.log(rhos.min()) - 0.1, np.log(rhos.max()) + 0.1, 50)
    plt.plot(xs, m * xs + c, '--', label=f"trend m={m:.3f}")
    plt.xlabel("log(rho)")
    plt.ylabel("log grad versus k slope")
    plt.title(f"slope vs log(rho) ({dataset_name})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(res_dir) / "slope_vs_logrho.pdf", dpi=200)
    plt.savefig(Path(res_dir) / "slope_vs_logrho.svg", dpi=200)
    plt.close()

    try:
        if pearsonr is not None:
            r_val, p_val = pearsonr(np.log(rhos + 1e-12), slopes)
            with open(Path(res_dir) / "pearson.txt", "w") as f:
                f.write(f"pearson_r = {r_val}, p = {p_val}\n")
        else:
            r_val = np.corrcoef(np.log(rhos + 1e-12), slopes)[0, 1]
            with open(Path(res_dir) / "pearson.txt", "w") as f:
                f.write(f"pearson_r (np.corrcoef) = {r_val}\n")
    except Exception:
        pass

    print(f"[INFO] Core experiment finished for dataset {dataset_name}. Results sent to {res_dir}")
    return avg_grads_by_rho, avg_input_by_rho, slope_rows


def run_lookback(args, dataset_name, seq_values, res_dir_base):
    """
    Runs a training for each seed and compute validation last step MSE
    """
    
    print("[INFO] Running look back experiment")
    results = []
    for seq_len in seq_values:
        t0 = time.time()
        
        print(f"seq_len = {seq_len}")
        
        X_pool, Y_pool = load_dataset(dataset_name, data_path=args.data_path, 
                                      seq_len=seq_len, n_seqs=args.M * args.n_seeds, 
                                      input_size=args.input_size, seed=args.global_seed)
        total = len(X_pool)
        if total == 0:
            
            print("no windows, skipping")
            continue

        mse_per_seed = []
        
        for seed_i in range(args.n_seeds):
            seed = (args.global_seed or 0) + seed_i + 9999
            rng_seed = np.random.default_rng(seed)
            model = MyRnN(input_size=args.input_size, hidden_size=args.hidden_size, 
                          output_size=args.output_size, learning_rate=args.train_lr)
            W = rng_seed.standard_normal((args.hidden_size, args.hidden_size)).astype(np.float64)
            W = scaler(W, 0.99)
            model.W_hhMatrix(W)
            model.W_xh = (np.random.default_rng(seed + 1).standard_normal((args.hidden_size, args.input_size)) * 0.01).astype(np.float64)
            model.W_hy = (np.random.default_rng(seed + 2).standard_normal((args.output_size, args.hidden_size)) * 0.01).astype(np.float64)
            model.b_h = np.zeros((args.hidden_size, 1), dtype=np.float64)
            model.b_y = np.zeros((args.output_size, 1), dtype=np.float64)
            model.h0 = np.zeros((args.hidden_size, 1), dtype=np.float64)

            n_train = max(1, int(0.8 * total))
            train_idxs = np.arange(n_train)
            val_idxs = np.arange(n_train, total)

            for _ in range(args.train_steps):
                
                if len(train_idxs) == 0:
                    break
                rng_pick = np.random.default_rng(seed)
                pick = rng_pick.choice(train_idxs, size=min(args.train_batch, len(train_idxs)), replace=False)
                
                for idx in pick:
                    x_seq = X_pool[idx]
                    y_seq = Y_pool[idx]
                    model.backward(x_seq, y_seq)

            val_losses = []
            
            for idx in val_idxs:
                x_seq = X_pool[idx]
                y_seq = Y_pool[idx]
                _, y_out = model.forward(x_seq)
                loss = model.loss_last(y_out, y_seq)
                val_losses.append(loss)
            if len(val_losses) == 0:
                mse_per_seed.append(float('nan'))
            else:
                mse_per_seed.append(float(np.mean(val_losses)))

        mse_per_seed = np.array(mse_per_seed)
        mse_mean = np.nanmean(mse_per_seed)
        mse_std = np.nanstd(mse_per_seed)
        results.append({"seq_len": seq_len, "mse_mean": float(mse_mean), "mse_std": float(mse_std)})
        
        print(f"   seq_len={seq_len} | mse={mse_mean:.6f} ± {mse_std:.6f} | time {time.time()-t0:.1f}s")

    out_file = Path(res_dir_base) / "lookback_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    xs = [r["seq_len"] for r in results]
    ys = [r["mse_mean"] for r in results]
    ys_err = [r["mse_std"] for r in results]
    plt.figure(figsize=(7,4))
    plt.errorbar(xs, ys, yerr=ys_err, marker='o', capsize=4)
    plt.xlabel("Lookback window (seq_len)")
    plt.ylabel("Validation MSE (last step)")
    plt.title(f"Lookback vs Error ({dataset_name})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(res_dir_base) / "lookback_vs_error.pdf", dpi=200)
    plt.savefig(Path(res_dir_base) / "lookback_vs_error.svg", dpi=200)
    plt.close()
    
    print(f"[INFO] Look back analysis saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="synthetic", help="synthetic | ecl | m4 | ett")
    parser.add_argument("--data-path", type=str, default=None, help="path for ecl/m4/ett")
    parser.add_argument("--seq-len", type=int, default=50)
    parser.add_argument("--input-size", type=int, default=1)
    parser.add_argument("--output-size", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--rho-values", nargs="+", type=float, default=[0.5, 0.9, 0.99, 1.0, 1.05])
    parser.add_argument("--n-seeds", type=int, default=8)
    parser.add_argument("--M", type=int, default=5, help="windows per seed")
    parser.add_argument("--K", type=int, default=40, help="max k to analyze")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="mode for debugging small sizes")
    parser.add_argument("--do-lookback", action="store_true", help="run look-back window vs error")
    parser.add_argument("--lookback-values", nargs="+", type=int, default=[10,25,50,100,200])
    parser.add_argument("--train-steps", type=int, default=5, help="training steps used in lookback per seed")
    parser.add_argument("--train-batch", type=int, default=4, help="per-step number of windows to update")
    parser.add_argument("--train-lr", type=float, default=1e-2)
    parser.add_argument("--do-saliency", action="store_true", help="compute saliency ERF plots")
    parser.add_argument("--load-model", type=str, default=None, help="path to .npz trained model to load")
    parser.add_argument("--do-train", action="store_true", help="train models before experiment")
    args = parser.parse_args()

    if args.quick:
        args.n_seeds = 3
        args.M = 3
        args.hidden_size = 12
        args.seq_len = 20
        args.rho_values = [0.5, 0.99, 1.05]
        args.K = min(10, args.seq_len - 1)
        args.train_steps = 2
        args.train_batch = 2

    args.rho_values = list(args.rho_values)
    
    dataset = args.dataset.lower()
    tstamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    res_dir = Path(args.output_dir) / f"{dataset}_{tstamp}"
    direction(res_dir)

    print(f"[MAIN] dataset={dataset} seq_len={args.seq_len} hidden={args.hidden_size} seeds={args.n_seeds} M={args.M}")
    
    X_pool, Y_pool = load_dataset(dataset, data_path=args.data_path, seq_len=args.seq_len, 
                                  n_seqs=args.M * args.n_seeds, input_size=args.input_size, seed=args.global_seed)
    
    if args.do_train:
        print("[MAIN] Training models before running experiment")

        train_root = Path(args.output_dir) / "training_temp"
        train_root.mkdir(parents=True, exist_ok=True)

        for rho in args.rho_values:
            for seed_i in range(args.n_seeds):

                seed = (args.global_seed or 0) + seed_i + int(1000 * rho)

                params = {
                    "output_dir": str(train_root),
                    "tag": f"rho{rho}_seed{seed}",
                    "hidden_size": args.hidden_size,
                    "train_lr": args.train_lr,
                    "rho": rho,
                    "train_steps": args.train_steps,
                    "M": args.M,
                    "seed": seed,
                    "input_size": args.input_size,
                    "output_size": args.output_size
                }

                print(f"[TRAIN] rho={rho} seed={seed}")

                training_fn(X_pool, Y_pool, params)

        flat_dir = Path(args.output_dir) / "trained_models"
        flat_dir.mkdir(parents=True, exist_ok=True)

        for f in train_root.rglob("model_rho*_seed_*.npz"):
            shutil.copy(f, flat_dir / f.name)

        args.load_model = str(flat_dir)

        print(f"[MAIN] Models saved to {flat_dir}")

    avg_grads_by_rho, avg_input_by_rho, slope_rows = run_experiment(args, dataset, X_pool, Y_pool, res_dir)

    if args.do_lookback:
        run_lookback(args, dataset, args.lookback_values, res_dir)

    if args.do_saliency and dataset in ("ett", "etth1", "ettm1"):
        
        print("[MAIN] Running saliency (ERF) pass for ETT")
        big_X, big_Y = load_dataset('ett', data_path=args.data_path, seq_len=args.seq_len, 
                                    n_seqs=args.M * args.n_seeds * 2, input_size=args.input_size, seed=(args.global_seed or 0)+42)
    
        run_experiment(args, 'ett', big_X, big_Y, res_dir / "ett_saliency")