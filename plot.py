"""
plot.py - turn the 6 training logs into graphs and a results table (for Q15 / Q16).

Reads   logs/<opt>_lr<lr>.csv   (written by main.py, one per run)
Writes  figures/test_acc_all.png        test accuracy vs epoch, all runs
        figures/train_loss_all.png      training loss vs epoch, all runs (log scale)
        figures/test_acc_by_lr.png      test accuracy, one panel per learning rate
        figures/train_vs_test_best.png  train vs test accuracy of the best run (overfitting check)
        figures/results.csv             one summary row per run

Usage:
    python plot.py                    # after the runs (or while they run: plots what exists)
    python plot.py --make_fake        # test this script with fake logs in logs_fake/
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")                 # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OPT_LABEL = {"sgd": "SGD", "sgdm": "SGD + momentum", "adam": "Adam"}
OPT_COLOR = {"sgd": "#4C72B0", "sgdm": "#DD8452", "adam": "#55A868"}
LR_STYLE = {1e-3: "-", 1e-5: "--"}


def load_runs(log_dir):
    """Return a list of (opt, lr, DataFrame) for every logs/<opt>_lr<lr>.csv."""
    runs = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*.csv"))):
        name = os.path.splitext(os.path.basename(path))[0]
        match = re.fullmatch(r"(sgd|sgdm|adam)_lr([0-9.e+-]+)", name)
        if not match:                       # skips *_dummy.csv and anything else
            continue
        df = pd.read_csv(path)
        if len(df):
            runs.append((match.group(1), float(match.group(2)), df))
    order = {"sgd": 0, "sgdm": 1, "adam": 2}
    runs.sort(key=lambda r: (-r[1], order[r[0]]))
    return runs


def label(opt, lr):
    return f"{OPT_LABEL[opt]}, lr={lr:g}"


def plot_all(runs, column, ylabel, title, path, log_y=False):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for opt, lr, df in runs:
        ax.plot(df["epoch"], df[column], LR_STYLE.get(lr, "-"),
                color=OPT_COLOR[opt], linewidth=1.8, label=label(opt, lr))
    if log_y:
        ax.set_yscale("log")
    ax.set(xlabel="Epoch", ylabel=ylabel, title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_by_lr(runs, path):
    lrs = sorted({lr for _, lr, _ in runs}, reverse=True)
    fig, axes = plt.subplots(1, len(lrs), figsize=(6.5 * len(lrs), 5), sharey=True, squeeze=False)
    for ax, lr in zip(axes[0], lrs):
        for opt, run_lr, df in runs:
            if run_lr == lr:
                ax.plot(df["epoch"], df["test_acc"], color=OPT_COLOR[opt], linewidth=1.8,
                        label=OPT_LABEL[opt])
        ax.set(title=f"Learning rate {lr:g}", xlabel="Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0][0].set_ylabel("Test accuracy (%)")
    fig.suptitle("Test accuracy by optimizer, for each learning rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_best_train_vs_test(runs, path):
    opt, lr, df = max(runs, key=lambda r: r[2]["test_acc"].max())
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(df["epoch"], df["train_acc"], color=OPT_COLOR[opt], linewidth=1.8, label="Train accuracy")
    ax.plot(df["epoch"], df["test_acc"], "--", color="black", linewidth=1.8, label="Test accuracy")
    ax.fill_between(df["epoch"], df["test_acc"], df["train_acc"], alpha=0.12, color=OPT_COLOR[opt],
                    label="Generalisation gap")
    ax.set(xlabel="Epoch", ylabel="Accuracy (%)",
           title=f"Best run ({label(opt, lr)}): train vs test accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def results_table(runs, path):
    rows = []
    for opt, lr, df in runs:
        best = df.loc[df["test_acc"].idxmax()]
        last = df.iloc[-1]
        rows.append({
            "optimizer": OPT_LABEL[opt],
            "lr": f"{lr:g}",
            "epochs_done": int(last["epoch"]),
            "best_test_acc": round(float(best["test_acc"]), 2),
            "best_epoch": int(best["epoch"]),
            "final_test_acc": round(float(last["test_acc"]), 2),
            "final_train_acc": round(float(last["train_acc"]), 2),
            "final_train_loss": round(float(last["train_loss"]), 4),
            "final_test_loss": round(float(last["test_loss"]), 4),
            "gap_train_minus_test": round(float(last["train_acc"] - last["test_acc"]), 2),
            "avg_epoch_time_sec": round(float(df["epoch_time_sec"].mean()), 1),
        })
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


def make_fake_logs(log_dir, epochs=150):
    """Plausible-looking curves, only for testing this script. Never use them in the report."""
    os.makedirs(log_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    speed = {("adam", 1e-3): 12, ("sgdm", 1e-3): 25, ("sgd", 1e-3): 90,
             ("adam", 1e-5): 150, ("sgdm", 1e-5): 400, ("sgd", 1e-5): 4000}
    top = {("adam", 1e-3): 85, ("sgdm", 1e-3): 82, ("sgd", 1e-3): 70,
           ("adam", 1e-5): 62, ("sgdm", 1e-5): 45, ("sgd", 1e-5): 25}
    e = np.arange(1, epochs + 1)
    for (opt, lr), s in speed.items():
        test = 10 + (top[(opt, lr)] - 10) * (1 - np.exp(-e / s)) + rng.normal(0, 0.6, epochs)
        train = test + np.linspace(0, 12 if lr == 1e-3 else 2, epochs)
        loss = 2.3 * np.exp(-e / (s * 0.8)) + 0.05
        pd.DataFrame({"epoch": e, "train_loss": loss, "train_acc": train.clip(0, 100),
                      "test_loss": loss + 0.1, "test_acc": test.clip(0, 100),
                      "epoch_time_sec": rng.normal(30, 1, epochs)}).to_csv(
            os.path.join(log_dir, f"{opt}_lr{lr:g}.csv"), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--out_dir", default="figures")
    p.add_argument("--make_fake", action="store_true", help="test with fake logs in logs_fake/")
    args = p.parse_args()

    if args.make_fake:
        args.log_dir, args.out_dir = "logs_fake", "figures_fake"
        make_fake_logs(args.log_dir)

    runs = load_runs(args.log_dir)
    if not runs:
        raise SystemExit(f"No run logs found in {args.log_dir}/")
    os.makedirs(args.out_dir, exist_ok=True)

    plot_all(runs, "test_acc", "Test accuracy (%)", "Test accuracy vs epoch",
             os.path.join(args.out_dir, "test_acc_all.png"))
    plot_all(runs, "train_loss", "Training loss (log scale)", "Training loss vs epoch",
             os.path.join(args.out_dir, "train_loss_all.png"), log_y=True)
    plot_by_lr(runs, os.path.join(args.out_dir, "test_acc_by_lr.png"))
    plot_best_train_vs_test(runs, os.path.join(args.out_dir, "train_vs_test_best.png"))
    table = results_table(runs, os.path.join(args.out_dir, "results.csv"))

    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print(f"\nSaved 4 graphs and results.csv to {args.out_dir}/")


if __name__ == "__main__":
    main()
