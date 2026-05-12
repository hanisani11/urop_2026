"""
Train MVSF-AB model.
Includes:
- 10-fold CV / holdout training
- W&B logging
- log file output
- best checkpoint saving
- prediction CSV saving
- scatter plot saving
"""

from __future__ import annotations

import os
import sys
import argparse
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from scipy.stats import pearsonr as scipy_pearsonr

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import dataloader
from multiprocessing.reduction import ForkingPickler
from torcheval.metrics.functional import r2_score

import matplotlib.pyplot as plt

from src.models.mvsf import ModelAffinity
from src.utils import *

try:
    import wandb
except ImportError:
    wandb = None


MIN_DG = 5.0400
MAX_DG = 16.05654


default_collate_func = dataloader.default_collate


def default_collate_override(batch):
    dataloader._use_shared_memory = False
    return default_collate_func(batch)


setattr(dataloader, "default_collate", default_collate_override)

for t in torch._storage_classes:
    if sys.version_info[0] == 2:
        if t in ForkingPickler.dispatch:
            del ForkingPickler.dispatch[t]
    else:
        if t in ForkingPickler._extra_reducers:
            del ForkingPickler._extra_reducers[t]


def add_args(parser):
    data_grp = parser.add_argument_group("Data")
    model_grp = parser.add_argument_group("Model")
    train_grp = parser.add_argument_group("Training")
    misc_grp = parser.add_argument_group("Output and Device")
    wandb_grp = parser.add_argument_group("Weights & Biases")

    data_grp.add_argument("--train", default="datasets/pairs_sabdab.csv")
    data_grp.add_argument("--test", default="datasets/pairs_benchmark.csv")
    data_grp.add_argument("--seq-path", default="datasets/seq_natural.fasta")
    data_grp.add_argument("--feature-path", default="datasets/seq_natural_embedding.csv")
    data_grp.add_argument("--aaindex-path", default="datasets/aaindex_pca.csv")

    model_grp.add_argument("--weight-module1", type=float, default=0.5)
    model_grp.add_argument("--weight-module2", type=float, default=0.5)

    train_grp.add_argument("--num-epochs", type=int, default=30)
    train_grp.add_argument("--batch-size", type=int, default=16)
    train_grp.add_argument("--weight-decay", type=float, default=1e-4)
    train_grp.add_argument("--lr", type=float, default=1e-4)
    train_grp.add_argument("--kfolds", type=int, default=10)
    train_grp.add_argument("--cross-validate", action="store_true")
    train_grp.add_argument("--no-cross-validate", dest="cross_validate", action="store_false")
    parser.set_defaults(cross_validate=True)

    misc_grp.add_argument("-o", "--outfile", default=None)
    misc_grp.add_argument("--save-prefix", default="checkpoints/mvsf")
    misc_grp.add_argument("--output-dir", default="outputs")
    misc_grp.add_argument("-d", "--device", type=int, required=True)
    misc_grp.add_argument("--checkpoint", default=None)
    misc_grp.add_argument("--seed", type=int, default=42)

    wandb_grp.add_argument("--use-wandb", action="store_true")
    wandb_grp.add_argument("--wandb-project", default="MVSF-AB")
    wandb_grp.add_argument("--wandb-entity", default=None)
    wandb_grp.add_argument("--wandb-run-name", default=None)
    wandb_grp.add_argument(
        "--wandb-mode",
        default="online",
        choices=["online", "offline", "disabled"],
    )

    return parser


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_y(y):
    return (y - MIN_DG) / (MAX_DG - MIN_DG)


def denormalize_y(y_norm):
    return y_norm * (MAX_DG - MIN_DG) + MIN_DG


def get_save_path(save_prefix: Optional[str], cross_validate: bool, fold: Optional[int] = None):
    if save_prefix is None:
        return None

    save_dir = save_prefix

    if os.path.splitext(save_prefix)[1] != "":
        save_dir = os.path.dirname(save_prefix) or "."
    elif os.path.basename(save_prefix).startswith(("mvsf", "model")):
        save_dir = os.path.dirname(save_prefix) or "."

    os.makedirs(save_dir, exist_ok=True)

    if cross_validate:
        filename = f"best_fold{fold}.pth"
    else:
        filename = "best.pth"

    return os.path.join(save_dir, filename)


def maybe_init_wandb(args):
    if not args.use_wandb:
        return None

    if wandb is None:
        raise ImportError("wandb is not installed. Run: pip install wandb")

    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        mode=args.wandb_mode,
        config=vars(args),
    )


def maybe_load_checkpoint(model, optimizer, checkpoint_path, use_cuda, output):
    if not checkpoint_path:
        return 0

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    map_location = None if use_cuda else "cpu"
    ckpt = torch.load(checkpoint_path, map_location=map_location)

    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    start_epoch = ckpt.get("epoch", 0)
    log(f"Loaded checkpoint from {checkpoint_path} epoch={start_epoch}", file=output, print_also=True)

    return start_epoch


def predict_affinity(model, Lchain, Hchain, antigen, embedding_tensor, aaindex_feature, use_cuda):
    lchain_embeddings = []
    hchain_embeddings = []
    ag_embeddings = []

    lchain_aaindex = []
    hchain_aaindex = []
    ag_aaindex = []

    for i in range(len(Hchain)):
        lchain_embeddings.append(embedding_tensor[Lchain[i]])
        hchain_embeddings.append(embedding_tensor[Hchain[i]])
        ag_embeddings.append(embedding_tensor[antigen[i]])

        lchain_aaindex.append(aaindex_feature[Lchain[i]])
        hchain_aaindex.append(aaindex_feature[Hchain[i]])
        ag_aaindex.append(aaindex_feature[antigen[i]])

    lchain_embeddings = torch.stack(lchain_embeddings, 0)
    hchain_embeddings = torch.stack(hchain_embeddings, 0)
    ag_embeddings = torch.stack(ag_embeddings, 0)

    lchain_aaindex = torch.stack(lchain_aaindex, 0)
    hchain_aaindex = torch.stack(hchain_aaindex, 0)
    ag_aaindex = torch.stack(ag_aaindex, 0)

    if use_cuda:
        lchain_embeddings = lchain_embeddings.cuda()
        hchain_embeddings = hchain_embeddings.cuda()
        ag_embeddings = ag_embeddings.cuda()

        lchain_aaindex = lchain_aaindex.cuda()
        hchain_aaindex = hchain_aaindex.cuda()
        ag_aaindex = ag_aaindex.cuda()

    return model.predict(
        lchain_aaindex,
        hchain_aaindex,
        ag_aaindex,
        lchain_embeddings,
        hchain_embeddings,
        ag_embeddings,
    )


def save_predictions_and_plot(
    y_true,
    y_pred,
    fold,
    epoch,
    save_dir="outputs",
    prefix="best",
):
    os.makedirs(save_dir, exist_ok=True)

    y_true_np = y_true.detach().cpu().numpy()
    y_pred_np = y_pred.detach().cpu().numpy()

    rmse = float(np.sqrt(np.mean((y_true_np - y_pred_np) ** 2)))
    mae = float(np.mean(np.abs(y_true_np - y_pred_np)))

    if len(y_true_np) >= 2:
        r, p_value = scipy_pearsonr(y_true_np, y_pred_np)
        r = float(r)
        p_value = float(p_value)
    else:
        r = float("nan")
        p_value = float("nan")

    df = pd.DataFrame(
        {
            "true_minus_delta_g": y_true_np,
            "pred_minus_delta_g": y_pred_np,
            "error": y_pred_np - y_true_np,
        }
    )

    csv_path = os.path.join(save_dir, f"{prefix}_fold_{fold}_epoch_{epoch}_predictions.csv")
    fig_path = os.path.join(save_dir, f"{prefix}_fold_{fold}_epoch_{epoch}_scatter.png")

    df.to_csv(csv_path, index=False)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true_np, y_pred_np, alpha=0.7)

    min_v = min(y_true_np.min(), y_pred_np.min())
    max_v = max(y_true_np.max(), y_pred_np.max())

    plt.plot([min_v, max_v], [min_v, max_v], linestyle="--")
    plt.xlabel("True -ΔG")
    plt.ylabel("Predicted -ΔG")
    plt.title(f"Fold {fold} Epoch {epoch} | RMSE={rmse:.3f}, R={r:.3f}")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close()

    return {
        "rmse": rmse,
        "mae": mae,
        "pearson_r": r,
        "pearson_p": p_value,
        "csv_path": csv_path,
        "fig_path": fig_path,
    }


def model_eval(model, test_iterator, embedding_tensors, aaindex_feature, use_cuda):
    model.eval()

    p_hat_all = []
    y_raw_all = []
    y_norm_all = []

    with torch.no_grad():
        for lchain, hchain, antigen, y_raw in test_iterator:
            y_raw = y_raw.float()
            y_norm = normalize_y(y_raw)

            ph = predict_affinity(
                model,
                lchain,
                hchain,
                antigen,
                embedding_tensors,
                aaindex_feature,
                use_cuda,
            ).float().view(-1)

            p_hat_all.append(ph)
            y_raw_all.append(y_raw)
            y_norm_all.append(y_norm)

    p_hat = torch.cat(p_hat_all, 0).float().view(-1)
    y_raw = torch.cat(y_raw_all, 0).float().view(-1)
    y_norm = torch.cat(y_norm_all, 0).float().view(-1)

    if use_cuda:
        y_raw = y_raw.cuda()
        y_norm = y_norm.cuda()
        p_hat = p_hat.cuda()

    criterion = nn.L1Loss()
    loss = criterion(p_hat, y_norm)

    p_hat_denorm = denormalize_y(p_hat)

    rmse = torch.sqrt(torch.mean((y_raw - p_hat_denorm) ** 2)).item()
    mae = torch.mean(torch.abs(y_raw - p_hat_denorm)).item()
    r_2 = r2_score(p_hat_denorm, y_raw).item()

    if len(y_raw) >= 2:
        p = scipy_pearsonr(
            y_raw.detach().cpu().numpy(),
            p_hat_denorm.detach().cpu().numpy(),
        )[0]
        p = float(p)
    else:
        p = float("nan")

    return loss.item(), rmse, mae, r_2, p, y_raw, p_hat_denorm


def train_one_epoch(model, train_iterator, embeddings, aaindex_feature, optimizer, use_cuda):
    model.train()

    criterion = nn.L1Loss()

    n = 0
    loss_accum = 0.0
    mse_accum = 0.0
    mae_accum = 0.0

    for lchain, hchain, antigen, y_norm in train_iterator:
        optimizer.zero_grad()

        phat = predict_affinity(
            model,
            lchain,
            hchain,
            antigen,
            embeddings,
            aaindex_feature,
            use_cuda=use_cuda,
        ).float().view(-1)

        y_norm = y_norm.float()

        if use_cuda:
            y_norm = y_norm.cuda()

        loss = criterion(phat, y_norm)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            phat_cpu = phat.detach().cpu()
            y_cpu = y_norm.detach().cpu()

            mse = torch.mean((y_cpu - phat_cpu) ** 2).item()
            mae = torch.mean(torch.abs(y_cpu - phat_cpu)).item()

        b = len(y_norm)
        n += b

        loss_accum += b * (loss.item() - loss_accum) / n
        mse_accum += b * (mse - mse_accum) / n
        mae_accum += b * (mae - mae_accum) / n

    return {
        "loss": loss_accum,
        "mse": mse_accum,
        "mae": mae_accum,
    }


def run_fold(args, output, fold, train_df_fold, test_df_fold, wandb_run=None):
    batch_size = args.batch_size
    use_cuda = (args.device > -1) and torch.cuda.is_available()

    train_df_fold = train_df_fold.reset_index(drop=True)
    test_df_fold = test_df_fold.reset_index(drop=True)

    train_df_fold.columns = ["light", "heavy", "antigen", "delta_g"]
    test_df_fold.columns = ["light", "heavy", "antigen", "delta_g"]

    train_l = train_df_fold["light"]
    train_h = train_df_fold["heavy"]
    train_ag = train_df_fold["antigen"]

    test_l = test_df_fold["light"]
    test_h = test_df_fold["heavy"]
    test_ag = test_df_fold["antigen"]

    train_y_raw = -torch.from_numpy(train_df_fold["delta_g"].values).float()
    test_y_raw = -torch.from_numpy(test_df_fold["delta_g"].values).float()

    train_y_norm = normalize_y(train_y_raw)

    train_dataset = PairedDataset(train_l, train_h, train_ag, train_y_norm)
    test_dataset = PairedDataset(test_l, test_h, test_ag, test_y_raw)

    train_iterator = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=collate_paired_sequences,
        shuffle=True,
        pin_memory=False,
        drop_last=False,
    )

    test_iterator = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        collate_fn=collate_paired_sequences,
        shuffle=False,
        pin_memory=False,
        drop_last=False,
    )

    log(f"Loaded {len(train_l)} training pairs", file=output)
    log(f"Loaded {len(test_l)} validation pairs", file=output)

    all_proteins = (
        set(train_l)
        .union(train_h)
        .union(train_ag)
        .union(test_l)
        .union(test_h)
        .union(test_ag)
    )

    embeddings = embed_dict(args.seq_path, args.feature_path)
    log("Embedded successfully...", file=output)

    aaindex_feature = seq_aaindex_dict(
        all_proteins,
        args.seq_path,
        aaindex_path=args.aaindex_path,
        max_len=256,
        feature_dim=20,
    )

    model = ModelAffinity(
        batch_size,
        use_cuda,
        weight_module1=args.weight_module1,
        weight_module2=args.weight_module2,
    )

    if use_cuda:
        model.cuda()

    params = [p for p in model.parameters() if p.requires_grad]

    base_optimizer = optim.SGD if args.cross_validate else optim.Adam
    optimizer = SAM(
        params,
        base_optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    start_epoch = maybe_load_checkpoint(
        model,
        optimizer,
        args.checkpoint,
        use_cuda,
        output,
    )

    best_rmse = float("inf")
    best_epoch = -1
    best_pearson = float("nan")

    save_path = get_save_path(args.save_prefix, args.cross_validate, fold)

    log(f'Using save path "{save_path}"', file=output)
    log(f"Training with SAM: lr={args.lr}", file=output)
    log(f"\tnum_epochs: {args.num_epochs}", file=output)
    log(f"\tbatch_size: {args.batch_size}", file=output)
    log(f"\tmodule 1 weight: {args.weight_module1}", file=output)
    log(f"\tmodule 2 weight: {args.weight_module2}", file=output)
    log(f"\tMIN_DG={MIN_DG}, MAX_DG={MAX_DG}", file=output)
    output.flush()

    epoch_report_fmt = (
        "Finished Epoch {}/{} | "
        "train_loss={:.6f} train_mse={:.6f} train_mae={:.6f} | "
        "val_loss={:.6f} val_rmse={:.6f} val_mae={:.6f} "
        "val_r2={:.6f} val_p={:.6f}"
    )

    for epoch in range(start_epoch, args.num_epochs):
        if epoch == 10:
            optimizer.param_groups[0]["lr"] = optimizer.param_groups[0]["lr"] / 10.0

        current_lr = optimizer.param_groups[0]["lr"]

        log(
            f"Fold {fold} | Epoch {epoch + 1} | lr={current_lr}",
            file=output,
            print_also=True,
        )

        train_metrics = train_one_epoch(
            model=model,
            train_iterator=train_iterator,
            embeddings=embeddings,
            aaindex_feature=aaindex_feature,
            optimizer=optimizer,
            use_cuda=use_cuda,
        )

        val_loss, val_rmse, val_mae, val_r2, val_p, y_true, y_pred = model_eval(
            model=model,
            test_iterator=test_iterator,
            embedding_tensors=embeddings,
            aaindex_feature=aaindex_feature,
            use_cuda=use_cuda,
        )

        log(
            epoch_report_fmt.format(
                epoch + 1,
                args.num_epochs,
                train_metrics["loss"],
                train_metrics["mse"],
                train_metrics["mae"],
                val_loss,
                val_rmse,
                val_mae,
                val_r2,
                val_p,
            ),
            file=output,
        )
        output.flush()

        if wandb_run is not None:
            log_data = {
                "epoch": epoch + 1,
                "lr": current_lr,
                "train/loss": train_metrics["loss"],
                "train/mse": train_metrics["mse"],
                "train/mae": train_metrics["mae"],
                "val/loss": val_loss,
                "val/rmse": val_rmse,
                "val/mae": val_mae,
                "val/r2": val_r2,
                "val/pearson": val_p,
            }

            if args.cross_validate:
                wandb.log({f"fold_{fold}/{k}": v for k, v in log_data.items()})
                wandb.log({"fold": fold, "epoch": epoch + 1})
            else:
                wandb.log(log_data)

        if save_path is not None and val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch + 1
            best_pearson = val_p

            plot_info = save_predictions_and_plot(
                y_true=y_true,
                y_pred=y_pred,
                fold=fold,
                epoch=epoch + 1,
                save_dir=args.output_dir,
                prefix="best",
            )

            log(
                f"New best RMSE: {best_rmse:.6f}, R={best_pearson:.6f}. "
                f"Saving checkpoint to {save_path}",
                file=output,
                print_also=True,
            )
            log(
                f"Saved predictions to {plot_info['csv_path']}",
                file=output,
                print_also=True,
            )
            log(
                f"Saved scatter plot to {plot_info['fig_path']}",
                file=output,
                print_also=True,
            )

            torch.save(
                {
                    "epoch": epoch + 1,
                    "fold": fold,
                    "best_epoch": best_epoch,
                    "best_rmse": best_rmse,
                    "best_pearson": best_pearson,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                    "min_dg": MIN_DG,
                    "max_dg": MAX_DG,
                },
                save_path,
            )

            if wandb_run is not None:
                wandb.log(
                    {
                        f"fold_{fold}/best_rmse_so_far": best_rmse,
                        f"fold_{fold}/best_pearson_so_far": best_pearson,
                    }
                )

                if os.path.exists(plot_info["fig_path"]):
                    wandb.log(
                        {
                            f"fold_{fold}/best_scatter": wandb.Image(plot_info["fig_path"])
                        }
                    )

    summary = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_rmse": best_rmse,
        "best_pearson": best_pearson,
    }

    if wandb_run is not None:
        wandb.log(
            {
                f"fold_{fold}/best_epoch": best_epoch,
                f"fold_{fold}/best_rmse": best_rmse,
                f"fold_{fold}/best_pearson": best_pearson,
            }
        )

    return summary


def train_model(args, output, wandb_run=None):
    train_df = pd.read_csv(args.train)

    if args.cross_validate:
        kfold = KFold(
            n_splits=args.kfolds,
            shuffle=True,
            random_state=args.seed,
        )

        fold_summaries = []

        for fold, (train_ids, test_ids) in enumerate(kfold.split(train_df)):
            log(
                f"******************************** FOLD {fold} ******************************",
                file=output,
                print_also=True,
            )

            train_df_fold = train_df.iloc[train_ids]
            test_df_fold = train_df.iloc[test_ids]

            summary = run_fold(
                args=args,
                output=output,
                fold=fold,
                train_df_fold=train_df_fold,
                test_df_fold=test_df_fold,
                wandb_run=wandb_run,
            )

            fold_summaries.append(summary)

        best_rmses = [x["best_rmse"] for x in fold_summaries]
        best_pearsons = [x["best_pearson"] for x in fold_summaries]

        mean_best_rmse = float(np.mean(best_rmses))
        std_best_rmse = float(np.std(best_rmses))

        mean_best_pearson = float(np.nanmean(best_pearsons))
        std_best_pearson = float(np.nanstd(best_pearsons))

        summary_df = pd.DataFrame(fold_summaries)
        os.makedirs(args.output_dir, exist_ok=True)
        summary_csv = os.path.join(args.output_dir, "cv_summary.csv")
        summary_df.to_csv(summary_csv, index=False)

        log(
            f"Cross-validation finished. Mean best RMSE across folds: {mean_best_rmse:.6f}",
            file=output,
            print_also=True,
        )
        log(
            f"Cross-validation finished. Std best RMSE across folds: {std_best_rmse:.6f}",
            file=output,
            print_also=True,
        )
        log(
            f"Cross-validation finished. Mean best Pearson R across folds: {mean_best_pearson:.6f}",
            file=output,
            print_also=True,
        )
        log(
            f"Cross-validation finished. Std best Pearson R across folds: {std_best_pearson:.6f}",
            file=output,
            print_also=True,
        )
        log(
            f"Saved CV summary to {summary_csv}",
            file=output,
            print_also=True,
        )

        if wandb_run is not None:
            wandb.summary["cv_mean_best_rmse"] = mean_best_rmse
            wandb.summary["cv_std_best_rmse"] = std_best_rmse
            wandb.summary["cv_mean_best_pearson"] = mean_best_pearson
            wandb.summary["cv_std_best_pearson"] = std_best_pearson

    else:
        test_df = pd.read_csv(args.test)

        summary = run_fold(
            args=args,
            output=output,
            fold=0,
            train_df_fold=train_df,
            test_df_fold=test_df,
            wandb_run=wandb_run,
        )

        log(
            f"Training finished. Best epoch={summary['best_epoch']}, "
            f"best RMSE={summary['best_rmse']:.6f}, "
            f"best R={summary['best_pearson']:.6f}",
            file=output,
            print_also=True,
        )


def main(args):
    if args.seed is not None:
        set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.outfile is None:
        output = sys.stdout
    else:
        os.makedirs(os.path.dirname(args.outfile) or ".", exist_ok=True)
        output = open(args.outfile, "w")

    log(f'Called as: {" ".join(sys.argv)}', file=output, print_also=True)

    use_cuda = (args.device > -1) and torch.cuda.is_available()

    if use_cuda:
        torch.cuda.set_device(args.device)
        log(
            f"Using CUDA device {args.device} - {torch.cuda.get_device_name(args.device)}",
            file=output,
            print_also=True,
        )
    else:
        log("Using CPU", file=output, print_also=True)

    wandb_run = maybe_init_wandb(args)

    try:
        train_model(args, output, wandb_run)
    finally:
        if wandb_run is not None:
            wandb.finish()

        if output is not sys.stdout:
            output.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    main(parser.parse_args())