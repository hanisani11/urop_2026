"""
Train a new model.
"""
from __future__ import annotations

import os
import sys
import time
import argparse
from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import KFold

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import dataloader
from multiprocessing.reduction import ForkingPickler
from torcheval.metrics.functional import r2_score

from src.models.mvsf import ModelAffinity
from src.utils import *

try:
    import wandb
except ImportError:
    wandb = None


# ---------------------------------------------------------------------
# Fix multiprocessing Tensor serialization issue
# ---------------------------------------------------------------------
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


class TrainArguments(NamedTuple):
    cmd: str
    device: int
    train: str
    test: str
    no_augment: bool
    augment_weight: float
    weight_module1: float
    weight_module2: float
    num_epochs: int
    batch_size: int
    weight_decay: float
    lr: float
    kfolds: int
    outfile: Optional[str]
    save_prefix: Optional[str]
    checkpoint: Optional[str]
    seed: Optional[int]
    func: Callable[["TrainArguments"], None]


def add_args(parser):
    data_grp = parser.add_argument_group("Data")
    contact_grp = parser.add_argument_group("Contact Module")
    train_grp = parser.add_argument_group("Training")
    misc_grp = parser.add_argument_group("Output and Device")
    wandb_grp = parser.add_argument_group("Weights & Biases")

    # Data
    data_grp.add_argument("--train", default="datasets/pairs_sabdab.csv", help="list of training pairs")
    data_grp.add_argument("--test", default="datasets/pairs_benchmark.csv", help="list of validation/testing pairs")
    data_grp.add_argument("--seq-path", default="datasets/seq_natural.fasta")
    data_grp.add_argument("--feature-path", default="datasets/seq_natural_embedding.csv")
    data_grp.add_argument("--aaindex-path", default="datasets/aaindex_pca.csv")
    data_grp.add_argument(
        "--no-augment",
        default=True,
        help="data is automatically augmented by adding (B A) for all pairs (A B). Set this flag to not augment data",
    )
    data_grp.add_argument("--augment-weight", type=float, default=0.5, help="weight of augment data")

    # Model
    contact_grp.add_argument("--weight-module1", type=float, default=1.0, help="weight of module1")
    contact_grp.add_argument("--weight-module2", type=float, default=1.0, help="weight of module2")

    # Training
    train_grp.add_argument("--num-epochs", type=int, default=30, help="number of epochs")
    train_grp.add_argument("--batch-size", type=int, default=16, help="minibatch size")
    train_grp.add_argument("--weight-decay", type=float, default=1e-5, help="L2 regularization")
    train_grp.add_argument("--lr", type=float, default=1e-5, help="learning rate")
    train_grp.add_argument("--kfolds", type=int, default=10)
    train_grp.add_argument("--cross-validate", action="store_true", help="enable cross validation")
    train_grp.add_argument("--no-cross-validate", dest="cross_validate", action="store_false")
    parser.set_defaults(cross_validate=True)

    # Output and Device
    misc_grp.add_argument("-o", "--outfile", help="output file path (default: stdout)")
    misc_grp.add_argument(
        "--save-prefix",
        default="checkpoints/mvsf",
        help="directory or prefix for saving best checkpoint(s)",
    )
    misc_grp.add_argument("-d", "--device", type=int, required=True, help="compute device to use")
    misc_grp.add_argument("--checkpoint", help="checkpoint model to start training from")
    misc_grp.add_argument("--seed", type=int, help="set random seed")

    # W&B
    wandb_grp.add_argument("--use-wandb", action="store_true", help="enable wandb logging")
    wandb_grp.add_argument("--wandb-project", default="MVSF-AB", help="wandb project name")
    wandb_grp.add_argument("--wandb-entity", default=None, help="wandb entity/team")
    wandb_grp.add_argument("--wandb-run-name", default=None, help="wandb run name")
    wandb_grp.add_argument(
        "--wandb-mode",
        default="online",
        choices=["online", "offline", "disabled"],
        help="wandb mode",
    )

    return parser


def get_save_dir_and_name(save_prefix: Optional[str], cross_validate: bool, fold: Optional[int] = None):
    """
    Save only best checkpoint.
    - non-CV:   <save_dir>/best.pth
    - CV:       <save_dir>/best_fold{fold}.pth
    """
    if save_prefix is None:
        return None

    # save_prefix can be a directory-like string or a prefix-like string
    save_dir = save_prefix
    if os.path.splitext(save_prefix)[1] != "":
        save_dir = os.path.dirname(save_prefix) or "."
    elif os.path.basename(save_prefix).startswith("mvsf") or os.path.basename(save_prefix).startswith("model"):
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
        raise ImportError(
            "wandb is not installed. Run: pip install wandb"
        )

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        mode=args.wandb_mode,
        config={
            "train_csv": args.train,
            "test_csv": args.test,
            "seq_path": args.seq_path,
            "feature_path": args.feature_path,
            "aaindex_path": args.aaindex_path,
            "num_epochs": args.num_epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "kfolds": args.kfolds,
            "cross_validate": args.cross_validate,
            "weight_module1": args.weight_module1,
            "weight_module2": args.weight_module2,
            "seed": args.seed,
            "device": args.device,
        },
    )
    return run


def predict_affinity(model, Lchain, Hchain, antigen, embedding_tensor, aaindex_feature, use_cuda):
    b = len(Hchain)
    lchain_embeddings = []
    hchain_embeddings = []
    ag_embeddings = []

    lchain_aaindex = []
    hchain_aaindex = []
    ag_aaindex = []

    for i in range(b):
        lchain_embedding = embedding_tensor[Lchain[i]]
        hchain_embedding = embedding_tensor[Hchain[i]]
        ag_embedding = embedding_tensor[antigen[i]]

        lchain_aaindex.append(aaindex_feature[Lchain[i]])
        hchain_aaindex.append(aaindex_feature[Hchain[i]])
        ag_aaindex.append(aaindex_feature[antigen[i]])

        lchain_embeddings.append(lchain_embedding)
        hchain_embeddings.append(hchain_embedding)
        ag_embeddings.append(ag_embedding)

    if use_cuda:
        lchain_embeddings = torch.stack(lchain_embeddings, 0).cuda()
        hchain_embeddings = torch.stack(hchain_embeddings, 0).cuda()
        ag_embeddings = torch.stack(ag_embeddings, 0).cuda()

        lchain_aaindex = torch.stack(lchain_aaindex, 0).cuda()
        hchain_aaindex = torch.stack(hchain_aaindex, 0).cuda()
        ag_aaindex = torch.stack(ag_aaindex, 0).cuda()
    else:
        lchain_embeddings = torch.stack(lchain_embeddings, 0)
        hchain_embeddings = torch.stack(hchain_embeddings, 0)
        ag_embeddings = torch.stack(ag_embeddings, 0)

        lchain_aaindex = torch.stack(lchain_aaindex, 0)
        hchain_aaindex = torch.stack(hchain_aaindex, 0)
        ag_aaindex = torch.stack(ag_aaindex, 0)

    ph = model.predict(
        lchain_aaindex,
        hchain_aaindex,
        ag_aaindex,
        lchain_embeddings,
        hchain_embeddings,
        ag_embeddings,
    )
    return ph


def model_eval(model, test_iterator, embedding_tensors, aaindex_feature, write, weight1, weight2, use_cuda):
    p_hat = []
    true_y = []

    for lchain, hchain, antigen, y in test_iterator:
        ph = predict_affinity(model, lchain, hchain, antigen, embedding_tensors, aaindex_feature, use_cuda)
        p_hat.append(ph)
        true_y.append(y)

    y = torch.cat(true_y, 0).float().view(-1)
    p_hat = torch.cat(p_hat, 0).float().view(-1)

    if use_cuda:
        y = y.cuda()
        p_hat = p_hat.cuda()

    criterion = nn.MSELoss()
    loss = criterion(p_hat, y)

    with torch.no_grad():
        max_val = 16.9138
        min_val = 5.0400
        p_hat_denorm = (p_hat * (max_val - min_val)) + min_val

        rmse = torch.sqrt(torch.mean((y - p_hat_denorm) ** 2)).item()
        mae = torch.mean(torch.abs(y - p_hat_denorm)).item()
        r_2 = r2_score(p_hat_denorm, y).item()
        p = pearsonr(y, p_hat_denorm).item()

    return loss.item(), rmse, mae, r_2, p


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
    log(f"Loaded checkpoint from {checkpoint_path} (epoch={start_epoch})", file=output, print_also=True)
    return start_epoch


def train_one_epoch(model, train_iterator, embeddings, aaindex_feature, optimizer, use_cuda):
    model.train()

    n = 0
    loss_accum = 0.0
    mse_accum = 0.0
    mae_accum = 0.0

    for lchain, hchain, antigen, y in train_iterator:
        optimizer.zero_grad()

        phat = predict_affinity(
            model, lchain, hchain, antigen, embeddings, aaindex_feature, use_cuda=use_cuda
        )
        phat = phat.float().view(-1)

        if use_cuda:
            y = y.cuda()
        y = y.float()

        criterion = nn.MSELoss()
        b = len(y)
        loss = criterion(phat, y)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            phat_cpu = phat.detach().float().cpu()
            y_cpu = y.detach().float().cpu()
            mse = torch.mean((y_cpu - phat_cpu) ** 2).item()
            mae = torch.mean(torch.abs(y_cpu - phat_cpu)).item()

        n += b
        loss_accum += b * (loss.item() - loss_accum) / n
        mse_accum += b * (mse - mse_accum) / n
        mae_accum += b * (mae - mae_accum) / n

    return {
        "loss": loss_accum,
        "mse": mse_accum,
        "mae": mae_accum,
    }


def run_fold(
    args,
    output,
    fold,
    train_df_fold,
    test_df_fold,
    wandb_run=None,
):
    batch_size = args.batch_size
    use_cuda = (args.device > -1) and torch.cuda.is_available()
    lr = args.lr
    num_epochs = args.num_epochs
    weight1 = args.weight_module1
    weight2 = args.weight_module2

    # Prepare dataframe
    train_df_fold = train_df_fold.reset_index(drop=True)
    test_df_fold = test_df_fold.reset_index(drop=True)

    train_df_fold.columns = ["light", "heavy", "antigen", "delta_g"]
    test_df_fold.columns = ["light", "heavy", "antigen", "delta_g"]

    train_l = train_df_fold["light"]
    train_h = train_df_fold["heavy"]
    train_ag = train_df_fold["antigen"]
    train_y = torch.from_numpy(train_df_fold["delta_g"].values)
    train_y = -train_y

    max_val = 16.05654
    min_val = 5.0400
    train_y = (train_y - min_val) / (max_val - min_val)

    test_l = test_df_fold["light"]
    test_h = test_df_fold["heavy"]
    test_ag = test_df_fold["antigen"]
    test_y = torch.from_numpy(test_df_fold["delta_g"].values)
    test_y = -test_y

    train_dataset = PairedDataset(train_l, train_h, train_ag, train_y)
    train_iterator = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=collate_paired_sequences,
        shuffle=True,
        pin_memory=False,
        drop_last=False,
    )

    test_dataset = PairedDataset(test_l, test_h, test_ag, test_y)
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
    output.flush()

    all_proteins = (
        set(train_l)
        .union(train_h)
        .union(train_ag)
        .union(test_l)
        .union(test_h)
        .union(test_ag)
    )

    fastaPath = args.seq_path
    embeddingPath = args.feature_path

    embeddings = embed_dict(fastaPath, embeddingPath)
    log("Embedded successfully...", file=output)

    aaindex_feature = seq_aaindex_dict(
        all_proteins,
        fastaPath,
        aaindex_path=args.aaindex_path,
        max_len=256,
        feature_dim=20,
    )

    model = ModelAffinity(batch_size, use_cuda)
    if use_cuda:
        model.cuda()

    params = [p for p in model.parameters() if p.requires_grad]
    base_optimizer = optim.SGD if args.cross_validate else optim.Adam
    optimizer = SAM(params, base_optimizer, lr=lr, weight_decay=args.weight_decay)

    start_epoch = 0
    if args.checkpoint:
        start_epoch = maybe_load_checkpoint(model, optimizer, args.checkpoint, use_cuda, output)

    best_rmse = float("inf")
    best_epoch = -1
    save_path = get_save_dir_and_name(args.save_prefix, args.cross_validate, fold=fold)

    log(f'Using save path "{save_path}"', file=output)
    log(f"Training with SAM: lr={lr}", file=output)
    log(f"\tnum_epochs: {num_epochs}", file=output)
    log(f"\tbatch_size: {batch_size}", file=output)
    log(f"\tmodule 1 weight: {weight1}", file=output)
    log(f"\tmodule 2 weight: {weight2}", file=output)
    output.flush()

    epoch_report_fmt = (
        "Finished Epoch {}/{} | train_loss={:.6f} train_mse={:.6f} train_mae={:.6f} "
        "| val_loss={:.6f} val_rmse={:.6f} val_mae={:.6f} val_r2={:.6f} val_p={:.6f}"
    )

    for epoch in range(start_epoch, num_epochs):
        if epoch == 10:
            optimizer.param_groups[0]["lr"] = optimizer.param_groups[0]["lr"] / 10.0

        log(f"Fold {fold} | Epoch {epoch + 1} | lr={optimizer.param_groups[0]['lr']}", file=output, print_also=True)

        train_metrics = train_one_epoch(
            model=model,
            train_iterator=train_iterator,
            embeddings=embeddings,
            aaindex_feature=aaindex_feature,
            optimizer=optimizer,
            use_cuda=use_cuda,
        )

        model.eval()
        with torch.no_grad():
            val_loss, val_rmse, val_mae, val_r2, val_p = model_eval(
                model,
                test_iterator,
                embeddings,
                aaindex_feature,
                write=(epoch + 1 == num_epochs),
                weight1=weight1,
                weight2=weight2,
                use_cuda=use_cuda,
            )

        tokens = [
            epoch + 1,
            num_epochs,
            train_metrics["loss"],
            train_metrics["mse"],
            train_metrics["mae"],
            val_loss,
            val_rmse,
            val_mae,
            val_r2,
            val_p,
        ]
        log(epoch_report_fmt.format(*tokens), file=output)
        output.flush()

        if wandb_run is not None:
            log_data = {
                "epoch": epoch + 1,
                "lr": optimizer.param_groups[0]["lr"],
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
                log_data["fold"] = fold
                wandb.log({f"fold_{fold}/{k}": v for k, v in log_data.items() if k != "fold"})
                wandb.log({"fold": fold, "epoch": epoch + 1})
            else:
                wandb.log(log_data)

        if save_path is not None and val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch + 1
            log(f"New best RMSE: {best_rmse:.6f}. Saving best checkpoint to {save_path}", file=output, print_also=True)

            torch.save(
                {
                    "epoch": epoch + 1,
                    "fold": fold,
                    "best_rmse": best_rmse,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                },
                save_path,
            )

    summary = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_rmse": best_rmse,
    }

    if wandb_run is not None:
        if args.cross_validate:
            wandb.log(
                {
                    f"fold_{fold}/best_epoch": best_epoch,
                    f"fold_{fold}/best_rmse": best_rmse,
                }
            )
        else:
            wandb.summary["best_epoch"] = best_epoch
            wandb.summary["best_rmse"] = best_rmse

    return summary


def train_model(args, output, wandb_run=None):
    train_fi = args.train
    test_fi = args.test

    train_df = pd.read_csv(train_fi)
    test_df = pd.read_csv(test_fi)

    if args.cross_validate:
        k_folds = args.kfolds
        kfold = KFold(n_splits=k_folds, shuffle=False)

        fold_summaries = []
        for fold, (train_ids, test_ids) in enumerate(kfold.split(train_df)):
            print(f"******************************** FOLD {fold} ******************************")
            log(f"******************************** FOLD {fold} ******************************", file=output, print_also=True)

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
        mean_best_rmse = float(np.mean(best_rmses))

        log(f"Cross-validation finished. Mean best RMSE across folds: {mean_best_rmse:.6f}", file=output, print_also=True)

        if wandb_run is not None:
            wandb.summary["cv_mean_best_rmse"] = mean_best_rmse

    else:
        summary = run_fold(
            args=args,
            output=output,
            fold=0,
            train_df_fold=train_df,
            test_df_fold=test_df,
            wandb_run=wandb_run,
        )
        log(
            f"Training finished. Best epoch={summary['best_epoch']}, best RMSE={summary['best_rmse']:.6f}",
            file=output,
            print_also=True,
        )


def main(args):
    output = args.outfile
    if output is None:
        output = sys.stdout
    else:
        output = open(output, "w")

    log(f'Called as: {" ".join(sys.argv)}', file=output, print_also=True)

    # Set device
    device = args.device
    use_cuda = (device > -1) and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(device)
        log(
            f"Using CUDA device {device} - {torch.cuda.get_device_name(device)}",
            file=output,
            print_also=True,
        )
    else:
        log("Using CPU", file=output, print_also=True)

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    wandb_run = maybe_init_wandb(args)

    try:
        train_model(args, output, wandb_run=wandb_run)
    finally:
        if wandb_run is not None:
            wandb.finish()
        if output is not sys.stdout:
            output.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    main(parser.parse_args())