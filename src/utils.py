from __future__ import print_function, division
import numpy as np
import torch
import torch.utils.data
from datetime import datetime
import csv
from Bio import SeqIO
from torch.optim import Optimizer
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class PairedDataset(torch.utils.data.Dataset):
    def __init__(self, lchain, hchain, antigen, label):
        self.lchain = lchain
        self.hchain = hchain
        self.antigen = antigen
        self.label = label

    def __len__(self):
        return len(self.lchain)

    def __getitem__(self, i):
        return self.lchain[i], self.hchain[i], self.antigen[i], self.label[i]


def collate_paired_sequences(args):
    x0 = [a[0] for a in args]
    x1 = [a[1] for a in args]
    x2 = [a[2] for a in args]
    y = [a[3] for a in args]
    return x0, x1, x2, torch.stack(y, 0)


def log(m, file=None, timestamped=True, print_also=False):
    curr_time = f"[{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}] "
    log_string = f"{curr_time if timestamped else ''}{m}"
    if file is None:
        print(log_string)
    else:
        print(log_string, file=file)
        if print_also:
            print(log_string)
        file.flush()


def NormalizeData(train_tensor):
    min_val = torch.min(train_tensor)
    max_val = torch.max(train_tensor)
    normalized_train_tensor = (train_tensor - min_val) / (max_val - min_val)
    return normalized_train_tensor


def r_squared(y_true, y_pred):
    y_true = y_true.cpu().detach().numpy()
    y_pred = y_pred.cpu().detach().numpy()
    mean_value = np.mean(y_true)
    tss = np.sum((y_true - mean_value) ** 2)
    rss = np.sum((y_true - y_pred) ** 2)
    return 1 - rss / tss


def pearsonr(y_true, y_pred):
    y_true = y_true.cpu().detach().numpy()
    y_pred = y_pred.cpu().detach().numpy()
    mean_yt = np.mean(y_true)
    mean_yp = np.mean(y_pred)
    yt_dev = y_true - mean_yt
    yp_dev = y_pred - mean_yp
    numerator = np.sum(yt_dev * yp_dev)
    denominator = np.sqrt(np.sum(yt_dev ** 2)) * np.sqrt(np.sum(yp_dev ** 2))
    return numerator / denominator


def embed_dict(fastaPath, embeddingPath):
    names = []
    for record in SeqIO.parse(fastaPath, "fasta"):
        names.append(record.name)

    with open(embeddingPath) as f:
        csv_reader_lines = csv.reader(f)
        seq_features = []
        for one_line in csv_reader_lines:
            one_line = list(map(float, one_line))
            variable_line = torch.tensor(one_line, dtype=torch.float32)
            seq_features.append(variable_line)

    # 기존 코드와 동일하게 header를 건너뜀
    dictionary = dict(zip(names, seq_features[1:]))
    return dictionary


def id2seq(aa_id, fastaPath):
    with open(fastaPath) as f:
        sequence_lines = []
        sequence_found = False
        for line in f:
            if line.startswith(">"):
                sequence_found = aa_id in line
            else:
                if sequence_found:
                    sequence_lines.append(line.strip())
                    break
        if sequence_found:
            return "".join(sequence_lines)
        else:
            return "A"


def seq_aaindex_dict(
    protein_set,
    fastaPath,
    aaindex_path="datasets/aaindex_pca.csv",
    max_len=256,
    feature_dim=20,
):
    df = pd.read_csv(aaindex_path, header=0)

    if "AA" not in df.columns:
        raise ValueError("AA column not found in aaindex file")

    scaler = MinMaxScaler()
    columns_to_normalize = df.columns[1:]
    df[columns_to_normalize] = scaler.fit_transform(df[columns_to_normalize])

    # PCA 결과라면 보통 뒤 20개가 전부 feature
    column_names = list(df.columns[1:1 + feature_dim])

    if len(column_names) < feature_dim:
        raise ValueError(
            f"aaindex file has only {len(column_names)} usable features, "
            f"but feature_dim={feature_dim}"
        )

    groups = df.groupby("AA")
    results_dict = {}
    for group_name, group in groups:
        row = group.iloc[0]
        results_dict[group_name] = torch.tensor(
            row[column_names].tolist(), dtype=torch.float32
        )

    seq_dict = {}
    for protein in protein_set:
        seq = id2seq(protein, fastaPath)
        seq_feature = []

        for aa in seq:
            if aa in results_dict:
                seq_feature.append(results_dict[aa])
            else:
                seq_feature.append(torch.zeros(feature_dim, dtype=torch.float32))

        if len(seq_feature) < max_len:
            seq_feature.extend(
                [torch.zeros(feature_dim, dtype=torch.float32) for _ in range(max_len - len(seq_feature))]
            )
        else:
            seq_feature = seq_feature[:max_len]

        seq_dict[protein] = torch.stack(seq_feature)

    return seq_dict


class SAM(Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        defaults = dict(rho=rho, **kwargs)
        self.base_optimizer = base_optimizer(params, **kwargs)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            rho = group["rho"]
            torch.nn.utils.clip_grad_norm_(group["params"], 1.0)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError("SAM does not support sparse gradients")

                p_data = p.data
                grad_norm = torch.norm(grad)
                if grad_norm != 0:
                    grad = grad / grad_norm
                    perturbation = torch.zeros_like(p_data).normal_(0, rho * grad_norm)
                    p_data.add_(perturbation)
                    self.base_optimizer.step(closure)
                    p_data.sub_(perturbation)
        return loss