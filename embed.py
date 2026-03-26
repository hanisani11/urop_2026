import pandas as pd
import numpy as np
import torch
from tape import ProteinBertModel, TAPETokenizer
from tqdm import tqdm
from Bio import SeqIO

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def parse_fasta(fasta_path):
    names, sequences = [], []
    for record in SeqIO.parse(fasta_path, "fasta"):
        names.append(record.name)
        sequences.append(str(record.seq))
    return names, sequences

def get_feature(seq_list):
    tokenizer = TAPETokenizer(vocab='iupac')
    model = ProteinBertModel.from_pretrained('bert-base')
    model = model.to(device)
    model.eval()

    features = []
    with torch.no_grad():
        for seq in tqdm(seq_list):
            seq = seq.replace('_', '').replace('J', '')
            token_ids = torch.tensor([tokenizer.encode(seq)], device=device)
            outputs = model(token_ids)
            pooled_output = outputs[1]
            features.append(pooled_output[0].detach().cpu().numpy())

    return pd.DataFrame(np.array(features))

if __name__ == '__main__':
    fasta_path = './datasets/seq_natural.fasta'
    output_path = './datasets/seq_natural_embedding.csv'

    names, sequences = parse_fasta(fasta_path)
    df = get_feature(sequences)
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")