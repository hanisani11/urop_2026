import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionModel(nn.Module):
    def __init__(self, input_dim, fusion_dim):
        super(FusionModel, self).__init__()
        self.fusion_matrix = nn.Linear(input_dim, fusion_dim)

    def forward(self, x1, x2):
        x1_flat = x1.view(x1.size(0), -1).float()
        x2_flat = x2.view(x2.size(0), -1).float()

        x1_transformed = self.fusion_matrix(x1_flat)
        x2_transformed = self.fusion_matrix(x2_flat)

        fused_tensor = x1_transformed + x2_transformed
        return fused_tensor


class ModelAffinity(nn.Module):
    def __init__(self, bs, use_cuda, weight_module1=0.5, weight_module2=0.5):
        super(ModelAffinity, self).__init__()

        self.use_cuda = use_cuda
        self.bs = bs

        self.weight_module1 = weight_module1
        self.weight_module2 = weight_module2

        # semantic feature branch
        self.layernorm = nn.LayerNorm(normalized_shape=(4, 768, 768))

        self.conv0 = nn.Conv2d(4, 1, kernel_size=1)
        self.conv1 = nn.Conv1d(768, 384, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(384, 1, kernel_size=7, padding=3)

        self.batchnorm_seq = nn.BatchNorm1d(768)
        self.seq_head = nn.Linear(768, 1)

        # residue feature branch
        self.fusion1 = FusionModel(20 * 256, 256)
        self.fusion2 = FusionModel(20 * 256, 256)

        self.batchnorm_res = nn.BatchNorm1d(512)
        self.res_fc1 = nn.Linear(512, 128)
        self.res_fc2 = nn.Linear(128, 1)

        self.relu = nn.ReLU()
        self.activation = nn.Sigmoid()

    def feature_fusion(self, lchain, hchain, antigen):
        antigen = antigen.unsqueeze(1).unsqueeze(2)
        lchain = lchain.unsqueeze(1).unsqueeze(3)
        hchain = hchain.unsqueeze(1).unsqueeze(3)

        l_dif = torch.abs(lchain - antigen)
        l_mul = lchain * antigen

        h_dif = torch.abs(hchain - antigen)
        h_mul = hchain * antigen

        C = torch.cat([l_dif, l_mul, h_dif, h_mul], dim=1)
        C = self.layernorm(C)
        return C

    def map_predict(self, lchain, hchain, antigen):
        if self.use_cuda:
            lchain = lchain.cuda()
            hchain = hchain.cuda()
            antigen = antigen.cuda()

        C = self.feature_fusion(lchain, hchain, antigen)

        x = self.conv0(C)
        x = x.squeeze(1)

        x = self.relu(self.conv1(x))
        x = self.conv2(x)
        x = x.squeeze(1)

        x = self.batchnorm_seq(x)
        ys = self.seq_head(x)

        return ys

    def aa_predict(self, lchain, hchain, antigen):
        l_ag = self.fusion1(lchain, antigen)
        h_ag = self.fusion2(hchain, antigen)

        x = torch.cat([l_ag, h_ag], dim=1)
        x = self.batchnorm_res(x)
        x = F.dropout(x, p=0.5, training=self.training)

        x = self.relu(self.res_fc1(x))
        yr = self.res_fc2(x)

        return yr

    def predict(
        self,
        lchain_aaindex,
        hchain_aaindex,
        ag_aaindex,
        lchain_embedding,
        hchain_embedding,
        ag_embedding,
    ):
        ys = self.map_predict(lchain_embedding, hchain_embedding, ag_embedding)
        yr = self.aa_predict(lchain_aaindex, hchain_aaindex, ag_aaindex)

        phat = self.weight_module1 * ys + self.weight_module2 * yr
        phat = self.activation(phat)

        return phat

    def forward(
        self,
        lchain_aaindex,
        hchain_aaindex,
        ag_aaindex,
        lchain_embedding,
        hchain_embedding,
        ag_embedding,
    ):
        return self.predict(
            lchain_aaindex,
            hchain_aaindex,
            ag_aaindex,
            lchain_embedding,
            hchain_embedding,
            ag_embedding,
        )