import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import pandas as pd
import scanpy as sc


def set_seed(seed=42):
    """全局固定随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def preprocessing_matrix(path, type="raw"):
    set_seed(42)

    # 0) 读入（此处沿用你当前代码的假设：已是 细胞×基因）
    matrix = pd.read_csv(path, index_col=0)
    print("[INFO] 原始(细胞×基因):", matrix.shape)

    # 1) 过滤低表达基因
    gene_nnz = (matrix > 0).sum(axis=0)
    threshold = matrix.shape[0] * 0.005
    kept = gene_nnz >= threshold
    filtered = matrix.loc[:, kept]
    print(f"[INFO] 基因过滤: 保留 {kept.sum()} / {kept.size} 基因, 细胞数不变={filtered.shape[0]}")

    # 2) 归一化 + log1p
    sc_adata = sc.AnnData(filtered)
    if type == "raw":
        sc.pp.normalize_total(sc_adata, target_sum=1e4)
        sc.pp.log1p(sc_adata)
    processed = sc_adata.X.A if hasattr(sc_adata.X, "A") else sc_adata.X
    print("[INFO] 归一化后形状(细胞×基因):", processed.shape)

    # 3) 不再随机采样：使用全部保留基因
    X = torch.from_numpy(processed).float()            # [cells, kept_genes]
    selected_genes = filtered.columns.values           # 所有保留基因名
    print("[INFO] 最终用于训练的形状(细胞×基因-全部保留):", X.shape)
    return X, selected_genes

def preprocessing_matrix_noselectgene(path, type="raw"):
    set_seed(42)

    # 0) 读入（此处沿用你当前代码的假设：已是 细胞×基因）
    matrix = pd.read_csv(path, index_col=0)
    print("[INFO] 原始(细胞×基因):", matrix.shape)

    # # 1) 过滤低表达基因
    # gene_nnz = (matrix > 0).sum(axis=0)
    # threshold = matrix.shape[0] * 0.005
    # kept = gene_nnz >= threshold
    # filtered = matrix.loc[:, kept]
    # print(f"[INFO] 基因过滤: 保留 {kept.sum()} / {kept.size} 基因, 细胞数不变={filtered.shape[0]}")

    # 2) 归一化 + log1p
    sc_adata = sc.AnnData(matrix)
    if type == "raw":
        sc.pp.normalize_total(sc_adata, target_sum=1e4)
        sc.pp.log1p(sc_adata)
    processed = sc_adata.X.A if hasattr(sc_adata.X, "A") else sc_adata.X
    print("[INFO] 归一化后形状(细胞×基因):", processed.shape)

    # 3) 不再随机采样：使用全部保留基因
    X = torch.from_numpy(processed).float()            # [cells, kept_genes]
    selected_genes = matrix.columns.values           # 所有保留基因名
    print("[INFO] 最终用于训练的形状(细胞×基因-全部保留):", X.shape)
    return X, selected_genes

def preprocessing_matrix_nolog1p(path, type="raw"):
    set_seed(42)

    # 0) 读入（此处沿用你当前代码的假设：已是 细胞×基因）
    matrix = pd.read_csv(path, index_col=0)
    print("[INFO] 原始(细胞×基因):", matrix.shape)

    # 1) 过滤低表达基因
    gene_nnz = (matrix > 0).sum(axis=0)
    threshold = matrix.shape[0] * 0.005
    kept = gene_nnz >= threshold
    filtered = matrix.loc[:, kept]
    print(f"[INFO] 基因过滤: 保留 {kept.sum()} / {kept.size} 基因, 细胞数不变={filtered.shape[0]}")

    X = torch.from_numpy(filtered.values).float()  # 将 DataFrame 转为 numpy.ndarray
    selected_genes = filtered.columns.values
    print("[INFO] 最终用于训练的形状(细胞×基因-全部保留):", X.shape)
    return X, selected_genes

def preprocessing_matrix_noselectgene_nolog1p(path, type="raw"):
    set_seed(42)

    # 0) 读入（此处沿用你当前代码的假设：已是 细胞×基因）
    matrix = pd.read_csv(path, index_col=0)
    print("[INFO] 原始(细胞×基因):", matrix.shape)

    # 1) 过滤低表达基因
    # gene_nnz = (matrix > 0).sum(axis=0)
    # threshold = matrix.shape[0] * 0.005
    # kept = gene_nnz >= threshold
    # filtered = matrix.loc[:, kept]
    # print(f"[INFO] 基因过滤: 保留 {kept.sum()} / {kept.size} 基因, 细胞数不变={filtered.shape[0]}")

    X = torch.from_numpy(matrix.values).float()  # 将 DataFrame 转为 numpy.ndarray
    selected_genes = matrix.columns.values
    print("[INFO] 最终用于训练的形状(细胞×基因-全部保留):", X.shape)
    return X, selected_genes


class VAE(nn.Module):
    def __init__(self, embedding_size, hidden_size_list: list, dropout, mid_hidden: int):
        super().__init__()
        self.embedding_size = embedding_size
        self.hidden_size_list = hidden_size_list
        self.dropout = dropout
        self.mid_hidden = mid_hidden

        self.enc_feature_size_list = [self.embedding_size] + self.hidden_size_list + [self.mid_hidden * 2]
        self.dec_feature_size_list = [self.embedding_size] + self.hidden_size_list + [self.mid_hidden]

        self.encoder = nn.ModuleList(
            [nn.Linear(self.enc_feature_size_list[i], self.enc_feature_size_list[i + 1])
             for i in range(len(self.enc_feature_size_list) - 1)]
        )
        self.decoder = nn.ModuleList(
            [nn.Linear(self.dec_feature_size_list[i], self.dec_feature_size_list[i - 1])
             for i in range(len(self.dec_feature_size_list) - 1, 0, -1)]
        )
        self.dropout_layer = nn.Dropout(dropout)

    # 编码：最后一层不激活（直出 [B, 2*latent]）
    # def encode(self, x):
    #     for i, _ in enumerate(self.encoder):
    #         x = self.encoder[i](x)
    #         if i != len(self.encoder) - 1:
    #             x = F.relu(x)
    #     return x
    def encode(self, x):
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i == 0:  # 仅在第一层后应用 Dropout
                x = self.dropout_layer(F.relu(x))  # 第一层后应用 Dropout 和 ReLU
            elif i != len(self.encoder) - 1:
                x = F.relu(x)
        return x

    # 解码：当前实现每层都 ReLU（含最后一层；如需允许负值可去掉末层 ReLU）
    def decode(self, z):
        x = z
        for i, _ in enumerate(self.decoder):
            x = self.decoder[i](x)
            x = F.relu(x)
        return x
    
    # gemini给出的代码修改方案
    # def decode(self, z):
    #     x = z
    #     # 除最后一层外都是用Relu，最后一层使用softplus确保非负
    #     for i in range(len(self.decoder) - 1):
    #         x = F.relu(self.decoder[i](x))
    #     x = self.decoder[-1](x)
    #     x_hat = F.softplus(x)
    #     return x_hat

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    # 单独获取 z（采样后）
    def sample_z(self, x, device):
        x = x.to(device)
        enc = self.encode(x)
        mu, logvar = torch.chunk(enc, 2, dim=1)
        z = self.reparameterize(mu, logvar)
        return z  # [B, latent]

    def forward(self, x, used_device):
        x = x.to(used_device)
        encoder_output = self.encode(x)
        mu, logvar = torch.chunk(encoder_output, 2, dim=1)  # mu, logvar
        z = self.reparameterize(mu, logvar)                 # [B, latent]
        x_hat = self.decode(z)
        kl_div = 0.5 * torch.sum(torch.exp(logvar) + torch.pow(mu, 2) - 1 - logvar) / (x.shape[0] * x.shape[1])
        return x_hat, kl_div, z


class DecoderOnly(nn.Module):
    def __init__(self, embedding_size, hidden_size_list: list, mid_hidden: int):
        super().__init__()
        self.embedding_size = embedding_size
        self.hidden_size_list = hidden_size_list
        self.mid_hidden = mid_hidden
        self.dec_feature_size_list = [self.embedding_size] + self.hidden_size_list + [self.mid_hidden]
        self.decoder = nn.ModuleList([
            nn.Linear(self.dec_feature_size_list[i], self.dec_feature_size_list[i - 1])
            for i in range(len(self.dec_feature_size_list) - 1, 0, -1)
        ])

    def forward(self, z):
        x = z
        for i, _ in enumerate(self.decoder):
            x = self.decoder[i](x)
            x = F.relu(x)
        return x
