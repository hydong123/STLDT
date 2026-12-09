import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import pandas as pd
import scanpy as sc
from SVGP import SVGP
from VAE_utils import gauss_cross_entropy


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
    def __init__(
        self, 
        input_size, 
        hidden_size_list: list, 
        gp_dim: int = 64,
        gene_dim: int = 192,
        initial_inducing_points: torch.Tensor = None,  # (M,2)
        fixed_inducing_points: bool = True,
        fixed_gp_params: bool = False,
        kernel_scale: float = 20.0,
        N_train: int = 1000,
        dtype: torch.dtype = torch.float32,
        device: str = "cuda",
        ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size_list = hidden_size_list
        self.gp_dim = gp_dim
        self.gene_dim = gene_dim
        self.dtype = dtype
        self.device = device
        torch.set_default_dtype(dtype)

        self.enc_feature_size_list = [self.input_size] + self.hidden_size_list + [(self.gp_dim + self.gene_dim)*2]
        self.dec_feature_size_list = [self.input_size] + self.hidden_size_list + [self.gp_dim + self.gene_dim]

        self.encoder = nn.ModuleList(
            [nn.Linear(self.enc_feature_size_list[i], self.enc_feature_size_list[i + 1])
            for i in range(len(self.enc_feature_size_list) - 1)]
        )
        self.decoder = nn.ModuleList(
            [nn.Linear(self.dec_feature_size_list[i], self.dec_feature_size_list[i - 1])
            for i in range(len(self.dec_feature_size_list) - 1, 0, -1)]
        )
        
        assert initial_inducing_points is not None, "启用 GP 需提供 initial_inducing_points (M,2)"
        self.svgp_list = nn.ModuleList([
            SVGP(
                fixed_inducing_points=fixed_inducing_points,
                initial_inducing_points=initial_inducing_points,
                fixed_gp_params=fixed_gp_params,
                kernel_scale=kernel_scale,
                jitter=1e-8,
                N_train=N_train,
                dtype=dtype,
                device=device,
            )
            for _ in range(gp_dim)
        ])
        self.to(device)
    
    # 编码：除最后一层都加ReLU
    def encode(self, x):
        for i, _ in enumerate(self.encoder):
            x = self.encoder[i](x)
            if i<len(self.encoder) - 1:
                x = F.relu(x)
        return x


    # 解码：当前实现每层都 ReLU
    def decode(self, z):
        x = z
        for i, _ in enumerate(self.decoder):
            x = self.decoder[i](x)
            x = F.relu(x)
        return x

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu


    def forward(self, x, pos=None):
        x = x.to(self.device)
        enc_dim = self.encode(x)
        gp_enc = enc_dim[:, :self.gp_dim*2]
        gene_enc = enc_dim[:, self.gp_dim*2:]
        
        # gene维度
        gene_mu, gene_lv = torch.chunk(gene_enc, 2, dim=1)
        # 原始的代码12.9之前的代码
        kl_gene = 0.5 * torch.sum(torch.exp(gene_lv) + torch.pow(gene_mu, 2) - 1 - gene_lv) / (x.shape[0] * x.shape[1])
        # gemini修改之后的代码
        # kl_gene = 0.5 * torch.sum(torch.exp(gene_lv) + torch.pow(gene_mu, 2) - 1 - gene_lv) / (x.shape[0] * self.gene_dim)

        # GP维度
        pos = pos.to(self.device)
        gp_mu, gp_lv = torch.chunk(gp_enc, 2, dim=1)
        gp_var = torch.exp(gp_lv).clamp_min(1e-8)

        # 2) 对每个 GP 维度做 SVGP 推断 & inside_elbo 分量
        post_m_list, post_v_list, rec_list, kl_list = [], [], [], []
        for l in range(self.gp_dim):
            svgp = self.svgp_list[l]
            gp_post_m_l, gp_post_v_l, mu_hat_l, A_hat_l = svgp.approximate_posterior_params(
                index_points_test=pos, index_points_train=pos, y=gp_mu[:, l], noise=gp_var[:, l]
            )
            post_m_list.append(gp_post_m_l)
            post_v_list.append(gp_post_v_l)
            rec_l, kl_l = svgp.variational_loss(
                x=pos, y=gp_mu[:, l], noise=gp_var[:, l], mu_hat=mu_hat_l, A_hat=A_hat_l
            )
            rec_list.append(rec_l)
            kl_list.append(kl_l)

        gp_post_m = torch.stack(post_m_list, dim=1)  # [B, gp_dim]
        gp_post_v = torch.stack(post_v_list, dim=1)  # [B, gp_dim]

        # 3) KL_gp 计算（与 spaVAE 一致）
        B = x.shape[0]
        inside_elbo_recon = torch.sum(torch.stack(rec_list))
        inside_elbo_kl = torch.sum(torch.stack(kl_list))
        inside_elbo = inside_elbo_recon - (B / self.svgp_list[0].N_train) * inside_elbo_kl
        gp_ce = gauss_cross_entropy(gp_post_m, gp_post_v, gp_mu, gp_var).sum()
        kl_gp = gp_ce - inside_elbo

        # gene
        std_gene = torch.exp(0.5 * gene_lv)
        z_gene = gene_mu + torch.randn_like(std_gene) * std_gene          # [B, latent]
        # gp
        std_gp = torch.sqrt(torch.clamp(gp_post_v, min=1e-8))
        z_gp = gp_post_m + torch.randn_like(std_gp) * std_gp             # [B, gp_dim]
        
        # ===== 导出仍然拼接（前 gp，后 gene）=====
        z_concat = torch.cat([z_gp, z_gene], dim=1)  # [B, gp_dim + latent]
        
        # 解码
        x_hat = self.decode(z_concat)
        
        # ===== 解码
        x_hat = self.decode(z_concat)
        
        return x_hat, kl_gene, kl_gp, z_concat


class DecoderOnly(nn.Module):
    def __init__(self, input_size, hidden_size_list: list, gp_dim: int, gene_dim: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size_list = hidden_size_list
        self.gp_dim = gp_dim
        self.gene_dim = gene_dim
    
        self.dec_feature_size_list = [self.input_size] + self.hidden_size_list + [self.gp_dim + self.gene_dim]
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
