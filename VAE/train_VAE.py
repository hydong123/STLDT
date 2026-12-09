import argparse
import os
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np

from sccube_VAE import VAE, preprocessing_matrix_noselectgene, set_seed, preprocessing_matrix, preprocessing_matrix_nolog1p


def build_dataloader(X, batch_size=512, shuffle=True, num_workers=0):
    """将 [N_cells, N_genes] 的表达矩阵封装成 DataLoader"""
    ds = TensorDataset(X)  # 只有特征，无标签
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                    num_workers=num_workers, pin_memory=True)
    return dl


def train_one_epoch(model, dl, optimizer, device, beta = 1.0):
    model.train()
    total_loss_sum = 0.0
    recon_sum = 0.0
    kl_sum = 0.0
    n_samples = 0

    for (xb,) in dl:
        xb = xb.to(device, non_blocking=True)
        x_hat, kl, _z = model(xb, device)
        recon = F.mse_loss(x_hat, xb, reduction="mean")
        loss = recon + beta * kl

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = xb.size(0)
        n_samples += bs
        total_loss_sum += loss.item() * bs
        recon_sum += recon.item() * bs
        kl_sum += kl.item() * bs

    return (total_loss_sum / n_samples,
            recon_sum / n_samples,
            kl_sum / n_samples)


@torch.no_grad()
def eval_recon(model, dl, device):
    model.eval()
    total = 0.0
    for (xb,) in dl:
        xb = xb.to(device, non_blocking=True)
        x_hat, _kl, _z = model(xb, device)
        recon = F.mse_loss(x_hat, xb, reduction="mean")
        total += recon.item() * xb.size(0)
    return total / len(dl.dataset)


@torch.no_grad()
def export_all_z(model, X, batch_size, device):
    """导出每个细胞对应的潜在向量 z（采样后）。注意 shuffle=False 保证与输入顺序对齐。"""
    model.eval()
    dl = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=False)
    Z = []
    for (xb,) in dl:
        xb = xb.to(device, non_blocking=True)
        _xhat, _kl, z = model(xb, device)
        Z.append(z.cpu())
    return torch.cat(Z, dim=0)  # [N_cells, latent]
# 计算pcc
def compute_pcc(pred, target, device):
    """计算预测数据和真实数据之间的Pearson相关系数"""
    pred = pred.flatten().to(device)  # 确保预测值在同一设备上
    target = target.flatten().to(device)  # 确保真实值在同一设备上
    
    mean_pred = pred.mean()
    mean_target = target.mean()
    
    # 计算协方差和标准差
    covariance = torch.sum((pred - mean_pred) * (target - mean_target))
    std_pred = torch.sqrt(torch.sum((pred - mean_pred) ** 2))
    std_target = torch.sqrt(torch.sum((target - mean_target) ** 2))
    
    pcc = covariance / (std_pred * std_target)
    return pcc


class EarlyStopping:
    def __init__(self, patience=10, pcc_threshold=0.9, pcc_change_threshold=0.001):
        self.patience = patience
        self.pcc_threshold = pcc_threshold
        self.pcc_change_threshold = pcc_change_threshold
        self.best_loss = float('inf')
        self.epochs_without_improvement = 0
        self.best_pcc = 0.0
        self.last_pcc = 0.0

    def check_early_stop(self, pcc):
        
        # 检查PCC是否满足提前停止条件
        if pcc > self.pcc_threshold and abs(pcc - self.last_pcc) < self.pcc_change_threshold:
            print(f"Stopping early due to PCC > {self.pcc_threshold} and small change ({pcc - self.last_pcc:.5f})")
            return True
        self.last_pcc = pcc  # 更新上次的PCC
        
        if self.epochs_without_improvement >= self.patience:
            return True
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="输入表达矩阵CSV（行=基因，列=细胞）")
    parser.add_argument("--data_type", type=str, required=True, help="输入的数据是归一化之后的吗还是原始计数矩阵")
    # parser.add_argument("--nums_gene", type=int, default=12544, help="随机选取的基因数")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0)
    # Z的维度
    parser.add_argument("--latent", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--beta", type=float, default=10.0, help="KL 权重 β")

    # 输出
    parser.add_argument("--save_model", type=str, default="data/mouse_brain/vae_best.pt", help="保存完整 VAE 的路径")
    parser.add_argument("--save_decoder", type=str, default="data/mouse_brain/decoder.pt", help="保存 decoder 的 state_dict")
    parser.add_argument("--save_decoder_cfg", type=str, default="data/mouse_brain/decoder_cfg.pt", help="保存 decoder 的结构配置")
    parser.add_argument("--export_z", type=str, default="data/mouse_brain/z_latent.csv", help="导出训练集的 z（CSV 文件）")
    parser.add_argument("--save_xhat", type=str, default="data/mouse_brain/x_hat_from_z.csv", help="保存 x_hat (log1p 空间) 的 CSV")
    parser.add_argument("--save_genes", type=str, default="data/mouse_brain/selected_genes.csv", help="保存采样到的基因名 CSV")

    args = parser.parse_args()

    # 确保输出目录存在
    for p in [args.save_model, args.save_decoder, args.save_decoder_cfg, args.export_z, args.save_xhat, args.save_genes]:
        os.makedirs(os.path.dirname(p), exist_ok=True)

    set_seed(42)

    # 1) 预处理（按需 normalize_total+log1p） & 基因采样
    X, gene_names = preprocessing_matrix_nolog1p(args.csv, type="raw")
    E = X.shape[1]

    # 2) DataLoader
    dl = build_dataloader(X, batch_size=args.batch_size, shuffle=True)

    # 3) 构建 VAE（scCube 常用隐藏层）
    hidden_list = [2048, 1024, 512]
    model = VAE(
        embedding_size=E, 
        hidden_size_list=hidden_list, 
        dropout=args.dropout, 
        mid_hidden=args.latent).to(args.device)

    # 4) 优化器
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    
    early_stopping = EarlyStopping(patience=10, pcc_threshold=0.95, pcc_change_threshold=0.0001)

    # 5) 训练（每轮打印 total/recon/kl；保存最优）
    best = float("inf")
    dropout = args.dropout
    best_sd = None
    
    for ep in range(args.epochs):
        
        tr_total, tr_recon, tr_kl = train_one_epoch(model, dl, optimizer, args.device, beta=args.beta)
        print(f"Epoch {ep+1:4d}/{args.epochs}  total={tr_total:.6f}  recon={tr_recon:.6f}  kl={tr_kl:.6f}")

        if ep % 10 == 0:
                reconstructed_data, _, _ = model(X,args.device)
                pcc = compute_pcc(reconstructed_data, X, args.device)  # 计算PCC
                print(f"PCC at Epoch {ep}: {pcc:.6f}")
                # 检查是否提前停止
                if early_stopping.check_early_stop(pcc):
                    print(f"Early stopping at epoch {ep}")
                    break
        
        if tr_total < best:
            best = tr_total
            best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    # 6) 保存整份 VAE（含基因名及结构）
    torch.save({
        "state_dict": best_sd if best_sd is not None else model.state_dict(),
        "embedding_size": E,
        "hidden_list": hidden_list,
        "dropout":dropout,
        "latent": args.latent,
        "genes": gene_names
    }, args.save_model)
    print(f"[OK] Saved full VAE to: {args.save_model}")

    # 7) 保存：仅解码器权重 + 结构配置（供推理/扩散阶段独立使用）
    decoder_state = {k.replace("decoder.", "", 1): v
                    for k, v in (best_sd if best_sd is not None else model.state_dict()).items()
                    if k.startswith("decoder.")}
    torch.save(decoder_state, args.save_decoder)
    torch.save({
        "embedding_size": E,
        "hidden_list": hidden_list,
        "latent": args.latent
    }, args.save_decoder_cfg)
    print(f"[OK] Saved decoder weights to: {args.save_decoder}")
    print(f"[OK] Saved decoder config to:  {args.save_decoder_cfg}")

    # 8) 导出训练集对应的 z → CSV（采样后）
    Z = export_all_z(model, X, batch_size=args.batch_size, device=args.device)  # [N_cells, latent]
    df_z = pd.DataFrame(Z.numpy(),
                        index=[f"cell_{i}" for i in range(Z.shape[0])],
                        columns=[f"z_{j}" for j in range(Z.shape[1])])
    z_csv = args.export_z if args.export_z.endswith(".csv") else args.export_z + ".csv"
    df_z.to_csv(z_csv)
    print(f"[OK] Exported z to: {z_csv} with shape {tuple(Z.shape)}")

    # 9) 保存采样到的基因列表（列顺序与解码输出一致）
    pd.Series(gene_names).to_csv(args.save_genes, index=False, header=False)
    print(f"[OK] Saved selected genes to: {args.save_genes}")

    # 10) 将 z 解码成新的基因表达矩阵（log1p 空间）并保存
    model.load_state_dict(best_sd if best_sd is not None else model.state_dict())
    model.eval().to(args.device)

    xhat_list = []
    bs = args.batch_size
    with torch.no_grad():
        for i in range(0, Z.shape[0], bs):
            xhat_list.append(model.decode(Z[i:i+bs].to(args.device)).cpu())
    x_hat = torch.cat(xhat_list, dim=0).numpy()  # [N_cells, E]

    df_xhat = pd.DataFrame(
        x_hat,
        index=df_z.index,        # 与 z 的行索引一致
        columns=gene_names)      # 列名=采样到的基因
    df_xhat.to_csv(args.save_xhat)
    print(f"[OK] Saved decoded x_hat (log1p space) to: {args.save_xhat}  shape={x_hat.shape}")


if __name__ == "__main__":
    main()
