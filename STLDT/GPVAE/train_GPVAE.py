import argparse
import os
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
from sccube_GPVAE import VAE, preprocessing_matrix_noselectgene, set_seed, preprocessing_matrix, preprocessing_matrix_nolog1p,preprocessing_matrix_noselectgene_nolog1p
# from I_PID import PIDControl  # 你的文件里可能是这个名字；若不同请改为实际类名
from collections import deque


def load_coords_no_index(coords_path: str, xcol: str = "x", ycol: str = "y"):
    """坐标文件只有两列(x,y)、无行名，按顺序对齐；自动嗅探分隔符。"""
    df = pd.read_csv(coords_path, sep=None, engine="python")
    cols = {c.lower(): c for c in df.columns}
    if xcol.lower() not in cols or ycol.lower() not in cols:
        raise ValueError(f"坐标需要包含列 {xcol},{ycol}；实际列：{list(df.columns)}")
    return df[[cols[xcol.lower()], cols[ycol.lower()]]].to_numpy(np.float32)  # [N,2]

def make_grid_inducing_points(pos_np: np.ndarray, steps: int, device: str, dtype: torch.dtype):
    """按坐标范围生成 steps×steps 网格作为诱导点。"""
    xmin, ymin = pos_np.min(axis=0).astype(float)
    xmax, ymax = pos_np.max(axis=0).astype(float)
    xs = np.linspace(xmin, xmax, steps)
    ys = np.linspace(ymin, ymax, steps)
    pts = np.array([(xi, yi) for xi in xs for yi in ys], dtype=np.float32)
    return torch.tensor(pts, dtype=dtype, device=device)  # [M,2]


def build_dataloader(X, POS, batch_size=512, shuffle=True, num_workers=0):
    """将 [N_cells, N_genes] 的表达矩阵封装成 DataLoader"""
    ds = TensorDataset(X, POS)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                    num_workers=num_workers, pin_memory=True)
    return dl


# def train_one_epoch(model, dl, optimizer, device, pid, target_KL, kl_queue):
def train_one_epoch(model, dl, optimizer, device, beta):
    model.train()
    total_loss_sum = 0.0
    recon_sum = 0.0
    kl_sum = 0.0
    n_samples = 0
    # cur_beta = getattr(pid, "W_k1", 1.0)  # 当前beta，便于打印

    for (xb, pb) in dl:
        xb = xb.to(device, non_blocking=True)
        pb = pb.to(device, non_blocking=True)
        
        x_hat, kl_gene, kl_gp, _z = model(xb, pos =pb)
        
        recon = F.mse_loss(x_hat, xb, reduction="mean")
        
        kl_gene_mean = kl_gene
        # 12.9之前的代码
        kl_gp_mean = kl_gp / xb.size(0)
        # gemini修改之后的代码
        # kl_gp_mean = kl_gp / (xb.size(0) * model.gp_dim)
        kl_total = kl_gene_mean + kl_gp_mean
        
        # —— PID 动态beta：对 KL 做滑动平均再对齐目标KL
        # kl_queue.append(kl_total.item())
        # avg_KL = float(np.mean(kl_queue))
        # cur_beta, _ = pid.pid(target_KL, avg_KL)  # ← 关键：目标KL vs 当前KL平均
        
        # loss = recon + cur_beta * kl_total
        loss = recon + beta * kl_total

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = xb.size(0)
        n_samples += bs
        total_loss_sum += loss.item() * bs
        recon_sum += recon.item() * bs
        kl_sum += (kl_gene + kl_gp).item() * bs

    # return (total_loss_sum / n_samples,
    #         recon_sum / n_samples,
    #         kl_sum / n_samples,
    #         pid.beta)
    return (total_loss_sum / n_samples,
            recon_sum / n_samples,
            kl_sum / n_samples)


@torch.no_grad()
def eval_recon(model, dl, device, kl_gp_scale = 1.0):
    model.eval()
    total = 0.0
    for (xb, pb) in dl:
        xb = xb.to(device, non_blocking=True)
        pb = pb.to(device, non_blocking=True)
        x_hat, _kl_gene, _kl_gp, _z = model(xb, pos=pb)
        recon = F.mse_loss(x_hat, xb, reduction="mean")
        total += recon.item() * xb.size(0)
    return total / len(dl.dataset)


def save_checkpoint(path, model, optimizer, epoch, best, best_sd, args, extra: dict = None):
    
    # 提取当前的 encoder 状态
    # 新增3.18
    cur_encoder_sd = {k.replace("encoder.", "", 1): v 
                    for k, v in model.state_dict().items() 
                    if k.startswith("encoder.")}
    
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_metric": best,
        "best_state_dict": best_sd,
        "args": vars(args),
        # 随机数状态（可选但推荐）
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
        }
    }
    if extra:
        ckpt.update(extra)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(ckpt, path)
    print(f"[CKPT] Saved checkpoint to: {path}")


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    print(f"[CKPT] Loading checkpoint from: {path}")
    ckpt = torch.load(path, map_location=map_location)

    # 恢复模型
    model.load_state_dict(ckpt["model_state"])

    # 恢复优化器（可选）
    if (optimizer is not None) and ("optimizer_state" in ckpt) and (ckpt["optimizer_state"] is not None):
        optimizer.load_state_dict(ckpt["optimizer_state"])

    # 恢复随机数（可选）
    rng = ckpt.get("rng_state", None)
    if rng is not None:
        torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])

    start_epoch = ckpt.get("epoch", 0) + 1  # 从下一轮继续
    best = ckpt.get("best_metric", float("inf"))
    best_sd = ckpt.get("best_state_dict", None)
    print(f"[CKPT] Resumed at epoch={start_epoch}, best_metric={best:.6f}")

    return start_epoch, best, best_sd


@torch.no_grad()
def export_all_z(model, X, POS, batch_size, device):
    """导出每个细胞对应的潜在向量 z（采样后）。注意 shuffle=False 保证与输入顺序对齐。"""
    model.eval()
    dl = DataLoader(TensorDataset(X, POS), batch_size=batch_size, shuffle=False)
    Z = []
    for (xb, pb) in dl:
        xb = xb.to(device, non_blocking=True)
        pb = pb.to(device, non_blocking=True)
        _xhat, _kl_gene, _kl_gp, z = model(xb, pos=pb)
        Z.append(z.cpu())
    return torch.cat(Z, dim=0)  # [N_cells, ge_dim + gene_dim]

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
    def __init__(self, patience=10, min_delta=0.0, pcc_threshold=0.9, pcc_change_threshold=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.pcc_threshold = pcc_threshold
        self.pcc_change_threshold = pcc_change_threshold
        self.best_loss = float('inf')
        self.epochs_without_improvement = 0
        self.best_pcc = 0.0
        self.last_pcc = 0.0

    def check_early_stop(self, pcc):
        # if mse_loss < self.best_loss - self.min_delta:  # 如果MSE损失有显著下降
        #     self.best_loss = mse_loss
        #     self.epochs_without_improvement = 0  # 重置容忍轮数
        # else:
        #     self.epochs_without_improvement += 1  # 如果没有改善
        
        # 检查PCC是否满足提前停止条件
        if pcc > self.pcc_threshold and abs(pcc - self.last_pcc) < self.pcc_change_threshold:
            print(f"Stopping early due to PCC > {self.pcc_threshold} and small change ({pcc - self.last_pcc:.5f})")
            return True
        
        self.last_pcc = pcc  # 更新上次的PCC
        
        # 如果损失没有改善且PCC没有显著变化，则判断是否停止训练
        if self.epochs_without_improvement >= self.patience:
            return True
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="输入表达矩阵CSV（行=cell，列=gene）")
    parser.add_argument("--coords", type=str, required=True, help="空间坐标CSV（两列x,y，无行名）")
    parser.add_argument("--xcol", type=str, default="x")
    parser.add_argument("--ycol", type=str, default="y")

    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    # Z的维度
    parser.add_argument("--gp_dim", type=int, default=256)
    parser.add_argument("--gene_dim", type=int, default=768)
    parser.add_argument("--hidden_list",type=lambda s: [int(x) for x in s.strip("[]").split(",")],default=[2048, 1024, 512])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--beta", type=float, default=1.0, help="KL 权重 β")
    
    parser.add_argument("--grid_steps", type=int, default=6, help="诱导点网格密度 steps×steps")
    # 在参数区增加一行
    parser.add_argument("--kl_target_per_dim", type=float, default=1.0,
                        help="每个 latent 维度的目标 KL 值（等价于旧代码里的 KL_loss）")
    # 输出
    parser.add_argument("--save_model", type=str, default="data/mouse_brain/vae_best.pt", help="保存完整 VAE 的路径")
    # 在 main() 的 parser 部分增加
    # 新增3.18
    parser.add_argument("--save_encoder", type=str, default="data/mouse_brain/encoder.pt", help="保存 encoder 的 state_dict")
    # ---
    parser.add_argument("--save_decoder", type=str, default="data/mouse_brain/decoder.pt", help="保存 decoder 的 state_dict")
    parser.add_argument("--save_decoder_cfg", type=str, default="data/mouse_brain/decoder_cfg.pt", help="保存 decoder 的结构配置")
    parser.add_argument("--export_z", type=str, default="data/mouse_brain/z_latent.csv", help="导出训练集的 z（CSV 文件）")
    parser.add_argument("--save_xhat", type=str, default="data/mouse_brain/x_hat_from_z.csv", help="保存 x_hat (log1p 空间) 的 CSV")
    parser.add_argument("--save_genes", type=str, default="data/mouse_brain/selected_genes.csv", help="保存采样到的基因名 CSV")
    
    # 保存checkpoint
    parser.add_argument("--ckpt_dir", type=str, default=None, help="checkpoint 输出目录（若设定，每 N 轮保存一次）")
    parser.add_argument("--save_every", type=int, default=50, help="每多少个 epoch 保存一个 checkpoint")
    parser.add_argument("--resume_from", type=str, default=None, help="从给定 checkpoint 恢复训练（.pt 文件路径）")


    args = parser.parse_args()
    

    # 确保输出目录存在
    for p in [args.save_model, args.save_decoder, args.save_decoder_cfg, args.export_z, args.save_xhat, args.save_genes]:
        os.makedirs(os.path.dirname(p), exist_ok=True)

    set_seed(42)

    # 1) 预处理（按需 normalize_total+log1p） & 基因采样
    # X, gene_names = preprocessing_matrix_noselectgene_nolog1p(args.csv, type="raw")
    X, gene_names = preprocessing_matrix(args.csv, type="raw")
    E = X.shape[1]
    
    # 2) 读取坐标（无行名、顺序对齐）
    coords_np = load_coords_no_index(args.coords, xcol=args.xcol, ycol=args.ycol)  # [N,2]
    if coords_np.shape[0] != X.shape[0]:
        raise ValueError(f"坐标行数({coords_np.shape[0]}) 与 细胞数({X.shape[0]}) 不一致（要求顺序对齐）")
    POS = torch.from_numpy(coords_np)

    # 3) DataLoader
    dl = build_dataloader(X, POS, batch_size=args.batch_size, shuffle=True)

    # 4) 构建 VAE
    hidden_list = args.hidden_list
    inducing = make_grid_inducing_points(coords_np, steps=args.grid_steps, device=args.device, dtype=torch.float32)
    
    model = VAE(
        input_size=E, 
        hidden_size_list=hidden_list, 
        gp_dim = args.gp_dim,
        gene_dim = args.gene_dim,
        initial_inducing_points=inducing,
        fixed_inducing_points=True,
        fixed_gp_params=False,
        kernel_scale=20.0,
        N_train=X.shape[0],
        dtype=torch.float32,
        device=args.device
        ).to(args.device)

    # 4) 优化器
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    
    # —— 检查 ckpt 目录
    if args.ckpt_dir is not None:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        
    early_stopping = EarlyStopping(patience=10, min_delta=0.0001, pcc_threshold=0.95, pcc_change_threshold=0.001)
    
    best = float("inf")
    best_sd = None
    start_epoch = 1
    
    # —— 断点续训
    if args.resume_from is not None and os.path.isfile(args.resume_from):
        start_epoch, best, best_sd = load_checkpoint(args.resume_from, model, optimizer, map_location="cpu")
        model.to(args.device)
    
    latent_dim = args.gp_dim + args.gene_dim
    target_KL = args.kl_target_per_dim * latent_dim  # 目标KL = 每维目标 × 潜在总维度
    
    # —— 训练循环（支持 resume）
    try:
    #     pid = PIDControl(
    #         Kp=0.01, Ki=-0.005,
    #         init_beta=1.0,
    #         min_beta=1.0, max_beta=25.0
    #     )
    #     kl_queue = deque(maxlen=10)
    
    #     for ep in range(start_epoch, args.epochs + 1):
    #         tr_total, tr_recon, tr_kl, cur_beta = train_one_epoch(model, dl, optimizer, args.device, pid=pid, target_KL=target_KL, kl_queue=kl_queue)
    #         print(f"Epoch {ep:4d}/{args.epochs}  total={tr_total:.6f}  recon={tr_recon:.6f}  kl={tr_kl:.6f}  beta={cur_beta:.3f}")
        for ep in range(start_epoch, args.epochs + 1):
            tr_total, tr_recon, tr_kl = train_one_epoch(model, dl, optimizer, args.device, beta=args.beta)
            print(f"Epoch {ep:4d}/{args.epochs}  total={tr_total:.6f}  recon={tr_recon:.6f}  kl={tr_kl:.6f}")
            
            if ep % 10 == 0:
                # 计算MSE损失
                mse_loss = tr_recon
                reconstructed_data, _, _, _ = model(X, pos=POS)
                pcc = compute_pcc(reconstructed_data, X, args.device)  # 计算PCC
                print(f"PCC at Epoch {ep}: {pcc:.6f}")

                # 检查是否提前停止
                if early_stopping.check_early_stop(pcc):
                    print(f"Early stopping at epoch {ep}")
                    break
            if tr_total < best:
                best = tr_total
                best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

            if args.ckpt_dir is not None and (ep % args.save_every == 0 or ep == args.epochs):
                ckpt_path = os.path.join(args.ckpt_dir, f"ckpt_epoch_{ep}.pt")
                save_checkpoint(ckpt_path, model, optimizer, ep, best, best_sd, args, extra={"note": "periodic checkpoint"})

    except KeyboardInterrupt:
        if args.ckpt_dir is not None:
            ckpt_path = os.path.join(args.ckpt_dir, f"ckpt_interrupted_epoch_{ep}.pt")
            save_checkpoint(
                ckpt_path, model, optimizer, ep, best, best_sd, args,
                extra={"note": "interrupted by user"}
            )
        print("\n[CKPT] Training interrupted by user. Checkpoint saved.")
        return
    
    print(f"Training finished. Best validation loss: {best:.6f}")

    # 6) 保存整份 VAE（含基因名及结构）
    torch.save({
        "state_dict": best_sd if best_sd is not None else model.state_dict(),
        "input_size": E,
        "hidden_list": hidden_list,
        "gp_dim": args.gp_dim,
        "gene_dim": args.gene_dim,
        "genes": gene_names
    }, args.save_model)
    print(f"[OK] Saved full VAE to: {args.save_model}")

    # 7) 保存：仅解码器权重 + 结构配置（供推理/扩散阶段独立使用）
    
    # 获取最佳状态字典
    # 新增3.18
    final_sd = best_sd if best_sd is not None else model.state_dict()

    # --- 新增：保存编码器权重 ---
    encoder_state = {k.replace("encoder.", "", 1): v 
                    for k, v in final_sd.items() 
                    if k.startswith("encoder.")}
    
    torch.save(encoder_state, args.save_encoder)
    print(f"[OK] Saved encoder weights to: {args.save_encoder}")
    # -------------------------------------------------------
    
    decoder_state = {k.replace("decoder.", "", 1): v
                    for k, v in (best_sd if best_sd is not None else model.state_dict()).items()
                    if k.startswith("decoder.")}
    torch.save(decoder_state, args.save_decoder)
    torch.save({
        "input_size": E,
        "hidden_list": hidden_list,
        "gp_dim": args.gp_dim,
        "gene_dim": args.gene_dim
    }, args.save_decoder_cfg)
    print(f"[OK] Saved decoder weights to: {args.save_decoder}")
    print(f"[OK] Saved decoder config to:  {args.save_decoder_cfg}")

    # 8) 导出训练集对应的 z → CSV（采样后）
    Z = export_all_z(model, X, POS, batch_size=args.batch_size, device=args.device)  # [N_cells, gp_dim+gene_dim]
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
    gp_dim=args.gp_dim
    gene_dim = args.gene_dim
    with torch.no_grad():
        for i in range(0, Z.shape[0], bs):
            z_gene_batch = Z[i:i+bs].to(args.device)
            xhat_list.append(model.decode(z_gene_batch).cpu())
    x_hat = torch.cat(xhat_list, dim=0).numpy()  # [N_cells, E]

    df_xhat = pd.DataFrame(x_hat,
                           # index=df_z.index,        # 与 z 的行索引一致
                           index = [f"cell_{i}" for i in range(Z.shape[0])],
                           columns=gene_names)      # 列名=采样到的基因
    df_xhat.to_csv(args.save_xhat)
    print(f"[OK] Saved decoded x_hat (log1p space) to: {args.save_xhat}  shape={x_hat.shape}")


if __name__ == "__main__":
    main()
