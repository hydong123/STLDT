import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.utils.data import DataLoader, Dataset
import numpy as np
from collections import OrderedDict
from copy import deepcopy
from glob import glob
import argparse
import logging
import os
import random
import pandas as pd
from time import time

from ddt_model import DDT
import sys
sys.path.append('/home/zhaohui/gdsim/VAE_DiT')
from DiT import create_diffusion

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    device = next(model.parameters()).device
    for name, param in model_params.items():
        ema_params[name] = ema_params[name].to(device)
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)

def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag

def create_logger(logging_dir):
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    return logging.getLogger(__name__)

class STDataset(Dataset):
    def __init__(self, z_csv: str, label_num_file: str): # ❌ 移除了 coord_file 参数
        # 加载潜在表示 Z
        z_df = pd.read_csv(z_csv, index_col=0)
        self.z = z_df.to_numpy(np.float32)
        self.N = self.z.shape[0]
        
        # ❌ 已完全剥离读取空间位置坐标的逻辑

        # 读取原始标签
        lab = pd.read_csv(label_num_file, sep=None, engine="python")
        col = 'label' if 'label' in lab.columns else lab.columns[0]
        labels = pd.to_numeric(lab[col], errors='raise').astype(int).to_numpy()
        self.y = labels.astype(np.int64)

    def __len__(self): 
        return self.N
    
    def _to_4x8x8(self, row_vec: np.ndarray) -> torch.Tensor:
        x = row_vec.reshape(4, 8, 8)
        return torch.from_numpy(x).float()

    def __getitem__(self, idx):
        # ❌ 移除了坐标的返回
        return self._to_4x8x8(self.z[idx]), self.y[idx]

def main(args):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)

    # 1. 目录初始化
    os.makedirs(args.results_dir, exist_ok=True)
    exp_id = len(glob(f"{args.results_dir}/*"))
    exp_dir = f"{args.results_dir}/{exp_id:03d}"
    ckpt_dir = f"{exp_dir}/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = create_logger(exp_dir)

    # 2. 数据准备
    ds = STDataset(args.z_csv, args.label_num_file)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    
    # 3. 创建模型
    model = DDT(
        input_size=8,
        in_channels=4,
        num_classes=args.num_classes,
        learn_sigma=True
    ).to(device)
    
    ema = deepcopy(model).to(device) 
    requires_grad(ema, False)
    diffusion = create_diffusion(timestep_respacing="")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)

    # ❌ 移除了复制坐标极值到 Buffer 的代码

    update_ema(ema, model, decay=0)
    model.train(); ema.eval()

    logger.info(f"Training started. Real Classes: {args.num_classes}, Mask Ratio: 0.1")
    
    train_steps = 0
    start_time = time()
    
    # --- 核心训练循环 ---
    for epoch in range(args.epochs):
        for z, y in dl: # ❌ 移除了 coords
            z, y = z.to(device), y.to(device)
        
            # 1. 动态掩码生成：完美保留 10% 随机标签置空支持无条件引导
            mask = torch.rand(y.shape[0], device=device) < 0.1
            y_masked = torch.where(mask, torch.tensor(args.num_classes, device=device), y)
        
            # 2. 条件构建
            t = torch.randint(0, diffusion.num_timesteps, (z.shape[0],), device=device)
            # ❌ 已剔除 coords 条件
            model_kwargs = dict(y=y_masked)
        
            # 3. 损失计算与优化
            loss_dict = diffusion.training_losses(model, z, t, model_kwargs)
            loss = loss_dict["loss"].mean()
        
            # 反向传播
            opt.zero_grad()
            loss.backward()
            opt.step()
            update_ema(ema, model)

            train_steps += 1
            if train_steps % args.log_every == 0:
                torch.cuda.synchronize()
                logger.info(f"(step={train_steps:07d}) Loss: {loss.item():.4f}")
                
        if (epoch + 1) % args.ckpt_every == 0:
            ckpt = {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "epoch": epoch + 1,
                "num_classes": args.num_classes # 15
                # ❌ 已移除极值坐标存储
            }
            path = f"{ckpt_dir}/epoch_{epoch+1:04d}.pt"
            torch.save(ckpt, path)
            logger.info(f"Saved ckpt: {path}")

    logger.info("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--z_csv", type=str, required=True)
    parser.add_argument("--label_num_file", type=str, required=True)
    # ❌ 移除了 --coord_file 解析器选项
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=15)
    main(parser.parse_args())