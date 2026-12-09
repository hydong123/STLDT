import os, sys, argparse
import numpy as np
import pandas as pd
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from ddt_model import DDT
from download import find_model

sys.path.append('/home/zhaohui/gdsim/VAE_DiT')
from DiT import create_diffusion

def main(args):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_grad_enabled(False)
    
    # ---- 1. 加载 Checkpoint ----
    ckpt_path = args.ckpt
    assert os.path.isfile(ckpt_path), f"找不到 Checkpoint: {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    
    # ❌ 已完全删除对坐标极值提取的验证

    # ---- 2. 初始化模型 ----
    model = DDT(input_size=args.latent_size, num_classes=args.num_classes).to(device)
    state_dict = find_model(args.ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    diffusion = create_diffusion(str(args.num_sampling_steps))

    # ---- 3. 加载全量细胞名称 ----
    df_full = pd.read_csv(args.z_full_csv, index_col=0)
    full_cells = df_full.index.tolist()
    n_total = len(full_cells)
    print(f"[INFO] 采样目标总规模: {n_total} spots")

    # ---- 4. 构造完整标签条件 ----
    labels_df = pd.read_csv(args.label_num_file, sep=None, engine="python")
    raw_series = labels_df['label'] if 'label' in labels_df.columns else labels_df.iloc[:, 0]
    final_labels = pd.to_numeric(raw_series, errors="raise").astype(int).values
    
    if len(final_labels) != n_total:
        raise ValueError(f"标签行数({len(final_labels)})与细胞数({n_total})不匹配！")

    # ❌ 已彻底删除步骤 5：准备和归一化空间物理坐标的代码

    # ---- 5. 分批采样 ----
    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "z_samples_full.csv")
    if os.path.exists(out_csv):
        os.remove(out_csv)

    header_written = False
    print(f"[START] 开始采样生成...")
    
    with torch.inference_mode():
        for start in range(0, n_total, args.batch_size):
            end = min(start + args.batch_size, n_total)
            n = end - start

            # 潜空间噪声初始化
            z = torch.randn(n, 4, args.latent_size, args.latent_size, device=device)
            # 对应的标签
            y = torch.tensor(final_labels[start:end], device=device, dtype=torch.long)
            
            # ❌ 已移除 c_batch 坐标变量

            # 仅使用标签 y 作为推理条件进行扩散反向采样
            samples = diffusion.p_sample_loop(
                model.forward,
                z.shape, z,
                clip_denoised=False,
                model_kwargs={"y": y}, # ❌ 移除了 "coords"
                progress=True,
                device=device
            )

            # 打平潜空间维度并保存
            samples_final = samples.flatten(start_dim=1).detach().cpu().numpy()

            df_batch = pd.DataFrame(
                samples_final, 
                index=full_cells[start:end], 
                columns=[f"z_{i}" for i in range(samples_final.shape[1])]
            )
            
            df_batch.to_csv(out_csv, mode='a', header=not header_written, index=True)
            header_written = True

            torch.cuda.empty_cache()
            print(f"[OK] 已完成区间: {start}..{end-1}")

    print(f"[DONE] 全量采样完成！最终结果保存在: {out_csv}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--z_full_csv", type=str, required=True, help="全量细胞对应的Z矩阵模板（仅用于获取Index）")
    p.add_argument("--label_num_file", type=str, required=True, help="全量原始标签文件")
    # ❌ 已从命令行参数中移除 --coord_file
    p.add_argument("--ckpt", type=str, required=True, help="模型权重路径")
    p.add_argument("--num-classes", type=int, default=15, help="真实类别数")
    p.add_argument("--out_dir", type=str, default="DDT_full_results")
    p.add_argument("--num-sampling-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--latent-size", type=int, default=8)
    main(p.parse_args())