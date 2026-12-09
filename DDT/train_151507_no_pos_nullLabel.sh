#!/bin/bash

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0  # 确保你选择的GPU编号正确

# 定义默认的超参数
NUM_CLASSES=8
BATCH_SIZE=32
EPOCHS=1000
NUM_WORKERS=4
LOG_EVERY=100
CKPT_EVERY=500
SEED=42

# 传递命令行参数
# 根据实际路径替换
Z_CSV_PATH="/home/zhaohui/gdsim/VAE_DiT/data/DLPFC/151507/GPVAE_12_12/results_02_12_12/z_latent.csv"
LABEL_CSV_PATH="/home/zhaohui/gdsim/VAE_DiT/data/DLPFC/151507/151507_label_num_zero_based.txt"

# 💡 核心修改：建议修改输出目录名称，以区分包含坐标条件的旧模型结果
RESULTS_DIR="/home/zhaohui/gdsim/VAE_DiT/data/DLPFC/151507/GPVAE_12_12/DDT_train_no_pos_nullLabel"

# 运行训练脚本
python train_no_pos_nullLabel.py \
  --z_csv $Z_CSV_PATH \
  --label_num_file $LABEL_CSV_PATH \
  --results-dir $RESULTS_DIR \
  --num-classes $NUM_CLASSES \
  --epochs $EPOCHS \
  --batch-size $BATCH_SIZE \
  --num-workers $NUM_WORKERS \
  --log-every $LOG_EVERY \
  --ckpt-every $CKPT_EVERY \
  --seed $SEED