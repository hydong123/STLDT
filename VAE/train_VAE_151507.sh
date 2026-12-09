# 输入数据（原始格式 = 细胞x基因）
CSV_PATH="/home/zhaohui/gdsim/VAE_DiT/data/DLPFC/151507/151507_raw.csv"

# 超参数
DATA_TYPE="raw"
EPOCHS=3000
LATENT=256
BATCH_SIZE=256
DEVICE="cuda:1"
DROPOUT=0

# 输出文件名
OUTDIR="/home/zhaohui/gdsim/VAE_DiT/data/DLPFC/151507/VAE/VAE_z_latent_256_raw"

SAVE_MODEL="$OUTDIR/vae_best.pt"
SAVE_DECODER="$OUTDIR/decoder.pt"
SAVE_DECODER_CFG="$OUTDIR/decoder_cfg.pt"
EXPORT_Z="$OUTDIR/z_latent.csv"
SAVE_XHAT="$OUTDIR/x_hat_from_z.csv"
SAVE_GENES="$OUTDIR/selected_genes.csv"

# 运行训练脚本
python train_VAE.py \
    --csv ${CSV_PATH} \
    --data_type ${DATA_TYPE} \
    --epochs ${EPOCHS} \
    --latent ${LATENT} \
    --dropout ${DROPOUT} \
    --batch_size ${BATCH_SIZE} \
    --device ${DEVICE} \
    --save_model ${SAVE_MODEL} \
    --save_decoder ${SAVE_DECODER} \
    --save_decoder_cfg ${SAVE_DECODER_CFG} \
    --export_z ${EXPORT_Z} \
    --save_xhat ${SAVE_XHAT} \
    --save_genes ${SAVE_GENES}
