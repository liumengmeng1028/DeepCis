import random
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info
import numpy as np
from tqdm import tqdm
from concat_model.model_concat_32_global_add_hic import Model
import matplotlib.pyplot as plt
import torch.cuda.amp as amp
from torch.utils.tensorboard import SummaryWriter
import logging
import os
from datetime import datetime
import glob
import re
from collections import defaultdict
from scipy.stats import pearsonr
import h5py
from sklearn.metrics import mean_squared_error, mean_absolute_error
import time
import gc

def set_seed(seed=666):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 保证 cudnn 可复现（性能稍低）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class GenomeDataset(Dataset):
    def __init__(self, merged_hdf5_path, zero_cols=None):
        self.hdf5_path = merged_hdf5_path
        self.zero_cols = zero_cols
        self.file_handle = None

        # 加载所有 key（group 名），如 GM12878_ENSG00000111111
        with h5py.File(self.hdf5_path, 'r') as f:
            self.keys = list(f.keys())

    def __len__(self):
        return len(self.keys)

    def _get_file_handle(self):
        if self.file_handle is None:
            worker_info = get_worker_info()
            if worker_info is None:
                self.file_handle = h5py.File(self.hdf5_path, 'r')
            else:
                # 多进程下独立打开
                self.file_handle = h5py.File(self.hdf5_path, 'r', swmr=True)
        return self.file_handle

    def __getitem__(self, idx):
        f = self._get_file_handle()
        key = self.keys[idx]

        group = f[key]
        data_dict = {k: np.array(group[k]) for k in group.keys()}

        e_feature = np.nan_to_num(data_dict['E_feature'], nan=0.0)
        if self.zero_cols is not None:
            for col in self.zero_cols:
                e_feature[:, :, col] = 0.0

        return {
            'E_base': torch.from_numpy(data_dict['E_base']).long(),
            'E_feature': torch.from_numpy(e_feature).float(),
            'E_hic': torch.from_numpy(data_dict['E_hic']).float(),
            'E_pos': torch.from_numpy(data_dict['E_pos']).long(),
            'G_pos': torch.from_numpy(data_dict['G_pos']).long().squeeze(),
            'G_gpos': torch.from_numpy(data_dict['G_gpos']).long().unsqueeze(0),
            'tpm': torch.from_numpy(np.log1p(data_dict['tpm'])).float().squeeze(),
            'E_mask': torch.from_numpy(data_dict['E_mask']).bool(),
        }


# 获取数据加载器
def get_data_loader(merged_h5_path, batch_size=4, shuffle=True, drop_last=True):
    dataset = GenomeDataset(merged_h5_path, zero_cols=None)
    print(f"Dataset length: {len(dataset)}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        drop_last=drop_last
    )

# 训练函数
def train_model(model, train_loader, val_loader=None, test_loader=None, config=None, pretrained_weights=None, resume_checkpoint=None):
    set_seed(config.get("seed", 666))

    # 初始化日志系统
    timestamp = config.get("timestamp", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(config['log_dir'], exist_ok=True)
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    logging.basicConfig(
        level=config['log_level'],
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(f"{config['log_dir']}/train_{timestamp}.log"),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info("Training configuration: %s", "\n".join([f"{k}:{v}" for k, v in config.items()]))

    # 计算warmup总步数
    warmup_steps = config['warmup_epochs'] * len(train_loader)
    logger.info(f"Warmup配置: {config['warmup_epochs']}个epoch ({warmup_steps}步)")

    criterion = torch.nn.MSELoss()
    # criterion = torch.nn.PoissonNLLLoss()
    scaler = amp.GradScaler()

    # 设备配置
    device = torch.device(config["device"])
    model = model.to(device)
    # if torch.cuda.device_count() > 1:
    #     print(f"Using {torch.cuda.device_count()} GPUs")
    #     model = torch.nn.DataParallel(model)

    # 微调1：加载预训练权重
    if pretrained_weights:
        logger.info(f"Loading pretrained weights from {pretrained_weights}")
        pretrained = torch.load(pretrained_weights, map_location='cpu')
        pretrained = pretrained.get('state_dict', pretrained)

        print("当前模型参数名:", [k for k in model.state_dict() if "embed_feature" in k])
        print("预训练参数名:", [k for k in pretrained if "embed_feature" in k or "chipseq" in k])

        # # 去除 module. 前缀
        pretrained = {k.replace("module.", "").replace("embed_chipseq", "embed_feature"): v for k, v in pretrained.items()}
        # pretrained = {k.replace("embed_chipseq", "embed_feature"): v for k, v in pretrained.items()}
        # 获取模型参数
        model_dict = model.state_dict()

        # 过滤匹配参数
        compatible_dict = {}
        for k, v in pretrained.items():
            if k in model_dict and v.shape == model_dict[k].shape:
                compatible_dict[k] = v
            else:
                logger.warning(f"Skipped incompatible: {k}" if k in model_dict else f"Ignored unknown: {k}")

        # 初始化未匹配的参数层
        missing_keys = [k for k in model_dict if k not in compatible_dict]
        if missing_keys:
            logger.info(f"Initializing new parameters: {missing_keys}")
            for k in missing_keys:
                param = model_dict[k]
                param_name = k.lower()

                ndim = param.dim()
                shape = param.shape

                if ndim == 1: # 处理一维参数（LayerNorm/Embedding等）
                    if 'norm' in param_name:
                        if 'weight' in param_name:
                            torch.nn.init.ones_(param)
                            init_method = 'ones'
                        elif 'bias' in param_name:
                            torch.nn.init.zeros_(param)
                            init_method = 'zeros'
                        else:
                            torch.nn.init.uniform_(param)
                            init_method = 'uniform'
                    elif 'embed' in param_name:
                        torch.nn.init.normal_(param, mean=0, std=0.02)
                        init_method = 'normal(0, 0.02)'
                    else:
                        torch.nn.init.constant_(param, 0.0)
                        init_method = 'zeros'
                elif ndim >= 2:  # 处理多维参数
                    if 'conv' in param_name:
                        if 'weight' in param_name:
                            torch.nn.init.kaiming_normal_(param, nonlinearity='relu')
                            init_method = 'kaiming_normal'
                        else:
                            torch.nn.init.zeros_(param)
                            init_method = 'zeros'
                    elif 'linear' in param_name or 'fc' in param_name:
                        if 'weight' in param_name:
                            torch.nn.init.xavier_normal_(param)
                            init_method = "xavier_normal"
                        else:
                            torch.nn.init.zeros_(param)
                            init_method = "zeros"
                    elif 'attn' in param_name or 'attention' in param_name:
                        if 'weight' in param_name:
                            torch.nn.init.xavier_uniform_(param)
                            init_method = "xavier_uniform"
                        else:
                            torch.nn.init.zeros_(param)
                            init_method = "zeros"
                    else:  # 默认初始化
                        torch.nn.init.xavier_uniform_(param)
                        init_method = "xavier_uniform"
                else:  # 异常维度处理
                    raise ValueError(f"Unhandled parameter dimension {ndim} for {k}")
                logger.debug(f"Initialized {k} ({shape}) with {init_method}")


        # 加载参数并保持所有参数可训练
        model.load_state_dict(compatible_dict, strict=False)
        logger.info(f"Loaded {len(compatible_dict)} / {len(model_dict)} parameters")

        logger.info("\nFreezing layers:")
        for name, param in model.named_parameters():
            if any(p in name for p in config['freeze_patterns']):
                param.requires_grad = False
                logger.debug(f"Frozen: {name}")
            else:
                param.requires_grad = True
                logger.debug(f"Trainable: {name}")

    optimizer = torch.optim.AdamW( model.parameters(), lr=config['lr'], weight_decay=0.0001, betas=config["betas"])

    # 动态学习率调整
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)

    # 初始化训练状态变量
    start_epoch = 0
    global_step = 0
    best_loss = float('inf')
    best_corr = -1.0
    patience_counter = 0

    history = {'train_loss': [], 'val_loss': []}

    if resume_checkpoint and os.path.isfile(resume_checkpoint):
        logger.info(f"Resuming training from checkpoint:{resume_checkpoint}")
        checkpoint = torch.load(resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        global_step = checkpoint['global_step']
        best_loss = checkpoint['best_loss']
        patience_counter = checkpoint['patience_counter']
        history = checkpoint['history']

    for epoch in range(start_epoch, config['epoch']):
        epoch_start_time = time.time()  # 记录开始时间
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} / {config["epoch"]}')

        for i, batch in enumerate(pbar):
            # Warmup学习率调整
            if global_step < warmup_steps:
                progress = global_step / warmup_steps
                current_lr = config['warmup_init_lr'] + (config['lr'] - config['warmup_init_lr']) * progress
                for param_group in optimizer.param_groups:
                    param_group['lr'] = current_lr

            inputs = {k: v.to(device) for k,v in batch.items() if k!= 'tpm'}
            targets = batch['tpm'].to(device)

            with amp.autocast():
                outputs = model(inputs)["tpm"]
                loss = criterion(outputs.squeeze(-1), targets)

            scaler.scale(loss).backward()
            # 梯度裁剪，防止梯度爆炸
            # torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
            # 优化器更新
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            # 记录训练过程
            step_loss = loss.item()
            epoch_loss += step_loss * targets.size(0)
            global_step += 1  # 更新全局步数

            pbar.set_postfix({
                'loss': step_loss,
                'lr': optimizer.param_groups[0]['lr']  # 显示当前学习率
            })

        # 计算本epoch平均损失
        train_loss = epoch_loss / len(train_loader.dataset)
        history['train_loss'].append(train_loss)
        # === Epoch 用时日志 ===
        epoch_time = time.time() - epoch_start_time
        logger.info(f"Epoch {epoch + 1} finished in {epoch_time:.2f} seconds.")
        # 验证
        val_loss, val_corr = evaluate_model(model, val_loader, criterion, device) if val_loader else (float('inf'), 0.0)
        history['val_loss'].append(val_loss)

        # 动态调整学习率（仅在warmup后）
        if global_step >= warmup_steps:
            scheduler.step(val_loss)

        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            best_corr = val_corr
            torch.save(model.state_dict(), config['save_path'])
            patience_counter = 0  # 损失降低，重置早停计数器
            logger.info(f"New best model found! Validation Loss: {best_loss:.4f} (Validation Correlation: {best_corr:.4f}). Model saved to {config['save_path']}")
            if test_loader:
                test_loss, test_corr = evaluate_model(model, test_loader, criterion=torch.nn.MSELoss(),
                                                      device=device,
                                                      compute_mse=True)
                logger.info(f"Test loss on best model: {test_loss:.4f} | Test Pearson Corr: {test_corr:.4f}")

        else:
            patience_counter += 1
            if patience_counter >= config['patience']:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

        logger.info(
            f"Epoch {epoch + 1} Summary | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Correlation: {val_corr:.4f} | Current Best Val Loss: {best_loss:.4f} | Early Stopping Patience: {patience_counter}/{config['patience']}")

        if config['checkpoint_interval'] > 0 and epoch % config['checkpoint_interval'] == 0:
            ckpt_path = os.path.join(config['checkpoint_dir'], f"checkpoint_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'global_step': global_step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_loss': best_loss,
                'patience_counter': patience_counter,
                'history': history
            }, ckpt_path)
            logger.info(f"Saved checkpoint to {ckpt_path}")

        # 每轮训练结束后清理内存
        torch.cuda.empty_cache()  # 清理 PyTorch 缓存
        gc.collect()  # 调用 Python 的垃圾回收器

    # 最后加载最佳模型
    model.load_state_dict(torch.load(config['save_path'], map_location=device))
    logger.info(f"Loaded best model from {config['save_path']}.")

    best_model_path = config['save_path']
    log_file_path = f"{config['log_dir']}/train_{timestamp}.log"
    logger.info(f"Training complete.Best model saved to: {best_model_path}")
    logger.info(f"Log file saved to:{log_file_path}")

    return model, history

# 验证评估函数
def evaluate_model(model, data_loader, criterion=None, device=None, compute_mse=False):

    model.eval()
    total_loss = 0.0
    all_targets = []
    all_outputs = []
    all_preds = []

    with torch.no_grad():
        for batch in data_loader:
            # 获取输入数据和目标
            inputs = {k: v.to(device) for k, v in batch.items() if k not in ['tpm', 'cell_type']}
            targets = batch['tpm'].to(device)

            # 模型输出
            outputs = model(inputs)["tpm"]

            # 计算损失（仅在验证集时需要）
            if criterion:
                loss = criterion(outputs.squeeze(-1), targets)
                total_loss += loss.item() * targets.size(0)

            # 保存预测值和目标值
            all_targets.extend(targets.cpu().numpy().ravel())  # 展平处理
            all_outputs.extend(outputs.cpu().numpy().ravel())  # 展平处理

    # 计算平均损失
    avg_loss = total_loss / len(data_loader.dataset) if criterion else None

    # 计算 Pearson 相关系数
    correlation, _ = pearsonr(np.asarray(all_targets, dtype=np.float32), np.asarray(all_outputs, dtype=np.float32))

    if compute_mse:
        # 计算 MSE（仅在测试集时需要）
        mse = mean_squared_error(all_targets, all_outputs)
        mae = mean_absolute_error(all_targets, all_outputs)
        print(f"Test MSE: {mse:.4f}")
        print(f"Test MAE: {mae:.4f}")
        print(f"Test Pearson Correlation: {correlation:.4f}")

        # 清理不再需要的变量和缓存
        del all_targets, all_outputs
        torch.cuda.empty_cache()  # 清理 GPU 内存缓存
        gc.collect()  # 调用 Python 垃圾回收

        return mse, correlation
    else:
        print(f"Validation Loss: {avg_loss:.4f}")
        print(f"Validation Pearson Correlation: {correlation:.4f}")

        # 清理不再需要的变量和缓存
        del all_targets, all_outputs
        torch.cuda.empty_cache()  # 清理 GPU 内存缓存
        gc.collect()  # 调用 Python 垃圾回收

        return avg_loss, correlation

# 主程序
if __name__ == "__main__":
    # 初始化模型
    model =Model()
    # 加载预训练权重（若从头训练可设为 None）
    PRETRAINED_WEIGHTS = "./work/checkpoints/chk.pth"
    # PRETRAINED_WEIGHTS = None

    train_paths = './work/sample_new/sample_overall_32_16_0707/merged_train_log_norm.h5'
    val_paths = './work/sample_new/sample_overall_32_16_0707/merged_valid_log_norm.h5'
    # test_paths = './work/sample_new/sample_overall_32_16_0707/merged_test_log_norm.h5'

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 训练配置
    train_config = {
        "epoch": 200,
        "batch_size": 32,
        "lr": 1e-4,
        "warmup_epochs": 0,
        "warmup_init_lr": 1e-8,
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "grad_clip": 1.0,
        "timestamp": timestamp,
        "save_path": "./work/checkpoints/best_model_concat_32_global_add_hic_pretrain.pth",
        "patience": 15,
        "log_dir": "./work/logs/concat_32_global_add_hic",
        "checkpoint_dir": "./work/checkpoints/concat_32_global_add_hic",
        "keep_checkpoints": 200,
        "checkpoint_interval": 1,  # 每隔多少epoch保存一次检查点
        "log_level": "INFO",  # 日志级别
        "betas": (0.9, 0.999),
        "freeze_patterns": ['embed_genome',]
    }

    print(train_paths)
    # 加载数据
    train_loader = get_data_loader(train_paths, batch_size=train_config['batch_size'], shuffle=True, drop_last=True)
    val_loader = get_data_loader(val_paths, batch_size=train_config['batch_size'], shuffle=False, drop_last=False)
    # test_loader = get_data_loader(test_paths, batch_size=train_config['batch_size'], shuffle=False, drop_last=False)

    # 开始训练
    best_model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        # test_loader=test_loader,
        config=train_config,
        pretrained_weights=PRETRAINED_WEIGHTS,
        # resume_checkpoint=RESUME_CHECKPOINT
    )
    # test_loss, test_corr = evaluate_model(
    #     best_model,
    #     test_loader,
    #     criterion=torch.nn.MSELoss(),
    #     device=torch.device(train_config['device']),
    #     compute_mse=True
    # )



