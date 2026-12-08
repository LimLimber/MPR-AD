# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.

import torch
import torch.nn as nn
from dataset import get_data_transforms, CustomImageFolder
import numpy as np
import random
import os
from torch.utils.data import DataLoader, ConcatDataset
from models.build import build_model
from dataset import MVTecDataset, RealIADDataset
import torch.backends.cudnn as cudnn
from utils import evaluation_batch, global_cosine_hm_percent, WarmCosineScheduler
from torch.nn import functional as F
from optimizers import StableAdamW
import copy
import logging
import config
from datetime import datetime
import argparse


def get_logger(name, save_path=None, level='INFO'):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))

    log_format = logging.Formatter('%(message)s')
    streamHandler = logging.StreamHandler()
    streamHandler.setFormatter(log_format)
    logger.addHandler(streamHandler)

    if not save_path is None:
        os.makedirs(save_path, exist_ok=True)
        fileHandler = logging.FileHandler(os.path.join(save_path, 'log.txt'))
        fileHandler.setFormatter(log_format)
        logger.addHandler(fileHandler)

    return logger

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_RealIAD_dataloader(item:str):
    data_transform, gt_transform = get_data_transforms(config.image_size, config.crop_size)
    root_path = config.data_path
    batch_size = config.batch_size
    train_data = RealIADDataset(root=root_path, category=item, transform=data_transform, gt_transform=gt_transform, phase='train')
    test_data = RealIADDataset(root=root_path, category=item, transform=data_transform, gt_transform=gt_transform, phase="test")
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=4)
    return train_dataloader, test_dataloader
    
def get_MVTec_dataloader(item:str):
    data_transform, gt_transform = get_data_transforms(config.image_size, config.crop_size)
    train_path = os.path.join(config.data_path, item, 'train')
    # 使用CustomImageFolder来同时输出正常和masked图片
    train_data = CustomImageFolder(root=train_path, transform=data_transform, patch_size = config.patch_size, mask_ratio = args.mask_ratio)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=config.batch_size, shuffle=True, num_workers=4)
    print_fn(f'({item}):train image number:{len(train_data)}')
    test_path = os.path.join(config.data_path, item)
    test_data = MVTecDataset(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=config.batch_size, shuffle=False, num_workers=4)
    print_fn(f'({item}):test image number:{len(test_data)}')
    return train_dataloader, test_dataloader

def get_dataloader(item:str):
    if config.dataset == 'RealIAD':
        return get_RealIAD_dataloader(item)
    return get_MVTec_dataloader(item)


def train(item):
    device = config.device
    setup_seed(1)
    print_fn(item)

    train_dataloader, test_dataloader = get_dataloader(item)

    model_param = {"encoder_name":config.encoder, "embed_dim":config.embed_dim, 
                   "num_heads":config.num_heads, "target_layers":config.target_layers,
                   "fuse_layer_encoder":config.fuse_layer_encoder, 
                   "fuse_layer_decoder":config.fuse_layer_decoder}
    model, trainable = build_model(model_param)
    model = model.to(device)

    optimizer = StableAdamW([{'params': trainable.parameters()}], lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-8)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=2e-3, final_value=2e-4, total_iters=len(train_dataloader)*config.epochs, warmup_iters=100)

    for epoch in range(config.epochs):
        model.train()

        loss_list = []
        for img_orig, img_proc, label, masked_idx in train_dataloader:
            img = torch.cat([img_orig, img_proc], dim=0)
            img = img.to(device)
            masked_idx = masked_idx.to(device)

            en, de = model(img)

            # Replace the encoder of the masked image with that of the normal image
            for i in range(len(en)):
                B = en[i].shape[0]//2
                en1 = en[i][0:B]
                en2 = en1.clone()
                en[i] = torch.cat([en1, en2], dim=0)

            p_final = args.pfinal
            p = min(p_final * epoch / 10, p_final)
            loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm(trainable.parameters(), max_norm=0.1)

            optimizer.step()
            loss_list.append(loss.item())
            lr_scheduler.step()
            
        print_fn('epoch [{}/{}], loss:{:.4f}'.format(epoch, config.epochs, np.mean(loss_list)))
        
        if (epoch + 1) % 20 == 0  or (epoch+1) == config.epochs:
            save_file = None
            # if (epoch+1) == config.epochs:
            #     save_file = os.path.join(config.save_dir, config.save_name, item)
            results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256, save_file = save_file)
            auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results

            print_fn('{}: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                    item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px))

    # torch.save(model.state_dict(), os.path.join(args.save_dir, args.save_name, 'model.pth'))

    return auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px


if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--mask_ratio', type=float, default=0.1)
    parser.add_argument('--pfinal', type=float, default=0.8)
    parser.add_argument('--dataset', type=str, default='MVTec-AD')
    args = parser.parse_args()
    config.dataset = args.dataset
    if config.dataset == 'MVTec-AD':
        config.data_path = config.MVTecAD_path
        config.item_list = config.MVTec_AD_item_list
    if config.dataset == 'VisA':
        config.data_path = config.VisA_path
        config.item_list = config.VisA_item_list
    if config.dataset == 'RealIAD':
        config.data_path = config.RealIAD_path
        config.item_list = config.RealIAD_item_list
    if config.dataset == 'BTAD':
        config.data_path = config.BTAD_path
        config.item_list = config.BTAD_item_list
    if config.dataset == 'MPDD':
        config.data_path = config.MPDD_path
        config.item_list = config.MPDD_item_list

    save_name = f'mask_dinomaly_sep+encoder={config.encoder}+dataset={config.dataset}'
    config.save_name = save_name
    logger = get_logger(save_name, os.path.join(config.save_dir, save_name))
    print_fn = logger.info
    now = datetime.now()
    print_fn(now)
    
    result_list = []
    for i, item in enumerate(config.item_list):
        auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = train(item)
        result_list.append([item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px])

    mean_auroc_sp = np.mean([result[1] for result in result_list])
    mean_ap_sp = np.mean([result[2] for result in result_list])
    mean_f1_sp = np.mean([result[3] for result in result_list])

    mean_auroc_px = np.mean([result[4] for result in result_list])
    mean_ap_px = np.mean([result[5] for result in result_list])
    mean_f1_px = np.mean([result[6] for result in result_list])
    mean_aupro_px = np.mean([result[7] for result in result_list])

    print_fn(result_list)
    print_fn(
        'Mean: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
            mean_auroc_sp, mean_ap_sp, mean_f1_sp,
            mean_auroc_px, mean_ap_px, mean_f1_px, mean_aupro_px))
    
    print_fn(f"mask_ratio = {args.mask_ratio:.2}, pfinal = {args.pfinal:.2}\n\n\n")