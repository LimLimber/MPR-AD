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

def get_RealIAD_list(item_list:list):
    data_transform, gt_transform = get_data_transforms(config.image_size, config.crop_size)
    train_data_list = []
    test_data_list = []
    root_path = config.data_path
    for i, item in enumerate(item_list):
        train_data = RealIADDataset(root=root_path, category=item, transform=data_transform, gt_transform=gt_transform, phase='train', patch_size = config.patch_size, mask_ratio = args.mask_ratio)
        train_data.classes = item
        train_data.class_to_idx = {item: i}
        test_data = RealIADDataset(root=root_path, category=item, transform=data_transform, gt_transform=gt_transform, phase="test")
        train_data_list.append(train_data)
        test_data_list.append(test_data)
    return train_data_list, test_data_list
    
def get_MVTec_list(item_list:list):
    data_transform, gt_transform = get_data_transforms(config.image_size, config.crop_size)
    train_data_list = []
    test_data_list = []
    for i, item in enumerate(item_list):
        train_path = os.path.join(config.data_path, item, 'train')
        train_data = CustomImageFolder(root=train_path, transform=data_transform, patch_size = config.patch_size, mask_ratio = args.mask_ratio)
        train_data.classes = item
        train_data.class_to_idx = {item: i}
        train_data.samples = [(sample[0], i) for sample in train_data.samples]
        
        test_path = os.path.join(config.data_path, item)
        test_data = MVTecDataset(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
        train_data_list.append(train_data)
        test_data_list.append(test_data)
    return train_data_list, test_data_list


def get_dataset_list(item_list:list):
    if config.dataset == 'RealIAD':
        return get_RealIAD_list(item_list)
    return get_MVTec_list(item_list)

def train(item_list):
    device = config.device
    setup_seed(1)

    train_data_list, test_data_list = get_dataset_list(item_list)
    train_data = ConcatDataset(train_data_list)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=config.batch_size, shuffle=True, num_workers=4, drop_last=False)

    model_param = {"encoder_name":config.encoder, "embed_dim":config.embed_dim, 
               "num_heads":config.num_heads, "target_layers":config.target_layers,
               "fuse_layer_encoder":config.fuse_layer_encoder, 
               "fuse_layer_decoder":config.fuse_layer_decoder}
    model, trainable = build_model(model_param)
    model = model.to(device)

    optimizer = StableAdamW([{'params': trainable.parameters()}], lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=2e-3, final_value=2e-4, total_iters=len(train_dataloader)*config.epochs, warmup_iters=100)

    print_fn('train image number:{}'.format(len(train_data)))

    for epoch in range(config.epochs):
        model.train()

        loss_list = []
        for img_orig, img_proc, label, masked_idx in train_dataloader:
            img = torch.cat([img_orig, img_proc], dim=0)
            img = img.to(device)
            masked_idx = masked_idx.to(device)

            en, de = model(img)
            # en: len(en)=2, en[0].shape: [batch, 768, 28, 28]
            # de: len(de)=2, de[0].shape: [batch, 768, 28, 28]

            # Replace the encoder of the masked image with that of the normal image
            for i in range(len(en)):
                B = en[i].shape[0]//2
                en1 = en[i][0:B]
                en2 = en1.clone()
                en[i] = torch.cat([en1, en2], dim=0)

            p_final = args.pfinal
            p = min(p_final * epoch / 20, p_final)

            loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm(trainable.parameters(), max_norm=0.1)

            optimizer.step()
            loss_list.append(loss.item())
            lr_scheduler.step()
            
        print_fn('epoch [{}/{}], loss:{:.4f}'.format(epoch, config.epochs, np.mean(loss_list)))

        if (epoch + 1) % 10 == 0  or (epoch+1) == config.epochs:
            evaluate(model, item_list, test_data_list)
            
    # torch.save(model.state_dict(), os.path.join(args.save_dir, args.save_name, 'model.pth'))

    return

def evaluate(model, item_list, test_data_list):
    auroc_sp_list, ap_sp_list, f1_sp_list = [], [], []
    auroc_px_list, ap_px_list, f1_px_list, aupro_px_list = [], [], [], []
    for item, test_data in zip(item_list, test_data_list):
        test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=config.batch_size, shuffle=False, num_workers=4)
        results = evaluation_batch(model, test_dataloader, config.device, max_ratio=0.01, resize_mask=256)
        auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
    
        auroc_sp_list.append(auroc_sp)
        ap_sp_list.append(ap_sp)
        f1_sp_list.append(f1_sp)
        auroc_px_list.append(auroc_px)
        ap_px_list.append(ap_px)
        f1_px_list.append(f1_px)
        aupro_px_list.append(aupro_px)

        print_fn(
            '{}: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px))
    
    print_fn(
        'Mean: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
            np.mean(auroc_sp_list), np.mean(ap_sp_list), np.mean(f1_sp_list),
            np.mean(auroc_px_list), np.mean(ap_px_list), np.mean(f1_px_list), np.mean(aupro_px_list)))
    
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
    
    save_name = f'mask_dinomaly_uni+encoder={config.encoder}+dataset={config.dataset}'
    logger = get_logger(save_name, os.path.join(config.save_dir, save_name))
    print_fn = logger.info
    now = datetime.now()
    print_fn(now)
    
    train(config.item_list)
    print_fn(f"mask_ratio = {args.mask_ratio:.2}, pfinal = {args.pfinal:.2}\n\n\n")
