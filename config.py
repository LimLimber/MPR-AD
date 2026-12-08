MVTecAD_path = r'~/data/dataset/MVTec-AD/mvtec_anomaly_detection'
VisA_path = r'~/data/dataset/VisA/VisA_prepared/1cls'
RealIAD_path = r'~/data/dataset/Real-IAD-1024p'
BTAD_path = r'~/data/dataset/BTAD/BTech_Dataset_transformed'
MPDD_path = r'~/data/dataset/MPDD'

dataset = 'MVTec-AD'
# dataset = 'VisA'
# dataset = 'RealIAD'
# dataset = 'BTAD'
# dataset = 'MPDD'

data_path = MVTecAD_path
if dataset == 'VisA':
    data_path = VisA_path
if dataset == 'RealIAD':
    data_path = RealIAD_path
if dataset == 'BTAD':
    data_path = BTAD_path
if dataset == 'MPDD':
    data_path = MPDD_path
encoder = r'dinov2reg_vit_base_14'

epochs = 100
batch_size = 16

device = 'cuda:0'

target_layers = [2, 3, 4, 5, 6, 7, 8, 9] 
fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
embed_dim, num_heads = 768, 12

image_size = 448
crop_size = 392
patch_size = 14

MVTec_AD_item_list = ['carpet', 'grid', 'leather', 'tile', 'wood', 'bottle', 'cable', 'capsule',
                 'hazelnut', 'metal_nut', 'pill', 'screw', 'toothbrush', 'transistor', 'zipper']
VisA_item_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                 'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
RealIAD_item_list = ['audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
                 'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
                 'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
                 'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'usb',
                 'usb_adaptor', 'u_block', 'vcpill', 'wooden_beads', 'woodstick', 'zipper']
BTAD_item_list = ['01', '02', '03']
MPDD_item_list = ['bracket_black', 'bracket_brown', 'bracket_white','connector', 'metal_plate', 'tubes']
item_list = MVTec_AD_item_list
# item_list = ['capsule','screw']
if dataset == "VisA":
    item_list = VisA_item_list
if dataset == "RealIAD":
    item_list = RealIAD_item_list
if dataset == "BTAD":
    item_list = BTAD_item_list
if dataset == "MPDD":
    item_list = MPDD_item_list


save_dir = r'./saved_results'
cache_dir = r'./cache'