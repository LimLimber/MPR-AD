# MPR-AD

**Masked Patches Reconstruction for Multi-Class Unsupervised Anomaly Detection**

PyTorch implementation of MPR-AD. Built on Dinomaly, MPR-AD introduces Neighborhood Mean Masking and a masked patches reconstruction task to recover normal features from locally corrupted images. Both multi-class joint training and class-separated training are provided.

## 1. Environments

Install a CUDA-enabled [PyTorch](https://pytorch.org/get-started/locally/) and matching torchvision, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## 2. Prepare Datasets

The paper evaluates MPR-AD on MVTec-AD, VisA, BTAD, and MPDD. Set the corresponding absolute dataset paths in `config.py`:

```python
MVTecAD_path = r'/path/to/mvtec_anomaly_detection'
VisA_path = r'/path/to/VisA_prepared/1cls'
BTAD_path = r'/path/to/BTech_Dataset_transformed'
MPDD_path = r'/path/to/MPDD'
```

Each category should contain `train/good`, `test/good`, anomalous test folders, and the corresponding `ground_truth` folders. Prepare VisA with:

```bash
python prepare_data/prepare_visa.py --split-type 1cls --data-folder /path/to/VisA --save-folder /path/to/VisA_prepared --split-file prepare_data/split_csv/1cls.csv
```

Set `_WEIGHTS_DIR` in `models/vit_encoder.py` to a writable path, such as `./cache/dinov2`. The default DINOv2 ViT-Base/14 encoder weights are downloaded automatically on first use.

## 3. Run Experiments

Run from the repository root.

**Multi-class joint training:**

```bash
python mask_dinomaly_uni.py --dataset MVTec-AD --mask_ratio 0.1 --pfinal 0.8
```

**Class-separated training:**

```bash
python mask_dinomaly_sep.py --dataset MVTec-AD --mask_ratio 0.1 --pfinal 0.8
```

Replace `MVTec-AD` with `VisA`, `BTAD`, or `MPDD` to select another dataset. Other settings, including epochs, batch size, device, and output directory, are defined in `config.py`.

Training includes periodic evaluation. Logs are saved to `saved_results/<experiment_name>/log.txt`. Checkpoint saving is currently commented out in the training scripts.

## 4. Acknowledgments

This implementation builds on [Dinomaly](https://github.com/guojiajeremy/Dinomaly), [DINOv2](https://github.com/facebookresearch/dinov2), and [StableAdamW](https://github.com/guojiajeremy/StableAdamW). The VisA preparation script is adapted from [SPot-the-Difference](https://github.com/amazon-science/spot-diff). We thank the authors for sharing their code. Please retain the original third-party copyright and license notices.
