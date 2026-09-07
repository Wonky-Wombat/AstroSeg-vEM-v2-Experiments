"""
Phase-1 instance-segmentation prototype training entrypoint: 2D EM semantic
segmentation (background/astrocyte/dendrite) + auxiliary short-range affinity
+ local shape descriptor (LSD) prediction, trained on dataset_2_ctrl instance
patches only (see instance_dataset.py / patch_generation_instance.py).

Reuses build_model/get_criterion/set_seed/get_train_transforms/seed_worker
from the existing semantic pipeline (20260716_pipeline/training/src/
segmentation/train.py) unchanged, via _baseline.py; that pipeline is not
modified by this script.
"""

import os
import sys
from pathlib import Path
from glob import glob
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from instance_seg._baseline import baseline_train
from instance_seg.instance_dataset import InstancePatchDataset

build_model = baseline_train.build_model
get_criterion = baseline_train.get_criterion
set_seed = baseline_train.set_seed
seed_worker = baseline_train.seed_worker
get_train_transforms = baseline_train.get_train_transforms
get_val_transforms = baseline_train.get_val_transforms
DiceLoss = baseline_train.DiceLoss
create_run_checkpoint_dir = baseline_train.create_run_checkpoint_dir


def train(cfg: DictConfig):
    set_seed(cfg.training.seed)

    run_checkpoint_dir = create_run_checkpoint_dir(cfg)
    cfg.training.checkpoint_dir = str(run_checkpoint_dir)
    print(f"Checkpoint run directory: {cfg.training.checkpoint_dir}")

    with (run_checkpoint_dir / "run_args.json").open("w") as f:
        json.dump(OmegaConf.to_container(cfg, resolve=True), f, indent=2)
    with (run_checkpoint_dir / "config.yaml").open("w") as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))

    mean = list(cfg.data.mean)
    std = list(cfg.data.std)
    train_transform = get_train_transforms(mean, std, pre_zscore=bool(cfg.data.pre_zscore))
    val_transform = get_val_transforms(mean, std, pre_zscore=bool(cfg.data.pre_zscore))

    train_patch_roots = list(cfg.data.train_patch_roots)
    train_slices, val_slices = {}, {}
    for root in train_patch_roots:
        slices = sorted(glob(os.path.join(root, "image_*")))
        slice_names = [os.path.basename(s) for s in slices]
        if len(slice_names) == 0:
            raise ValueError(f"No slice directories found under: {root}")
        split_idx = int(0.8 * len(slice_names))
        train_slices[root] = set(slice_names[:split_idx])
        val_slices[root] = set(slice_names[split_idx:])
        print(f"Split {os.path.basename(root)} -> "
              f"Train: {split_idx} | Val: {len(slice_names) - split_idx}")

    lsd_sigma = cfg.model.get("lsd_sigma", 40.0)
    affinity_offsets = [tuple(o) for o in cfg.model.get("affinity_offsets", [[0, 1], [1, 0]])]

    train_ds = InstancePatchDataset(
        train_patch_roots, train_transform, target_size=cfg.model.patch_size,
        pre_zscore=bool(cfg.data.pre_zscore), slice_dirs=train_slices,
        affinity_offsets=affinity_offsets, lsd_sigma=lsd_sigma,
    )
    val_ds = InstancePatchDataset(
        train_patch_roots, val_transform, target_size=cfg.model.patch_size,
        pre_zscore=bool(cfg.data.pre_zscore), slice_dirs=val_slices,
        affinity_offsets=affinity_offsets, lsd_sigma=lsd_sigma,
    )
    print(f"Train patches: {len(train_ds)} | Val patches: {len(val_ds)}")

    g = torch.Generator()
    g.manual_seed(cfg.training.seed)
    num_workers = cfg.training.get("num_workers", 8)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.training.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=seed_worker, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.training.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=seed_worker, generator=g,
    )

    num_classes = cfg.model.num_classes
    n_aff = cfg.model.n_affinity_channels
    n_lsd = cfg.model.n_lsd_channels
    total_channels = num_classes + n_aff + n_lsd

    model = build_model(
        arch_type=cfg.model.arch_type,
        encoder_name=cfg.model.encoder_name,
        pretrained_path=cfg.model.pretrained_path,
        device=cfg.training.device,
        input_size=cfg.model.patch_size,
        num_classes=total_channels,
    )

    dice_mode = cfg.training.dice_mode
    criterion, semantic_aux_loss = get_criterion(cfg.training.device, dice_mode=dice_mode, num_classes=num_classes)
    metric_dice_calculator = DiceLoss(mode=dice_mode, num_classes=num_classes).to(cfg.training.device)
    affinity_criterion = nn.BCEWithLogitsLoss().to(cfg.training.device)
    lsd_criterion = nn.MSELoss().to(cfg.training.device)

    w_sem = cfg.training.get("weight_semantic", 1.0)
    w_aff = cfg.training.get("weight_affinity", 1.0)
    w_lsd = cfg.training.get("weight_lsd", 1.0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=1e-4)
    use_amp = cfg.training.device.startswith("cuda") and torch.cuda.is_available()
    scaler = torch.amp.GradScaler(enabled=use_amp)

    def split_channels(logits):
        sem = logits[:, :num_classes]
        aff = logits[:, num_classes:num_classes + n_aff]
        lsd = logits[:, num_classes + n_aff:]
        return sem, aff, lsd

    def compute_losses(logits, sem_target, aff_target, lsd_target):
        sem_logits, aff_logits, lsd_pred = split_channels(logits)
        ce_loss = criterion(sem_logits, sem_target)
        dice_loss = semantic_aux_loss(sem_logits, sem_target)
        semantic_loss = 0.5 * ce_loss + 0.5 * dice_loss
        aff_loss = affinity_criterion(aff_logits, aff_target)
        lsd_loss = lsd_criterion(lsd_pred, lsd_target)
        total = w_sem * semantic_loss + w_aff * aff_loss + w_lsd * lsd_loss
        return total, {
            "ce": ce_loss.item(), "dice": dice_loss.item(),
            "affinity": aff_loss.item(), "lsd": lsd_loss.item(),
        }, sem_logits

    project_name = f"segformer-{cfg.model.arch_type}-instance-proto"
    run = wandb.init(
        project=project_name,
        config=OmegaConf.to_container(cfg, resolve=True),
        mode="offline" if cfg.training.offline else "online",
    )

    best_val_score = 0.0
    patience_counter = 0

    for epoch in range(cfg.training.num_epochs):
        model.train()
        totals = {"loss": 0.0, "ce": 0.0, "dice": 0.0, "affinity": 0.0, "lsd": 0.0, "metric_dice": 0.0}

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.training.num_epochs}", leave=False)
        for imgs, sem_masks, aff_targets, lsd_targets in pbar:
            imgs = imgs.to(cfg.training.device)
            sem_masks = sem_masks.to(cfg.training.device)
            aff_targets = aff_targets.to(cfg.training.device)
            lsd_targets = lsd_targets.to(cfg.training.device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss, parts, sem_logits = compute_losses(logits, sem_masks, aff_targets, lsd_targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                real_dice_loss = metric_dice_calculator(sem_logits.float(), sem_masks)

            totals["loss"] += loss.item()
            for k in ("ce", "dice", "affinity", "lsd"):
                totals[k] += parts[k]
            totals["metric_dice"] += (1 - real_dice_loss.item())
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        n_train = len(train_loader)
        train_avg = {k: v / n_train for k, v in totals.items()}

        model.eval()
        val_totals = {"loss": 0.0, "ce": 0.0, "dice": 0.0, "affinity": 0.0, "lsd": 0.0, "metric_dice": 0.0}
        with torch.no_grad():
            for imgs, sem_masks, aff_targets, lsd_targets in val_loader:
                imgs = imgs.to(cfg.training.device)
                sem_masks = sem_masks.to(cfg.training.device)
                aff_targets = aff_targets.to(cfg.training.device)
                lsd_targets = lsd_targets.to(cfg.training.device)

                logits = model(imgs)
                loss, parts, sem_logits = compute_losses(logits, sem_masks, aff_targets, lsd_targets)
                real_dice_loss = metric_dice_calculator(sem_logits, sem_masks)

                val_totals["loss"] += loss.item()
                for k in ("ce", "dice", "affinity", "lsd"):
                    val_totals[k] += parts[k]
                val_totals["metric_dice"] += (1 - real_dice_loss.item())

        n_val = len(val_loader)
        val_avg = {k: v / n_val for k, v in val_totals.items()}

        print(f"Epoch [{epoch + 1}/{cfg.training.num_epochs}] "
              f"Train Loss: {train_avg['loss']:.4f} "
              f"(ce {train_avg['ce']:.4f} dice {train_avg['dice']:.4f} "
              f"aff {train_avg['affinity']:.4f} lsd {train_avg['lsd']:.4f}) "
              f"Dice: {train_avg['metric_dice']:.4f} || "
              f"Val Loss: {val_avg['loss']:.4f} "
              f"(ce {val_avg['ce']:.4f} dice {val_avg['dice']:.4f} "
              f"aff {val_avg['affinity']:.4f} lsd {val_avg['lsd']:.4f}) "
              f"Dice: {val_avg['metric_dice']:.4f}")

        wandb.log({
            "epoch": epoch + 1,
            **{f"train_{k}": v for k, v in train_avg.items()},
            **{f"val_{k}": v for k, v in val_avg.items()},
            "lr": optimizer.param_groups[0]["lr"],
        })

        if val_avg["metric_dice"] > best_val_score:
            best_val_score = val_avg["metric_dice"]
            patience_counter = 0
            save_name = (
                f"instance_{cfg.model.arch_type}_{cfg.model.encoder_name}_"
                f"epoch{epoch + 1:02d}_dice{val_avg['metric_dice']:.4f}_2d.pth"
            )
            save_path = os.path.join(cfg.training.checkpoint_dir, save_name)
            torch.save(model.state_dict(), save_path)
            print(f"Saved Best Model: {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= cfg.training.patience:
                print("Early stopping triggered.")
                break

    wandb.finish()
    if run is not None:
        print(f"Finished training: {cfg.experiment_name}")
        print(f"W&B run id: {run.id}")


@hydra.main(version_base=None, config_path=str(PROJECT_ROOT / "configs"), config_name="train_unet_mit_b2_instance")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    train(cfg)


if __name__ == "__main__":
    main()
