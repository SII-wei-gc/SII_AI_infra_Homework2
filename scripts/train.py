#!/usr/bin/env python3
"""
Unified training script for ResNet9 that supports YAML configuration.
Supports pure PyTorch baseline and future CUTLASS-based implementations.
Implements manual mixed-precision training without autocast.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from torch import nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mnist import prepare_dataloaders
from src.models.model_builder import build_model


from torch.amp import autocast
from torch.amp import GradScaler
AMP_AVAILABLE = True


class MixedPrecisionTrainer:
    """
    Efficient manual mixed-precision training manager.
    
    This class handles:
    - FP16 forward/backward pass with FP32 master weights
    - Loss scaling to prevent gradient underflow
    - Dynamic loss scale adjustment
    - Efficient overflow detection without CPU sync
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        initial_scale: float = 2.0**16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.model = model
        self.optimizer = optimizer
        
        if not enabled:
            return
            
        # Loss scaling parameters
        self.loss_scale = initial_scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self._growth_tracker = 0
        
        # Convert model to FP16 (except BatchNorm)
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                # Keep BatchNorm in FP32 (params and buffers)
                module.float()
                # Explicitly keep all buffers in FP32
                for buffer in module.buffers():
                    buffer.data = buffer.data.float()
            else:
                # Convert other layers to FP16
                for param in module.parameters(recurse=False):
                    param.data = param.data.half()
                # Also convert buffers (if any) to FP16
                for buffer in module.buffers(recurse=False):
                    buffer.data = buffer.data.half()
        
        # Create FP32 master weights (flat list)
        self.fp32_params = []
        self.fp16_params = []
        
        for param_group in optimizer.param_groups:
            for param in param_group['params']:
                self.fp16_params.append(param)
                # Create FP32 copy for optimizer updates
                fp32_param = param.detach().clone().float()
                fp32_param.requires_grad = True
                self.fp32_params.append(fp32_param)
        
        # Create a single tensor for efficient overflow check
        self._overflow_buf = torch.tensor([0.0], dtype=torch.float32, device='cuda')
    
    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Scale loss to prevent gradient underflow."""
        if not self.enabled:
            return loss
        return loss * self.loss_scale
    
    def _check_overflow_efficient(self) -> bool:
        """Efficiently check for overflow using a single GPU operation."""
        self._overflow_buf.zero_()
        
        for fp16_param in self.fp16_params:
            if fp16_param.grad is not None:
                # Use max to avoid .any() CPU sync
                self._overflow_buf += (torch.isinf(fp16_param.grad).any().float() + 
                                      torch.isnan(fp16_param.grad).any().float())
                if self._overflow_buf.item() > 0:  # Early exit if overflow found
                    return True
        return False
    
    def step(self, max_grad_norm: Optional[float] = None) -> bool:
        """
        Perform optimizer step with mixed precision.
        
        Returns:
            bool: True if step was successful, False if skipped due to overflow
        """
        if not self.enabled:
            self.optimizer.step()
            return True
        
        # Unscale all gradients first
        inv_scale = 1.0 / self.loss_scale
        for fp16_param in self.fp16_params:
            if fp16_param.grad is not None:
                fp16_param.grad.mul_(inv_scale)
        
        # Check for overflow (now unscaled)
        if self._check_overflow_efficient():
            # Skip update and decrease scale
            self.loss_scale *= self.backoff_factor
            self._growth_tracker = 0
            self.optimizer.zero_grad(set_to_none=True)
            return False
        
        # Copy FP16 gradients to FP32 master weights
        for fp16_param, fp32_param in zip(self.fp16_params, self.fp32_params):
            if fp16_param.grad is not None:
                if fp32_param.grad is None:
                    fp32_param.grad = fp16_param.grad.float()
                else:
                    fp32_param.grad.copy_(fp16_param.grad)
        
        # Gradient clipping on FP32 master weights
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.fp32_params, max_grad_norm)
        
        # Update FP32 master weights using optimizer
        # Temporarily replace optimizer param groups
        original_param_groups = self.optimizer.param_groups
        self.optimizer.param_groups = []
        
        # Reconstruct param groups with FP32 params
        param_idx = 0
        for group in original_param_groups:
            new_group = group.copy()
            new_group['params'] = []
            for _ in group['params']:
                new_group['params'].append(self.fp32_params[param_idx])
                param_idx += 1
            self.optimizer.param_groups.append(new_group)
        
        # Run optimizer
        self.optimizer.step()
        
        # Restore original param groups and copy FP32 -> FP16
        self.optimizer.param_groups = original_param_groups
        for fp16_param, fp32_param in zip(self.fp16_params, self.fp32_params):
            fp16_param.data.copy_(fp32_param.data)
        
        # Increase loss scale if no overflow for growth_interval steps
        self._growth_tracker += 1
        if self._growth_tracker >= self.growth_interval:
            self.loss_scale = min(self.loss_scale * self.growth_factor, 2.0**16)
            self._growth_tracker = 0
        
        return True
    
    def zero_grad(self):
        """Zero gradients."""
        self.optimizer.zero_grad(set_to_none=True)
        if self.enabled:
            for param in self.fp32_params:
                param.grad = None


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with config_path.open("r") as f:
        return yaml.safe_load(f)


def build_optimizer(model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
    """Build optimizer from configuration."""
    opt_config = config.get("training", {}).get("optimizer", {})
    opt_type = opt_config.get("type", "Adam")
    opt_params = opt_config.get("params", {})
    
    lr = config["training"]["learning_rate"]
    weight_decay = config["training"].get("weight_decay", 0.0)
    
    if opt_type == "Adam":
        return Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            **opt_params,
        )
    elif opt_type == "SGD":
        return SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            **opt_params,
        )
    else:
        raise ValueError(f"Unknown optimizer type: {opt_type}")


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: Dict[str, Any]
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """Build learning rate scheduler from configuration."""
    sched_config = config.get("training", {}).get("scheduler", {})
    
    if not sched_config.get("enabled", False):
        return None
    
    sched_type = sched_config.get("type", "StepLR")
    sched_params = sched_config.get("params", {})
    
    if sched_type == "StepLR":
        return StepLR(optimizer, **sched_params)
    elif sched_type == "CosineAnnealingLR":
        return CosineAnnealingLR(optimizer, **sched_params)
    else:
        raise ValueError(f"Unknown scheduler type: {sched_type}")


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value (default: 42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU
    
    # Make CuDNN deterministic (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute classification accuracy."""
    _, predicted = preds.max(dim=1)
    correct = predicted.eq(targets).sum().item()
    return float(correct) / targets.size(0)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int,
    writer: Optional[SummaryWriter] = None,
    mp_trainer: Optional[MixedPrecisionTrainer] = None,
    grad_scaler: Optional['GradScaler'] = None,
) -> Dict[str, float]:
    """Train for one epoch with TensorBoard logging and optional mixed precision."""
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    start_time = time.perf_counter()
    skipped_steps = 0
    
    global_step = (epoch - 1) * len(dataloader)
    use_manual_mp = mp_trainer is not None and mp_trainer.enabled
    use_pytorch_amp = grad_scaler is not None
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc="Train", leave=False)
    for step, (inputs, targets) in pbar:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        # Convert inputs to FP16 if using manual mixed precision
        if use_manual_mp:
            inputs = inputs.half()
        
        if mp_trainer is not None:
            mp_trainer.zero_grad()
        else:
            optimizer.zero_grad(set_to_none=True)
        
        # Forward pass with optional autocast
        if use_pytorch_amp:
            with autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        
        # Backward pass with appropriate precision handling
        if mp_trainer is not None:
            # Manual mixed precision
            scaled_loss = mp_trainer.scale_loss(loss)
            scaled_loss.backward()
            step_success = mp_trainer.step()
            if not step_success:
                skipped_steps += 1
                continue
        elif grad_scaler is not None:
            # PyTorch AMP
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            # FP32
            loss.backward()
            optimizer.step()
        
        batch_loss = loss.item()
        batch_acc = accuracy(outputs.detach().float(), targets)
        running_loss += batch_loss
        running_acc += batch_acc
        
        # Log to TensorBoard at regular intervals
        if writer is not None and (step + 1) % log_interval == 0:
            current_step = global_step + step
            writer.add_scalar("train/loss_step", batch_loss, current_step)
            writer.add_scalar("train/accuracy_step", batch_acc, current_step)
            writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], current_step)
            if use_manual_mp:
                writer.add_scalar("train/loss_scale", mp_trainer.loss_scale, current_step)
                writer.add_scalar("train/skipped_steps", skipped_steps, current_step)
            elif use_pytorch_amp:
                writer.add_scalar("train/loss_scale", grad_scaler.get_scale(), current_step)
        
        if (step + 1) % log_interval == 0:
            postfix = {"loss": batch_loss, "acc": batch_acc}
            if use_manual_mp:
                postfix["scale"] = f"{mp_trainer.loss_scale:.0f}"
            elif use_pytorch_amp:
                postfix["scale"] = f"{grad_scaler.get_scale():.0f}"
            pbar.set_postfix(postfix)
    
    duration = time.perf_counter() - start_time
    avg_loss = running_loss / len(dataloader)
    avg_acc = running_acc / len(dataloader)
    throughput = len(dataloader.dataset) / duration
    
    metrics = {
        "loss": avg_loss,
        "accuracy": avg_acc,
        "duration_sec": duration,
        "samples_per_sec": throughput,
    }
    if use_manual_mp:
        metrics["skipped_steps"] = skipped_steps
        metrics["loss_scale"] = mp_trainer.loss_scale
    elif use_pytorch_amp:
        metrics["loss_scale"] = grad_scaler.get_scale()
    
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_fp16: bool = False,
    use_autocast: bool = False,
) -> Dict[str, float]:
    """Evaluate model on validation/test set."""
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    start_time = time.perf_counter()
    
    for inputs, targets in dataloader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        if use_fp16:
            inputs = inputs.half()
        
        if use_autocast:
            with autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        
        running_loss += loss.item()
        running_acc += accuracy(outputs.float(), targets)
    
    duration = time.perf_counter() - start_time
    avg_loss = running_loss / len(dataloader)
    avg_acc = running_acc / len(dataloader)
    
    return {
        "loss": avg_loss,
        "accuracy": avg_acc,
        "duration_sec": duration,
        "samples_per_sec": len(dataloader.dataset) / duration,
    }


def save_checkpoint(
    output_dir: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    config: Dict[str, Any],
    mp_trainer: Optional[MixedPrecisionTrainer] = None,
    is_best: bool = False,
) -> None:
    """Save model checkpoint."""
    # For mixed precision, temporarily restore FP32 params before saving
    original_param_groups = None
    if mp_trainer is not None and mp_trainer.enabled:
        # Copy FP32 master weights to model
        for fp16_param, fp32_param in zip(mp_trainer.fp16_params, mp_trainer.fp32_params):
            fp16_param.data.copy_(fp32_param.data)
        
        # Temporarily replace optimizer param_groups with FP32 params for state_dict
        original_param_groups = optimizer.param_groups
        optimizer.param_groups = []
        
        param_idx = 0
        for group in original_param_groups:
            new_group = group.copy()
            new_group['params'] = []
            for _ in group['params']:
                new_group['params'].append(mp_trainer.fp32_params[param_idx])
                param_idx += 1
            optimizer.param_groups.append(new_group)
    
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
    }
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    
    # Add mixed precision state
    if mp_trainer is not None and mp_trainer.enabled:
        checkpoint["mp_loss_scale"] = mp_trainer.loss_scale
        checkpoint["mp_growth_tracker"] = mp_trainer._growth_tracker
    
    # Restore original param_groups
    if original_param_groups is not None:
        optimizer.param_groups = original_param_groups
    
    if is_best:
        torch.save(checkpoint, output_dir / "best_model.pt")
    else:
        torch.save(checkpoint, output_dir / f"checkpoint_epoch_{epoch:03d}.pt")
    
    # Convert back to FP16 for continued training (except BatchNorm)
    if mp_trainer is not None and mp_trainer.enabled:
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                # Keep BatchNorm in FP32
                module.float()
                for buffer in module.buffers():
                    buffer.data = buffer.data.float()
            else:
                # Convert back to FP16
                for param in module.parameters(recurse=False):
                    param.data = param.data.half()
                for buffer in module.buffers(recurse=False):
                    buffer.data = buffer.data.half()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override data directory from config.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device from config (e.g., 'cuda', 'cuda:0', 'cpu').",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory from config.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from checkpoint path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    set_seed(args.seed)
    print(f"Random seed set to: {args.seed}")
    
    # Load configuration
    config = load_config(args.config)
    
    # Apply command-line overrides
    if args.device is not None:
        config["hardware"]["device"] = args.device
    if args.output_dir is not None:
        config["logging"]["output_dir"] = str(args.output_dir)
    
    # Setup paths
    data_dir = Path(args.data_dir) if args.data_dir else PROJECT_ROOT / "data"
    output_dir = Path(config["logging"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration to output directory
    config_save_path = output_dir / "config.yaml"
    with config_save_path.open("w") as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # Setup device
    device_str = config["hardware"]["device"]
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Configuration: {args.config}")
    print(f"Output directory: {output_dir}")
    
    # Setup data loaders
    train_loader, test_loader = prepare_dataloaders(
        data_dir=data_dir,
        batch_size=config["training"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        pin_memory=config["data"].get("pin_memory", True) and device.type == "cuda",
    )
    
    # Build model
    model = build_model(config["model"])
    model.to(device)
    
    print(f"\nModel: {config['model']['type']}")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")
    
    # Build optimizer and scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    
    # Setup mixed precision training
    mp_config = config.get("mixed_precision", {})
    mp_enabled = mp_config.get("enabled", False)
    mp_trainer = None
    
    # Setup PyTorch AMP
    amp_config = config.get("pytorch_amp", {})
    amp_enabled = amp_config.get("enabled", False)
    grad_scaler = None
    
    if amp_enabled and AMP_AVAILABLE:
        print(f"PyTorch AMP training enabled (autocast)")
        grad_scaler = GradScaler(
            init_scale=amp_config.get("init_scale", 2.0**16),
            growth_factor=amp_config.get("growth_factor", 2.0),
            backoff_factor=amp_config.get("backoff_factor", 0.5),
            growth_interval=amp_config.get("growth_interval", 2000),
        )
        print(f"  Initial loss scale: {grad_scaler.get_scale()}")
    elif mp_enabled:
        print(f"Manual mixed-precision training enabled")
        mp_trainer = MixedPrecisionTrainer(
            model=model,
            optimizer=optimizer,
            initial_scale=mp_config.get("initial_scale", 2.0**16),
            growth_factor=mp_config.get("growth_factor", 2.0),
            backoff_factor=mp_config.get("backoff_factor", 0.5),
            growth_interval=mp_config.get("growth_interval", 2000),
            enabled=True,
        )
        print(f"  Initial loss scale: {mp_trainer.loss_scale}")
        print(f"  Growth interval: {mp_trainer.growth_interval}")
    else:
        print("Using FP32 training")
    
    # Setup TensorBoard
    writer = None
    if config["logging"].get("tensorboard", False):
        writer = SummaryWriter(log_dir=output_dir / "tensorboard")
        print(f"TensorBoard logging enabled: {output_dir / 'tensorboard'}")
    
    # Resume from checkpoint if specified
    start_epoch = 1
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
    
    # Training loop
    best_acc = 0.0
    epochs = config["training"]["epochs"]
    log_interval = config["logging"]["log_interval"]
    save_best = config["logging"].get("save_best", False)
    
    print(f"Starting training for {epochs} epochs\n")
    
    for epoch in range(start_epoch, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        
        # Train
        train_metrics = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch,
            log_interval,
            writer,
            mp_trainer,
            grad_scaler,
        )
        
        # Evaluate
        eval_metrics = evaluate(
            model, 
            test_loader, 
            criterion, 
            device, 
            use_fp16=mp_enabled,
            use_autocast=amp_enabled
        )
        
        # Log epoch metrics to TensorBoard
        if writer is not None:
            writer.add_scalar("epoch/train_loss", train_metrics["loss"], epoch)
            writer.add_scalar("epoch/train_accuracy", train_metrics["accuracy"], epoch)
            writer.add_scalar("epoch/train_throughput", train_metrics["samples_per_sec"], epoch)
            writer.add_scalar("epoch/eval_loss", eval_metrics["loss"], epoch)
            writer.add_scalar("epoch/eval_accuracy", eval_metrics["accuracy"], epoch)
            writer.add_scalar("epoch/eval_throughput", eval_metrics["samples_per_sec"], epoch)
            if scheduler is not None:
                writer.add_scalar("epoch/learning_rate", optimizer.param_groups[0]["lr"], epoch)
        
        # Update learning rate
        if scheduler is not None:
            scheduler.step()
        
        # Print summary
        print(
            f"Train loss: {train_metrics['loss']:.4f}, "
            f"Train acc: {train_metrics['accuracy']*100:.2f}% "
            f"({train_metrics['samples_per_sec']:.1f} samples/sec) | "
            f"Eval loss: {eval_metrics['loss']:.4f}, "
            f"Eval acc: {eval_metrics['accuracy']*100:.2f}%"
        )
        
        # Save best checkpoint
        if save_best and eval_metrics["accuracy"] > best_acc:
            best_acc = eval_metrics["accuracy"]
            save_checkpoint(
                output_dir,
                epoch,
                model,
                optimizer,
                scheduler,
                config,
                mp_trainer,
                is_best=True,
            )
            print(f"  → Saved best model (acc: {best_acc*100:.2f}%)")
        
        print()
    
    # Final summary
    print(f"Training complete!")
    print(f"Best validation accuracy: {best_acc*100:.2f}%")
    
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()

