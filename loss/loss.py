import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Dict, Optional


class LossManager:
    """Simple loss manager for policy distillation."""

    def __init__(self):
        self.loss_fn: Optional[Callable] = None
        self.loss_name: str = "mse"

    def set_loss(self, name: str, custom_fn: Optional[Callable] = None):
        """
        Set loss function.

        Args:
            name: 'mse', 'kl', or 'custom'
            custom_fn: for 'custom' type, provide (student_output, teacher_output) -> loss
        """
        self.loss_name = name
        if name == 'mse':
            self.loss_fn = lambda s, t: F.mse_loss(s, t)
        elif name == 'kl':
            self.loss_fn = lambda s, t: F.kl_div(
                F.log_softmax(s, dim=-1),
                F.softmax(t, dim=-1),
                reduction='batchmean'
            )
        elif name == 'custom':
            if custom_fn is None:
                raise ValueError("custom_fn must be provided for 'custom' loss")
            self.loss_fn = custom_fn
        else:
            raise ValueError(f"Unknown loss type: {name}")

    def compute(self, student_output: torch.Tensor, teacher_output: torch.Tensor) -> torch.Tensor:
        """Compute loss."""
        if self.loss_fn is None:
            self.set_loss(self.loss_name)
        return self.loss_fn(student_output, teacher_output)
