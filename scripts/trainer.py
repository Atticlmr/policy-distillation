import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from typing import List, Dict, Optional, Tuple, Any
import os
import json
from datetime import datetime
import numpy as np
from collections import defaultdict
from ..model.teacher import TeacherModel

try:
    from ..utils.Muon.muon import Muon
    HAS_MUON = True
except ImportError:
    HAS_MUON = False

from ..utils.buffer import MultiSceneReplayBuffer
from ..loss.loss import LossManager


class MultiTeacherRLTrainer:

    def __init__(self, config: Dict[str, Any]):
        """
        Config example:
        {
            'experiment_name': 'multi_scene_walking',
            'log_dir': './runs',
            'optimizer': 'adamw',           # adam, adamw, muon
            'lr': 3e-4,

            # distillation config
            'distill_strategy': 'scene_weighted',  # 'uniform', 'scene_weighted', 'hard_mining'
            'loss_type': 'mse',  # 'mse', 'kl', 'custom'
            'weight_decay': 0.01,  # prevent overfitting
            'batch_size': 256,

            # evaluation config
            'eval_interval': 1000,          # evaluate every N steps
            'save_interval': 5000,          # save every N steps
        }
        """
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))

        exp_name = config.get('experiment_name', 'distill_{}'.format(datetime.now().strftime("%m%d_%H%M")))
        log_dir = os.path.join(config.get('log_dir', './runs'), exp_name)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.writer.add_text('config', json.dumps(config, indent=2))

        self.step = 0
        self.epoch = 0

        self.teachers: List[nn.Module] = []
        self.student: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler: Optional[Any] = None

        self.scene_names = None
        self.scene_weights = None  # [n_scenes]
        self.scene_optimizer = None

        # statistics
        self.best_loss = float('inf')

        # loss manager
        self.loss_manager = LossManager()
        loss_type = config.get('loss_type', 'mse')
        self.loss_manager.set_loss(loss_type)

        print(f"[Initialize] Exp_Name: {exp_name} | Device: {self.device} | Log_Dir: {log_dir} | Loss: {loss_type}")

    def setup(self, teacher_models: List[nn.Module], student_model: nn.Module,
              scene_idx: Optional[List[int]] = None):
        """
        Args:
            teacher_models: each scene has a teacher model, length = n_scenes
            student_model: student model
            scene_idx: range(len([teacher_models]))
        """
        self.teachers = [t.to(self.device).eval() for t in teacher_models]
        for t in self.teachers:
            for p in t.parameters():
                p.requires_grad = False

        # read scene property from teacher model
        if self.scene_names is None:
            self.scene_names = []
            for i, teacher in enumerate(teacher_models):
                scene_id = getattr(teacher, "scene", None)
                if scene_id is None:
                    raise NameError("every teacher should have a scene property, please set self.scene = <your scene>")
                elif isinstance(scene_id, str):
                    scene_name = scene_id

        n = len(self.teachers)
        print(f"[Initialize] Totally scene Number:{n}")
        for name, teacher in zip(self.scene_names, self.teachers):
            print(f"  - {name}: {type(teacher).__name__}")

        self.student = student_model.to(self.device)

        self._init_optimizer()

    def _init_optimizer(self):

        opt = self.config.get('optimizer', 'adamw').lower()
        lr = self.config.get('lr', 3e-4)
        wd = self.config.get("weight_decay", 0.01)
        params = list(self.student.parameters())

        if opt == 'muon' and HAS_MUON:
            matrix = [p for p in params if p.ndim >= 2]
            vector = [p for p in params if p.ndim < 2]
            self.optimizer = Muon(matrix, lr=lr * 5, weight_decay=wd,
                                adamw_params=vector, adamw_lr=lr, adamw_wd=wd)
        elif opt == 'adamw':
            self.optimizer = optim.AdamW(params, lr=lr, weight_decay=wd)
        else:
            self.optimizer = optim.Adam(params, lr=lr, weight_decay=wd)

        print(f"[Initialize] Optimizer:{opt}, init lr:{lr}, weight_decay:{wd}")

    def _init_schedule(self, total_epochs: int):
        """
        Learning rate scheduler for deep learning
        Support: 'cosine', 'step', 'plateau', 'none'
        """
        sched_type = self.config.get('scheduler', 'none').lower()

        if sched_type == 'cosine':
            # cosine annealing: from initial lr to 0
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=total_epochs
            )
            print(f"[schedule] CosineAnnealingLR: {self.optimizer.param_groups[0]['lr']:.2e} -> 0")

        elif sched_type == 'step':
            # step decay: multiply by gamma every step_size epochs
            step_size = self.config.get('scheduler_step', max(1, total_epochs // 3))
            gamma = self.config.get('scheduler_gamma', 0.1)
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=step_size, gamma=gamma
            )
            print(f"[schedule] StepLR: every {step_size} epoch * {gamma}")

        elif sched_type == 'plateau':
            # reduce lr when loss plateaus (based on validation set)
            patience = self.config.get('scheduler_patience', 10)
            factor = self.config.get('scheduler_factor', 0.5)
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=factor, patience=patience
            )
            print(f"[schedule] ReduceLROnPlateau: patience={patience}, factor={factor}")

        else:
            self.scheduler = None
            print("[schedule] None")

    def train_step(self, states, teacher: TeacherModel):
        """
        Simplified train_step: input states, compute distillation loss and backprop

        Args:
            states: input state [B, D]
            teacher: TeacherModel

        Returns:
            loss_dict
        """
        states = states.to(self.device)
        self.student.train()

        # student forward pass
        student_actions = self.student(states)

        # teacher forward pass (no gradient)
        with torch.no_grad():
            teacher_actions = teacher(states)

        # compute distillation loss via LossManager
        loss = self.loss_manager.compute(student_actions, teacher_actions)

        # backward pass
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.get('max_grad_norm', 1.0))
        self.optimizer.step()

        # logging
        loss_dict = {
            'loss': loss.item(),
            'lr': self.get_current_lr()
        }
        for k, v in loss_dict.items():
            self.writer.add_scalar(f'{teacher.name}/train/{k}', v, self.step)

        self.step += 1
        return loss_dict

    def train(self):
        raise NotImplementedError

    def get_current_lr(self):
        return self.optimizer.param_groups[0]['lr']
