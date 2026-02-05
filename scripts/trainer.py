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

try:
    from muon import Muon
    HAS_MUON = True
except ImportError:
    HAS_MUON = False

from utils.buffer import MultiSceneReplayBuffer
class MultiTeacherRLTrainer:
    
    def __init__(self, config: Dict[str, Any]):
        """
        config example:
        {
            'experiment_name': 'multi_scene_walking',
            'log_dir': './runs',
            'optimizer': 'adamw',           # adam, adamw, muon
            'lr': 3e-4,

            # 蒸馏配置
            'distill_strategy': 'scene_weighted',  # 'uniform', 'scene_weighted', 'hard_mining'
             'weight_decay': 0.01, # 防止过拟合
             'batch_size': 256,
            
            # 评估配置
            'eval_interval': 1000,          # 多少步评估一次
            'save_interval': 5000,          # 多少步保存一次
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
        
        # 统计信息
        self.best_loss = float('inf')
        
        print(f"[Initialize] Exp_Name: {exp_name} | Device: {self.device} | Log_Dir: {log_dir}")

    def setup(self, teacher_models: List[nn.Module], student_model: nn.Module, 
              scene_idx: Optional[List[int]] = None):
        """
        Args:
            teacher_models: every scene has a teacher model, length = n_scenes
            student_model: student model
            scene_idx: range(len([teachermodels]))
        """
        self.teachers = [t.to(self.device).eval() for t in teacher_models]
        for t in self.teachers:
            for p in t.parameters():
                p.requires_grad = False
        # read scene propetry from teacher model
        if self.scene_names is None:
            self.scene_names=[]
            for i, teacher in enumerate(teacher_models):
                scene_id = getattr(teacher,"scene", None)
                if scene_id is None:
                    raise NameError("every teacher should have a scene propetry, plz self.scene = <your scene>") 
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
            self.optimizer = Muon(matrix, lr=lr*5, weight_decay=wd,
                                adamw_params=vector, adamw_lr=lr, adamw_wd=wd)
        elif opt == 'adamw':
            self.optimizer = optim.AdamW(params, lr=lr, weight_decay=wd)
        else:
            self.optimizer = optim.Adam(params, lr=lr, weight_decay=wd)

        print(f"[Initialize] Optimizer:{opt}, init lr:{lr}, weight_decay:{wd}")

    def _init_schedule(self, total_epochs: int):
        """
        schedule for DL
        support: 'cosine', 'step', 'plateau', 'none'
        """
        sched_type = self.config.get('scheduler', 'none').lower()
        
        if sched_type == 'cosine':
            # 余弦退火：从初始lr降到0
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=total_epochs
            )
            print(f"[schedule] CosineAnnealingLR: {self.optimizer.param_groups[0]['lr']:.2e} -> 0")
            
        elif sched_type == 'step':
            # 阶梯衰减：每step_size个epoch乘以gamma
            step_size = self.config.get('scheduler_step', max(1, total_epochs // 3))
            gamma = self.config.get('scheduler_gamma', 0.1)
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=step_size, gamma=gamma
            )
            print(f"[schedule] StepLR: 每{step_size}epoch * {gamma}")
            
        elif sched_type == 'plateau':
            # 平台衰减：当loss不降时降低lr（基于验证集）
            patience = self.config.get('scheduler_patience', 10)
            factor = self.config.get('scheduler_factor', 0.5)
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=factor, patience=patience
            )
            print(f"[schedule] ReduceLROnPlateau: patience={patience}, factor={factor}")
            
        else:
            self.scheduler = None
            print("[schedule] None")
       
    

    def train_step(self, states, scene_ids):
        """
        train_step: one step training
        
        :param states: input state [B, D], randomly sampled from buffer
        :param scene_idx: each scene
        """

        states = states.to(self.device)
        scene_ids = scene_ids.to(self.device)
        self.student.train()

        total_loss = 0.0
        loss_dict = {}
        per_scene_loss = {name: [] for name in self.scene_names}
        
        # student forward 
        student_actions = self.student(states)

        # caculate each teacher's loss
        for i, (teacher, scene_name) in enumerate(zip(self.teachers, self.scene_names)):
            mask = (scene_ids == i)
            
            if mask.sum() > 0:
                scene_states = states[mask]
                scene_student = student_actions[mask]
                
                with torch.no_grad():
                    scene_teacher = teacher(scene_states)
                
                loss = F.mse_loss(scene_student, scene_teacher)
                
                # weight for each scene, default to be all 1
                weights = self.config.get('scene_loss_weights', [1.0] * len(self.teachers))
                weighted_loss = weights[i] * loss
                
                total_loss += weighted_loss
                loss_dict[f'loss_{scene_name}'] = loss.item()
                per_scene_loss[scene_name].append(loss.item())
        
        # backward
        self.optimizer.zero_grad()
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.get('max_grad_norm', 1.0))
        self.optimizer.step()

        # log
        loss_dict["total_loss"] = total_loss.item()
        loss_dict['lr'] = self.get_current_lr()

        for k, v in loss_dict.items():
            self.writer.add_scalar(f'train/{k}', v, self.step)

        self.step += 1
        return loss_dict
    
    def train(self):
        raise NotImplementedError

    
    def get_current_lr(self):
        return self.optimizer.param_groups[0]['lr']