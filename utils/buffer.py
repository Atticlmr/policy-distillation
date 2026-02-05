import torch
import torch.nn as nn

from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import gymnasium as gym


class MultiSceneReplayBuffer:
    """
    多场景回放缓冲区，使用GPU Tensor存储
    """
    def __init__(
        self,
        capacity_per_scene: int = 10000,
        n_scenes: int = 3,
        state_dim: int = 48,
        device: Optional[torch.device] = None
    ):
        self.capacity = capacity_per_scene
        self.n_scenes = n_scenes
        self.state_dim = state_dim
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 预分配GPU tensor缓冲区 [n_scenes, capacity_per_scene, state_dim]
        self.states_buffer = torch.zeros(
            (n_scenes, capacity_per_scene, state_dim),
            device=self.device
        )
        
        self.total_added = 0
        
    def add(self, state: np.ndarray, scene_id: int):
        """添加单条状态到GPU缓冲区"""
        # 转换为tensor并移动到GPU
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        
        pos = self.write_positions[scene_id].item()
        self.states_buffer[scene_id, pos] = state_tensor
        
        # 更新写入位置（循环覆盖）
        self.write_positions[scene_id] = (pos + 1) % self.capacity
        
        # 更新场景大小（直到填满）
        if self.scene_sizes[scene_id] < self.capacity:
            self.scene_sizes[scene_id] += 1
            
        self.total_added += 1
        
    def add_batch(self, states: torch.Tensor, scene_ids: torch.Tensor):
        """批量添加状态到GPU缓冲区"""
        # 确保输入在GPU上
        states = states.to(self.device)
        scene_ids = scene_ids.to(self.device)
        
        for i in range(self.n_scenes):
            mask = (scene_ids == i)
            if not mask.any():
                continue
                
            scene_states = states[mask]
            n_new = scene_states.size(0)
            
            # 循环写入
            pos = self.write_positions[i].item()
            
            if pos + n_new <= self.capacity:
                # 可以连续写入
                self.states_buffer[i, pos:pos + n_new] = scene_states
                self.write_positions[i] = (pos + n_new) % self.capacity
            else:
                # 需要分两段写入（循环覆盖）
                first_part = self.capacity - pos
                self.states_buffer[i, pos:] = scene_states[:first_part]
                second_part = n_new - first_part
                self.states_buffer[i, :second_part] = scene_states[first_part:]
                self.write_positions[i] = second_part
            
            # 更新场景大小
            new_size = min(self.scene_sizes[i] + n_new, self.capacity)
            self.scene_sizes[i] = new_size
            self.total_added += n_new
    
    def sample(self, batch_size: int, balanced: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从GPU缓冲区采样数据
        balanced=True: 每个场景采等量数据
        balanced=False: 按各场景当前存量比例采样
        返回的数据已经在GPU上
        """
        if balanced:
            per_scene = batch_size // self.n_scenes
            states_list, ids_list = [], []
            
            for i in range(self.n_scenes):
                size = self.scene_sizes[i].item()
                
                if size == 0:
                    # 场景为空，用零填充
                    dummy = torch.zeros(per_scene, self.state_dim, device=self.device)
                    states_list.append(dummy)
                else:
                    # 在GPU上生成随机索引
                    idxs = torch.randint(0, size, (per_scene,), device=self.device)
                    sampled = self.states_buffer[i, idxs]
                    states_list.append(sampled)
                    
                ids_list.append(torch.full((per_scene,), i, dtype=torch.long, device=self.device))
            
            states = torch.cat(states_list, dim=0)
            scene_ids = torch.cat(ids_list, dim=0)
        else:
            # 按比例采样
            total = self.scene_sizes.sum().item()
            if total == 0:
                raise ValueError("Buffer is empty!")
            
            # 计算每个场景的采样数量
            sizes_cpu = self.scene_sizes.cpu().numpy()
            probs = sizes_cpu / sizes_cpu.sum()
            counts = np.random.multinomial(batch_size, probs)
            
            states_list, ids_list = [], []
            for i, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                    
                size = self.scene_sizes[i].item()
                if size > 0:
                    # 在GPU上生成随机索引
                    idxs = torch.randint(0, size, (cnt,), device=self.device)
                    sampled = self.states_buffer[i, idxs]
                    states_list.append(sampled)
                    ids_list.append(torch.full((cnt,), i, dtype=torch.long, device=self.device))
            
            states = torch.cat(states_list, dim=0)
            scene_ids = torch.cat(ids_list, dim=0)
        
        # 在GPU上打乱顺序
        perm = torch.randperm(states.size(0), device=self.device)
        return states[perm], scene_ids[perm]
    
    def collect_from_env(
        self,
        env: gym.Env,
        scene_id: int,
        n_steps: int,
        policy: Optional[nn.Module] = None
    ):
        """
        从Gym环境收集数据
        :param env: gym环境实例
        :param scene_id: 当前环境对应的场景ID
        :param n_steps: 收集多少步
        :param policy: 采集策略（None则用随机策略，或传入教师模型）
        """
        state, _ = env.reset()
        
        # 预分配临时收集缓冲区
        collected_states = torch.zeros(n_steps, self.state_dim, dtype=torch.float32, device=self.device)
        collected_count = 0
        
        for step in range(n_steps):
            if policy is not None:
                policy.eval()
                with torch.no_grad():
                    state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                    action = policy(state_tensor).cpu().numpy()[0]
            else:
                raise ModuleNotFoundError("teacher policy needed")
            
            next_state, _, terminated, truncated, _ = env.step(action)
            
            # 存储到临时缓冲区
            collected_states[step] = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            collected_count += 1
            
            state = next_state
            
            if terminated or truncated:
                state, _ = env.reset()
                
            if self.scene_sizes[scene_id].item() >= self.capacity:
                break
        
        # 批量添加到缓冲区
        if collected_count > 0:
            scene_ids_tensor = torch.full((collected_count,), scene_id, dtype=torch.long, device=self.device)
            self.add_batch(collected_states[:collected_count], scene_ids_tensor)
    
    def get_all(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取所有数据（用于保存或分析）"""
        states_list, ids_list = [], []
        
        for i in range(self.n_scenes):
            size = self.scene_sizes[i].item()
            if size > 0:
                states_list.append(self.states_buffer[i, :size])
                ids_list.append(torch.full((size,), i, dtype=torch.long, device=self.device))
        
        if len(states_list) == 0:
            return (
                torch.empty(0, self.state_dim, device=self.device),
                torch.empty(0, dtype=torch.long, device=self.device)
            )
        
        return torch.cat(states_list, dim=0), torch.cat(ids_list, dim=0)
    
    def clear(self):
        """清空缓冲区"""
        self.states_buffer.zero_()
        self.scene_sizes.zero_()
        self.write_positions.zero_()
        self.total_added = 0
    
    def to(self, device: torch.device) -> 'MultiSceneReplayBuffer':
        """将缓冲区移动到指定设备"""
        self.device = device
        self.states_buffer = self.states_buffer.to(device)
        self.scene_sizes = self.scene_sizes.to(device)
        self.write_positions = self.write_positions.to(device)
        return self
    
    def __len__(self):
        return self.scene_sizes.sum().item()
    
    def get_stats(self) -> Dict[str, Any]:
        sizes = self.scene_sizes.cpu().tolist()
        total = sum(sizes)
        return {
            'scene_sizes': sizes,
            'total': total,
            'capacity': self.capacity,
            'full_ratio': total / (self.capacity * self.n_scenes),
            'device': str(self.device)
        }
