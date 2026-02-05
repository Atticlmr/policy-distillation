import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------- 正确的网络定义（匹配检查点） --------------------
class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # 匹配检查点中的结构
        self.net_container = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU()
        )
        self.policy_layer = nn.Linear(128, action_dim)
        self.log_std_parameter = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        features = self.net_container(state)
        mean = self.policy_layer(features)
        std = torch.exp(self.log_std_parameter)
        return mean, std

# -------------------- 导出参数 --------------------
state_dim = 35  # 根据检查点修正为16
action_dim = 4
pt_path = "/home/li/rofly/roflyRL/source/roflyRL/roflyRL/utils/2026-01-29_16-09-05_ppo_torch(1)/2026-01-29_16-09-05_ppo_torch/checkpoints/best_agent.pt"
onnx_path = 'policy_static.onnx'

# -------------------- 加载权重 --------------------
policy_net = PolicyNetwork(state_dim, action_dim)
checkpoint = torch.load(pt_path, map_location='cpu')

if 'policy' in checkpoint:
    policy_state_dict = checkpoint['policy']
else:
    policy_state_dict = checkpoint

# 过滤掉value_layer相关的键，只保留策略网络部分
filtered_state_dict = {k: v for k, v in policy_state_dict.items() 
                      if not k.startswith('value_layer.')}

policy_net.load_state_dict(filtered_state_dict, strict=True)
policy_net.eval()

# -------------------- 静态虚拟输入 --------------------
dummy_state = torch.randn(1, state_dim)

# -------------------- 导出 --------------------
torch.onnx.export(
    policy_net,
    dummy_state,
    onnx_path,
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['STATES'],
    output_names=['actions_mean', 'actions_std']
)
print(f'静态 ONNX 已导出 → {onnx_path}')