"""共享策略网络：根据地区观察选择动作，并用掩码落实最低减排承诺。

调用链：runtime.build() 注册并配置本模型 → RLlib 调用 forward()。
输入分成 features（状态特征）与 action_mask（各候选动作是否合法）。
网络包含共享特征层、Actor 动作头和 Critic 价值头；各地区共享参数。
"""
import numpy as np
import torch
from torch import nn
from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2


# ==================== 1. 构建 Actor / Critic 网络 ====================

class MaskedModel(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        # 同时初始化 RLlib 模型接口和 PyTorch 模块。
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        # RLlib 可能包装过观察空间；取原始 Dict 中 features 的长度。
        # action_mask 不作为普通状态特征送入隐藏层，而是在动作输出端使用。
        space = getattr(obs_space, "original_space", obs_space)
        size = int(np.prod(space["features"].shape))
        # 两层 128 单元 Tanh 提取共享特征。
        self.body = nn.Sequential(nn.Linear(size, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        # num_outputs 是所有离散动作维度的候选值数量之和，不是地区数量。
        # Actor 输出 logits（尚未转成概率的分数）；Critic 输出一个状态价值。
        self.actor = nn.Linear(128, num_outputs)
        self.critic = nn.Linear(128, 1)

    # ==================== 2. 推理：状态 → 动作分数与价值 ====================

    def forward(self, input_dict, state, seq_lens):
        # RLlib 提供批量观察；本模型没有循环记忆，state 原样返回。
        obs = input_dict["obs"]
        hidden = self.body(obs["features"].float())
        # 缓存本批状态的价值，供 RLlib 随后调用 value_function()。
        self._value = self.critic(hidden).squeeze(-1)
        # mask 与 Actor 输出一一对应：1 表示允许，0 表示屏蔽。
        # 极大的负分数使非法动作的选择概率实际上为零；概率分布由 RLlib 构建。
        mask = obs["action_mask"].float()
        return self.actor(hidden).masked_fill(mask < 0.5, -1e9), state

    # ==================== 3. 提供 PPO 所需的价值估计 ====================

    def value_function(self):
        # RLlib 要求返回形状为 [batch_size] 的向量。
        return self._value.reshape(-1)


# 注册名称与 runtime.py 的 custom_model="rice_masked" 对应。
ModelCatalog.register_custom_model("rice_masked", MaskedModel)
