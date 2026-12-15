"""
CREaTor
Copyright (C) 2023  Microsoft Research

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

from abc import abstractmethod

import torch.nn as nn
import numpy as np


class BaseModel(nn.Module):
    """
    Base class for all models
    """

    @abstractmethod
    def forward(self, *inputs):
        """
        Forward pass logic

        :return: Model output
        """
        raise NotImplementedError

    def __str__(self):
        """
        Model prints with number of trainable parameters
        """
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())  # 筛选出所有需要梯度的参数，即可训练的参数。p.requires_grad 为 True 表示该参数会在反向传播中更新。
        params = sum([np.prod(p.size()) for p in model_parameters])  # 计算每个参数的元素总数。p.size() 返回张量的维度，例如 (3, 3) 表示一个 3x3 的张量，那么 np.prod(p.size()) 会返回 9。
        return super().__str__() + "\nTrainable parameters: {}".format(params)  # 计算所有可训练参数的元素总和
