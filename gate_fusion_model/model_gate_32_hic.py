import torch
from torch import nn
import torch.nn.functional as F
from torch.cuda import device

from .gate_base_model import BaseModel
from .gate_attention import TransformerEncoder
from .gate_positional_encoding import RelativePositionBias

class WConv(nn.Module):
    def __init__(self, **kwargs):
        super(WConv, self).__init__()
        self.conv = nn.Conv1d(**kwargs)

    def forward(self, x):
        shape = x.shape[:-2]
        x = x.reshape(-1, *x.shape[-2:])
        x = x.transpose(-1, -2)
        x = self.conv(x)
        x = x.transpose(-1, -2)
        x = x.reshape(*shape, *x.shape[-2:])
        return x


class SRBias(nn.Module):
    def __init__(self, odim):
        super(SRBias, self).__init__()
        self.r = [150, 600, 2400, 10000, 40000]
        self.rp_bias = nn.ModuleList(
            [
                RelativePositionBias(num_buckets=64, max_distance=256, n_heads=odim)
                for _ in self.r
            ])

    def forward(self, pos):
        ret = []
        for r, fn in zip(self.r, self.rp_bias):
            bias = fn(pos.div(r, rounding_mode="floor"))
            # print("SRBias bias:", bias.shape)
            bias = bias.permute(0, 3, 1, 2 )
            # print("SRBias permute bias:", bias.shape)
            ret.append(bias)
        return torch.sum(torch.stack(ret), dim=0)

class HierarchicalFusion3D(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # 门控网络同时处理局部和全局特征
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.residual = nn.Linear(d_model, d_model)

    def forward(self, local_feats, global_feats):
        '''
        local_feats:(B, N, L, D) # [batch, 180元件, 350碱基, 256]
        global_feats:(B, N, D)  # [batch, 180元件, 256]
        '''
        # 1. 维度扩展 (B,N,D) -> (B,N,1,D) -> (B,N,L,D)
        global_expanded = global_feats.unsqueeze(2).expand_as(local_feats)

        # 2. 计算门控权重
        gate = self.gate(torch.cat([local_feats, global_feats], dim=-1))

        # 3. 残差融合
        return local_feats + gate * global_expanded + self.residual(local_feats)
        
class ResidualGatedFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        gate = self.gate(torch.cat([x1, x2], dim=-1))
        return x1 + gate * (x2 - x1)

class Model(BaseModel):
    def __init__(self):
        super(Model, self).__init__()
        self.d_model_1 = 256
        self.n_layer_1 = 2
        self.n_head_1 = self.d_model_1 // 64

        self.d_model_2 = 256
        self.n_layer_2 = 4
        self.n_head_2 = self.d_model_1 // 64

        self.embed_genome = nn.Sequential(
            nn.Embedding(6, self.d_model_1, padding_idx=0), nn.Dropout(0.1)  # 0-5碱基编码
        )
        self.embed_feature = nn.Sequential(
            nn.Linear(16, self.d_model_1), nn.Dropout(0.1)
        )
        self.embed_hic = nn.Sequential(
            nn.Linear(32, self.d_model_1), nn.Dropout(0.1)
        )
        self.projection = WConv(
            in_channels=self.d_model_1,
            out_channels=self.d_model_1,
            kernel_size=5,
            stride=5,
        )

        self.rp_bias_1 = RelativePositionBias(
            num_buckets=64, max_distance=256, n_heads=self.n_head_1
        )
        self.encoder1 = TransformerEncoder(
            n_layer=self.n_layer_1,
            d_model=self.d_model_1,
            n_head=self.n_head_1,
            dim_feedforward=self.d_model_1 * 4,
            dropout=0.1,
        )

        self.fuse_feature = ResidualGatedFusion(self.d_model_1)
        self.fuse_hic = ResidualGatedFusion(self.d_model_1)

        self.rp_bias_2 = SRBias(self.n_head_2)
        self.encoder2 = TransformerEncoder(
            n_layer=self.n_layer_2,
            d_model=self.d_model_2,
            n_head=self.n_head_2,
            dim_feedforward=self.d_model_2 * 4,
            dropout=0.1,
        )

        self.layer_norm_after = nn.LayerNorm(self.d_model_2)
        self.fc = nn.Sequential(nn.Linear(self.d_model_2, 1))
        self.act = nn.Softplus()

    def forward(self, data):

        # 从数据字典中获取输入
        E_base = data["E_base"]  # (batch, 280, 350)
        # print("E_base:",E_base.shape)
        E_feature = data["E_feature"]  # (batch, 180, 350, 19)
        # print("E_feature:",E_feature.shape)
        E_hic = data["E_hic"]
        # print("E_hic:",E_hic.shape)
        G_pos = data["G_pos"]
        # print("G_pos:",G_pos.shape)
        G_base_pos = data["G_gpos"]   # (batch, 700) 基因绝对位置
        # print("G_base_pos:",G_base_pos.shape)
        E_pos = data["E_pos"]  # (batch, 180) 调控元件起始位置
        # print("E_pos:",E_pos.shape)

        # 确保所有新创建的张量都在同一设备上
        device = E_base.device

        # 生成调控元件内每个碱基的位置
        E_base_pos = E_pos.unsqueeze(-1) + torch.arange(350, device=device)
        # print("E_base_pos:",E_base_pos.shape)


        # 填充操作
        E_base = F.pad(E_base, (0, 5), value=5)
        E_feature = F.pad(E_feature, (0, 0, 0, 5), value=0.0)

        E_base_pos = F.pad(E_base_pos, (0, 5), value=0)
        G_base_pos = F.pad(G_base_pos, (0, 5), value=0)

        # 生成目标转录本的虚拟序列
        batch_size = E_base.size(0)
        G_base = F.pad(torch.zeros(batch_size, 1, 2000).long().to(E_base.device), (0, 5), value=5)
        G_feature = F.pad(torch.zeros(batch_size, 1, 2000, 16).to(E_feature.device), (0, 0, 0, 5), value=0.0)
        G_hic = torch.zeros(batch_size, 1, 32).to(E_hic.device)

        # 基因组序列处理
        def stage1(genome, feature, hic, pos):

            x_gene = torch.eye(6, device=genome.device)[genome]
            x = torch.matmul(x_gene, self.embed_genome[0].weight)

            x_feature = self.embed_feature(feature) # (4, 180,350,256)
            x = self.fuse_feature(x, x_feature)

            x = self.projection(x)

            # print("x projection:",x.shape)

            pos = pos[..., ::5]
            pos = (pos.unsqueeze(-1) - pos.unsqueeze(-2)).div(5, rounding_mode="floor")

            # print("pos:",pos.shape)
            # print(pos)

            bias = self.rp_bias_1(pos)
            # print("stage1 bias:",bias.shape)
            bias = bias.transpose(-1, -3)
            bias = bias.transpose(-1, -2)
            # print("stage1 trans bias:", bias.shape)

            x, _ = self.encoder1(x, bias)
            # print("stage1 encoder x:",x.shape)
            x = x[:, :, -1]
            # print("stage1 x[:, :, -1]:",x.shape)

            x_hic = self.embed_hic(hic)
            x = self.fuse_hic(x, x_hic)

            return x

        xE= stage1(E_base, E_feature, E_hic, E_base_pos)
        # print(G_pos.shape)
        # print(G_base_pos.shape)

        xG = stage1(G_base, G_feature, G_hic, G_base_pos)

        # 第二阶段处理
        # 生成相对位置矩阵
        all_pos = torch.cat([E_pos, G_pos.unsqueeze(1)], dim=1)
        # print("all_pos:",all_pos.shape)
        rel_pos = all_pos.unsqueeze(1) - all_pos.unsqueeze(2)
        # print(rel_pos)
        # print("rel_pos:",rel_pos.shape)

        # 生成多尺度注意力偏置
        bias = self.rp_bias_2(rel_pos)  # [batch, n_head, 181, 181]

        # print("xE:",xE.shape)
        # print("xG:",xG.shape)

        x = torch.cat([xE, xG], dim=1)
        # print("x cat:",x.shape)

        # 生成掩码偏置, 目的是限制某些位置的注意力计算，（允许E↔E和E→G，阻断G的注意力）
        n_E = xE.size(1)
        # print("n_E:",n_E)
        n_G = xG.size(1)
        # print("n_G:",n_G)

        # 创建掩码矩阵 (181x181)
        base_mask = torch.cat(
            [torch.zeros((n_E + n_G, n_E)), torch.ones((n_E + n_G, n_G))], dim=1
        )
        base_mask = base_mask.to(x.device) * -1000000

        # print("base_mask:",base_mask.shape)

        x, attn = self.encoder2(x, bias + base_mask)

        x = self.layer_norm_after(x)
        print(x.shape)
        print(x[:, -1].shape)
        x = self.fc(x[:, -1])  # 取目标基因对应特征
        x = self.act(x)
        return {
            "tpm": x,
            "attn": attn
        }
