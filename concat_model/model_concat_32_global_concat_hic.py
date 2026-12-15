import torch
from torch import nn
import torch.nn.functional as F
from torch.cuda import device

from .concat_base_model import BaseModel
from .concat_attention import TransformerEncoder
from .concat_positional_encoding import RelativePositionBias

class WConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super(WConv, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride)
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)  # optional

    def forward(self, x):
        shape = x.shape[:-2]  # (batch, n_regions)
        x = x.reshape(-1, *x.shape[-2:])  # (B*N, L, C)
        x = x.transpose(-1, -2)  # (B*N, C, L)
        x = self.conv(x)  # (B*N, C, L')
        x = x.transpose(-1, -2)  # (B*N, L', C)
        x = self.act(x)
        x = self.norm(x)
        x = self.dropout(x)
        x = x.reshape(*shape, *x.shape[-2:])  # (B, N, L', C)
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
        self.fuse_liner = nn.Linear(self.d_model_1 * 2, self.d_model_1)  # # 调整fuse_liner的输入维度，不再包含Hi-C
        self.fuse_norm = nn.LayerNorm(self.d_model_1)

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
        self.fuse_hic_after_encoder1 = nn.Linear(self.d_model_1 * 2, self.d_model_1)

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
        E_base = data["E_base"]
        E_feature = data["E_feature"]
        E_hic = data["E_hic"]
        G_pos = data["G_pos"]
        G_base_pos = data["G_gpos"]
        E_pos = data["E_pos"]
        E_mask = data["E_mask"]  # 新增调控元件有效mask，bool张量 [batch, n_E]

        # 确保所有新创建的张量都在同一设备上
        device = E_base.device

        # 生成调控元件内每个碱基的位置
        E_base_pos = E_pos.unsqueeze(-1) + torch.arange(350, device=device)


        # 填充操作
        E_base = F.pad(E_base, (0, 5), value=0)
        E_feature = F.pad(E_feature, (0, 0, 0, 5), value=0.0)

        E_base_pos = F.pad(E_base_pos, (0, 5), value=0)
        G_base_pos = F.pad(G_base_pos, (0, 5), value=0)

        # 生成目标转录本的虚拟序列
        batch_size = E_base.size(0)
        G_base = F.pad(torch.zeros(batch_size, 1, 2000).long().to(device), (0, 5), value=0)
        G_feature = F.pad(torch.zeros(batch_size, 1, 2000, 16).to(device), (0, 0, 0, 5), value=0.0)
        G_hic = torch.zeros(batch_size, 1, 32).to(device)

        # 基因组序列处理
        def stage1(genome, feature, hic, pos):

            x_gene = torch.eye(6, device=genome.device)[genome]
            x = torch.matmul(x_gene, self.embed_genome[0].weight)

            x_feature = self.embed_feature(feature)
            x_hic = self.embed_hic(hic)

            x = torch.cat([x, x_feature], dim=-1)  # 不再包含x_hic
            x = self.fuse_liner(x)
            x = self.fuse_norm(x)
            x = self.projection(x)

            pos = pos[..., ::5]
            pos = (pos.unsqueeze(-1) - pos.unsqueeze(-2)).div(5, rounding_mode="floor")

            bias = self.rp_bias_1(pos)
            bias = bias.transpose(-1, -3)
            bias = bias.transpose(-1, -2)

            x, _ = self.encoder1(x, bias)
            x = x[:, :, -1]

            x = torch.cat([x, x_hic], dim=-1)
            x = self.fuse_hic_after_encoder1(x)

            return x

        xE= stage1(E_base, E_feature, E_hic, E_base_pos)
        xG = stage1(G_base, G_feature, G_hic, G_base_pos)

        # 第二阶段处理
        # 生成相对位置矩阵
        all_pos = torch.cat([E_pos, G_pos.unsqueeze(1)], dim=1)
        rel_pos = all_pos.unsqueeze(1) - all_pos.unsqueeze(2)

        # 生成多尺度注意力偏置
        bias = self.rp_bias_2(rel_pos)  # [batch, n_head, 181, 181]

        x = torch.cat([xE, xG], dim=1)

        # 生成掩码偏置, 目的是限制某些位置的注意力计算，（允许E↔E和E→G，阻断G的注意力）
        n_E = xE.size(1)
        # print("n_E:",n_E)
        n_G = xG.size(1)
        # print("n_G:",n_G)

        # 构造基因mask,默认都有效
        G_mask = torch.ones(batch_size, n_G, dtype=torch.bool, device=device)
        # 合并调控元件和基因mask
        full_mask = torch.cat([E_mask, G_mask], dim=1)
        # 生成attention mask，两个位置都有效才为True
        attn_mask = full_mask.unsqueeze(1) & full_mask.unsqueeze(2)

        # mask转为偏置，大负数屏蔽无效位置
        attn_bias = (~attn_mask).float() * -1e4
        attn_bias = attn_bias.unsqueeze(1)  # (batch_size, 1, n_E+n_G, n_E+n_G)

        # 创建掩码矩阵 (181x181)
        base_mask = torch.cat(
            [torch.zeros((n_E + n_G, n_E)), torch.ones((n_E + n_G, n_G))], dim=1
        )
        base_mask = base_mask.to(x.device) * -10000

        # print("base_mask:",base_mask.shape)

        x, attn = self.encoder2(x, bias + base_mask + attn_bias)

        x = self.layer_norm_after(x)
        x = self.fc(x[:, -1])  # 取目标基因对应特征

        x = self.act(x)
        return {
            "tpm": x,
            "attn": attn
        }
