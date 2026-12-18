#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

class AttentionPooling(nn.Module):
    def __init__(self, embed_dim=1536):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        # x shape: [B, L, 1536]
        weights = torch.softmax(self.attention(x), dim=1)  # [B, L, 1]
        pooled = (x * weights).sum(dim=1)                  # [B, 1536]
        return pooled

class CoAttentionLayer(nn.Module):
    def __init__(self, embed_dim=1536, num_heads=8, ffn_expand=2, dropout=0.3):
        super().__init__()
        self.embed_dim = embed_dim
        # batch_first=True expects [B, Seq_Len, D]
        self.attn_t2i = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_i2t = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ln_fuse = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * ffn_expand),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * ffn_expand, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, y):
        # x and y are [B, Seq, D]. If one is [B, 1, D] (like images), broadcasting handles the residual additions.
        x2y, _ = self.attn_t2i(x, y, y)
        y2x, _ = self.attn_i2t(y, x, x)
        
        x_res = x + x2y
        y_res = y + y2x
        
        # Broadcasting [B, 80, D] + [B, 1, D] -> [B, 80, D]
        prior = 0.5 * (x_res + y_res)
        fuse_pre = x_res + y_res + prior
        
        fuse = self.ln_fuse(fuse_pre)
        out = fuse + self.ffn(fuse)
        return out

class CoAttentionBlock(nn.Module):
    def __init__(self, embed_dim=1536, num_heads=8, dropout=0.3):
        super().__init__()
        self.layer1 = CoAttentionLayer(embed_dim, num_heads, dropout=dropout)
        self.layer2 = CoAttentionLayer(embed_dim, num_heads, dropout=dropout)
        self.combine = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, text_feat, img_feat):
        f1 = self.layer1(text_feat, img_feat)
        f2 = self.layer2(text_feat, img_feat)
        comb = torch.cat([f1, f2], dim=-1)
        return self.combine(comb)

class TriBranchMSCAN(nn.Module):
    def __init__(self, embed_dim=1536, num_heads=8, dropout=0.4, out_dim=2):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.text_pool = AttentionPooling(embed_dim)
        self.biip_pool = AttentionPooling(embed_dim)
        self.cap_pool  = AttentionPooling(embed_dim)
        
        self.input_drop = nn.Dropout(0.3)
        self.block_txt_biip = CoAttentionBlock(embed_dim, num_heads, dropout)
        self.block_txt_cap = CoAttentionBlock(embed_dim, num_heads, dropout)
        self.block_s1 = CoAttentionBlock(embed_dim, num_heads, dropout)
        self.block_s2 = CoAttentionBlock(embed_dim, num_heads, dropout)
        self.block_s3 = CoAttentionBlock(embed_dim, num_heads, dropout)
        
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 4, 3),
            nn.Softmax(dim=-1)
        )
        
        self.eps = 1e-6
        self.classifier = nn.Sequential(
            nn.LayerNorm((embed_dim * 4) + 4),
            nn.Linear((embed_dim * 4) + 4, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, out_dim)
        )

    def _freq_transform(self, s):
        # 1D FFT directly on the dense embedding space
        X = torch.fft.fft(s, dim=-1)
        mag = torch.abs(X)
        mag = torch.log1p(mag)
        mag_norm = mag / (mag.norm(p=2, dim=-1, keepdim=True) + self.eps)
        return mag_norm

    def forward(self, text_seq, image_3sc, biip_seq, cap_seq):
        # 1. Apply dropout to unpooled sequences [B, 80, 1536]
        t_seq = self.input_drop(text_seq)
        b_seq = self.input_drop(biip_seq)
        c_seq = self.input_drop(cap_seq)
        
        # 2. Extract multi-scale image representations [B, 1536] -> [B, 1, 1536]
        s1 = self.input_drop(image_3sc[:, 0, :])
        s2 = self.input_drop(image_3sc[:, 1, :])
        s3 = self.input_drop(image_3sc[:, 2, :])
        multi_scale_img_flat = (s1 + s2 + s3) / 3.0
        multi_scale_img_seq = multi_scale_img_flat.unsqueeze(1)
        
        # 3. Cross-Modal Attention with unpooled sequences
        f_txt_biip = self.block_txt_biip(t_seq, b_seq)
        f_txt_cap  = self.block_txt_cap(t_seq, c_seq)
        c1         = self.block_s1(f_txt_cap, multi_scale_img_seq)
        
        # 1D FFT 
        f_freq     = self._freq_transform(multi_scale_img_flat).unsqueeze(1)
        c2         = self.block_s2(c1, f_freq)
        c3         = self.block_s3(t_seq, s2.unsqueeze(1))
        
        # 4. Pool the attended sequences to [B, 1536] before gating and final concatenation
        f_txt_biip_pool = self.biip_pool(f_txt_biip)
        f_txt_cap_pool  = self.cap_pool(f_txt_cap)
        c1_pool         = self.text_pool(c1)
        c2_pool         = self.text_pool(c2)
        c3_pool         = self.text_pool(c3)
        
        # 5. Gating mechanism
        gate_input = torch.cat([f_txt_biip_pool, c1_pool, c2_pool], dim=-1)
        weights = self.gate(gate_input)
        
        f_txt_biip_w = f_txt_biip_pool * weights[:, 0:1]
        c1_w         = c1_pool * weights[:, 1:2]
        c2_w         = c2_pool * weights[:, 2:3]
        
        # 6. Discrepancy metric (calculated on independently pooled raw sequences)
        txt_pool_raw  = self.text_pool(t_seq)
        bi_pool_raw   = self.biip_pool(b_seq)
        cap_pool_raw  = self.cap_pool(c_seq)
        
        sim_txt_img  = torch.cosine_similarity(txt_pool_raw, multi_scale_img_flat, dim=-1).unsqueeze(-1)
        sim_txt_biip = torch.cosine_similarity(txt_pool_raw, bi_pool_raw, dim=-1).unsqueeze(-1)
        sim_txt_cap  = torch.cosine_similarity(txt_pool_raw, cap_pool_raw, dim=-1).unsqueeze(-1)
        sim_img_cap  = torch.cosine_similarity(multi_scale_img_flat, cap_pool_raw, dim=-1).unsqueeze(-1)
        discrepancy  = torch.cat([sim_txt_img, sim_txt_biip, sim_txt_cap, sim_img_cap], dim=-1)
        
        # 7. Final Classification
        fused = torch.cat([f_txt_biip_w, f_txt_cap_pool, c1_w, c2_w + c3_pool, discrepancy], dim=-1)
        logits = self.classifier(fused)
        return logits

if __name__ == "__main__":
    B = 2
    text_seq = torch.randn(B, 80, 1536)
    image_3sc = torch.randn(B, 3, 1536)
    biip_seq = torch.randn(B, 80, 1536)
    cap_seq = torch.randn(B, 80, 1536)
    
    print("Running structural dry-run...")
    model = TriBranchMSCAN(embed_dim=1536, num_heads=8, dropout=0.4, out_dim=2).eval()
    
    with torch.no_grad():
        logits = model(text_seq, image_3sc, biip_seq, cap_seq)
        
    print(f"Logits output shape: {tuple(logits.shape)}")