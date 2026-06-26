# -*- coding: utf-8 -*-
# 由 毕业设计代码_优化版.ipynb 转出，用于《基于迁移学习的轴承故障诊断系统设计》附件提交。
# 可通过环境变量 BEARING_DATA_DIR 和 BEARING_OUTPUT_DIR 覆盖数据与输出路径。

# ============================================================================
# # 基于迁移学习的轴承故障诊断系统设计：优化版代码
# 
# 本 notebook 对原毕业设计代码做结构化整理：模型结构、关键超参数、训练损失与实验口径保持不变；仅优化代码分区、中文注释、路径封装和图 4.8 的独立生成流程。

# ============================================================================
# ## 1. 环境、配置与基础函数

# -*- coding: utf-8 -*-
"""
基于域自适应迁移学习的轴承故障诊断
===========================================
方法：
  1. 特征提取（时域13维 + 频域9维 = 22维）
  2. 域自适应策略一：DANN（Domain-Adversarial Neural Network）
     - 梯度反转层(GRL) + 域分类器对抗训练
     - 迫使特征提取器学习域不变特征
  3. 域自适应策略二：MMD（Maximum Mean Discrepancy）
     - 最小化源域与目标域的均值核嵌入差异
     - 添加 MMD 正则化项到分类损失
  4. 对比实验：无适应 vs DANN vs MMD vs DANN+MMD联合

跨工况设置：3工况(源域) → 1工况(目标域)，共4组
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from datetime import datetime
from scipy import stats
from scipy.fft import fft, fftfreq
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.manifold import TSNE

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from torch.autograd import Function

FIGURE_WIDTH_CM = 15
FIGURE_HEIGHT_CM = 10
FIGURE_SIZE = (FIGURE_WIDTH_CM / 2.54, FIGURE_HEIGHT_CM / 2.54)
FIGURE_DPI = 600
FIGURE_FONT_SIZE = 10.5

# ─── 论文图片字体与分辨率 ─────────────────────────────────────────────────────
for fp in [
    r'C:\Windows\Fonts\times.ttf',
    r'C:\Windows\Fonts\timesbd.ttf',
    r'C:\Windows\Fonts\simsun.ttc',
    r'C:\Windows\Fonts\simsunb.ttf',
]:
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
plt.rcParams['font.family'] = ['Times New Roman', 'SimSun']
plt.rcParams['font.serif'] = ['Times New Roman', 'SimSun']
plt.rcParams['font.sans-serif'] = ['Times New Roman', 'SimSun', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = FIGURE_FONT_SIZE
plt.rcParams['axes.titlesize'] = FIGURE_FONT_SIZE
plt.rcParams['axes.labelsize'] = FIGURE_FONT_SIZE
plt.rcParams['xtick.labelsize'] = FIGURE_FONT_SIZE
plt.rcParams['ytick.labelsize'] = FIGURE_FONT_SIZE
plt.rcParams['legend.fontsize'] = FIGURE_FONT_SIZE
plt.rcParams['figure.titlesize'] = FIGURE_FONT_SIZE
plt.rcParams['savefig.dpi'] = FIGURE_DPI
plt.rcParams['figure.dpi'] = FIGURE_DPI

# ─── 配置 ─────────────────────────────────────────────────────────────────────
DATA_DIR = os.environ.get('BEARING_DATA_DIR', r'D:\mwt\1')
OUTPUT_DIR = os.environ.get('BEARING_OUTPUT_DIR', os.path.join(DATA_DIR, 'da_results'))
FS         = 12000
FAULT_LABELS = ['Normal','IF-7','BF-7','OF-7','IF-14','BF-14','OF-14','IF-21','BF-21','OF-21']
CONDITION_NAMES = ['1730rpm','1750rpm','1772rpm','1797rpm']
NUM_CLASSES = 10
FEAT_DIM    = 22
EMBED_DIM   = 64
EPOCHS_DANN = 80
EPOCHS_MMD  = 80
BATCH_SIZE  = 64
LR          = 1e-3
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"使用设备: {DEVICE}")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# ## 2. 22维时域/频域特征提取

# ═══════════════════════════════════════════════════════════════════════════════
# 1. 特征提取（22维）

# ============================================================================
# ## 3. DANN：梯度反转层与域分类器

# ═══════════════════════════════════════════════════════════════════════════════

def extract_features_1d(signal_1d, fs=FS):
    x = signal_1d.astype(np.float64)
    N = len(x)
    # 时域(13)
    mean_v   = np.mean(x);              std_v    = np.std(x)
    rms_v    = np.sqrt(np.mean(x**2));  peak_v   = np.max(np.abs(x))
    p2p_v    = np.max(x) - np.min(x);  skew_v   = stats.skew(x)
    kurt_v   = stats.kurtosis(x) + 3
    shape_f  = rms_v / (np.mean(np.abs(x)) + 1e-12)
    crest_f  = peak_v / (rms_v + 1e-12)
    impulse_f= peak_v / (np.mean(np.abs(x)) + 1e-12)
    clear_f  = peak_v / (np.mean(np.sqrt(np.abs(x))) + 1e-12)**2
    var_v    = np.var(x);               energy_v = np.sum(x**2)
    # 频域(9)
    Y = np.abs(fft(x))[:N//2];  freqs = fftfreq(N, d=1.0/fs)[:N//2]
    P = Y**2;                    P_sum = np.sum(P) + 1e-12
    cf   = np.sum(freqs * P) / P_sum
    rmsf = np.sqrt(np.sum(freqs**2 * P) / P_sum)
    fv   = np.sum((freqs - cf)**2 * P) / P_sum
    se   = -np.sum((P/P_sum) * np.log(P/P_sum + 1e-12))
    pf   = freqs[np.argmax(Y)]
    bands = [(0,1000),(1000,2000),(2000,3000),(3000,fs//2)]
    be = [np.sum(P[(freqs>=lo)&(freqs<hi)])/P_sum
          if ((freqs>=lo)&(freqs<hi)).any() else 0.0
          for lo,hi in bands]
    return np.array([mean_v,std_v,rms_v,peak_v,p2p_v,skew_v,kurt_v,
                     shape_f,crest_f,impulse_f,clear_f,var_v,energy_v,
                     cf,rmsf,fv,se,pf,be[0],be[1],be[2],be[3]])

def build_feat(X_raw):
    return np.vstack([extract_features_1d(X_raw[i]) for i in range(len(X_raw))])

# ============================================================================
# ## 4. MMD：统计分布对齐损失

# ═══════════════════════════════════════════════════════════════════════════════
# 2. DANN — 梯度反转层 + 域对抗网络

# ============================================================================
# ## 5. 无适应基线模型

# ═══════════════════════════════════════════════════════════════════════════════

class GradReverse(Function):
    """梯度反转层（GRL）：前向传播恒等，反向传播乘以 -λ"""
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, grad_out):
        return -ctx.lam * grad_out, None


def grad_reverse(x, lam=1.0):
    return GradReverse.apply(x, lam)


class FeatureExtractor(nn.Module):
    """共享特征提取器（LSTM backbone）"""
    def __init__(self, input_size=FEAT_DIM, hidden=128, embed=EMBED_DIM):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers=2,
                            batch_first=True, dropout=0.3)
        self.bn   = nn.BatchNorm1d(hidden)
        self.fc   = nn.Linear(hidden, embed)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (B, 1, feat_dim)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.relu(self.fc(self.bn(out)))
        return out   # (B, embed_dim)


class LabelClassifier(nn.Module):
    """故障类别分类器"""
    def __init__(self, embed=EMBED_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.net(x)


class DomainClassifier(nn.Module):
    """域分类器（判断源域/目标域）"""
    def __init__(self, embed=EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)    # 二分类：0=源域, 1=目标域
        )

    def forward(self, x, lam=1.0):
        x_rev = grad_reverse(x, lam)
        return self.net(x_rev)


class DANNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat_ext    = FeatureExtractor()
        self.label_cls   = LabelClassifier()
        self.domain_cls  = DomainClassifier()

    def forward(self, x, lam=1.0):
        feat   = self.feat_ext(x)
        label_out  = self.label_cls(feat)
        domain_out = self.domain_cls(feat, lam)
        return label_out, domain_out, feat


def compute_lambda(epoch, total_epochs, gamma=10.0):
    """渐进式提高GRL权重 λ，从0增长到1"""
    p = epoch / total_epochs
    return 2.0 / (1.0 + np.exp(-gamma * p)) - 1.0


def train_dann(X_src, y_src, X_tgt_unlabeled,
               epochs=EPOCHS_DANN, lr=LR, batch=BATCH_SIZE):
    """
    DANN训练：
    - 源域：有标签，计算分类损失 + 域对抗损失
    - 目标域：无标签，只计算域对抗损失
    """
    # 准备数据
    Xs_t = torch.tensor(X_src[:, np.newaxis, :], dtype=torch.float32)
    ys_t = torch.tensor(y_src, dtype=torch.long)
    Xt_t = torch.tensor(X_tgt_unlabeled[:, np.newaxis, :], dtype=torch.float32)

    src_ds = TensorDataset(Xs_t, ys_t)
    tgt_ds = TensorDataset(Xt_t)
    src_dl = DataLoader(src_ds, batch_size=batch, shuffle=True, drop_last=True)
    tgt_dl = DataLoader(tgt_ds, batch_size=batch, shuffle=True, drop_last=True)

    model    = DANNModel().to(DEVICE)
    opt      = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch      = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cls_crit = nn.CrossEntropyLoss()
    dom_crit = nn.CrossEntropyLoss()

    # 域标签
    src_dlabel = lambda n: torch.zeros(n, dtype=torch.long).to(DEVICE)
    tgt_dlabel = lambda n: torch.ones(n, dtype=torch.long).to(DEVICE)

    cls_losses, dom_losses = [], []
    model.train()

    for ep in range(epochs):
        lam = compute_lambda(ep, epochs)
        ep_cls, ep_dom = 0.0, 0.0
        n_batches = min(len(src_dl), len(tgt_dl))

        src_iter = iter(src_dl)
        tgt_iter = iter(tgt_dl)

        for _ in range(n_batches):
            # 源域
            xb_src, yb_src = next(src_iter)
            xb_src, yb_src = xb_src.to(DEVICE), yb_src.to(DEVICE)
            # 目标域
            (xb_tgt,) = next(tgt_iter)
            xb_tgt = xb_tgt.to(DEVICE)

            n_src = xb_src.size(0)
            n_tgt = xb_tgt.size(0)

            opt.zero_grad()

            # 前向
            cls_out, dom_out_src, _ = model(xb_src, lam)
            _, dom_out_tgt, _ = model(xb_tgt, lam)

            # 损失
            loss_cls = cls_crit(cls_out, yb_src)
            loss_dom = (dom_crit(dom_out_src, src_dlabel(n_src)) +
                        dom_crit(dom_out_tgt, tgt_dlabel(n_tgt))) * 0.5

            loss = loss_cls + loss_dom
            loss.backward()
            opt.step()

            ep_cls += loss_cls.item()
            ep_dom += loss_dom.item()

        sch.step()
        cls_losses.append(ep_cls / n_batches)
        dom_losses.append(ep_dom / n_batches)

        if (ep + 1) % 20 == 0:
            print(f"    DANN Ep[{ep+1}/{epochs}] λ={lam:.3f} "
                  f"cls={ep_cls/n_batches:.4f} dom={ep_dom/n_batches:.4f}")

    return model, cls_losses, dom_losses


def infer_dann(model, X_feat, batch=256):
    """用DANN模型对目标域进行推断"""
    model.eval()
    Xt = torch.tensor(X_feat[:, np.newaxis, :], dtype=torch.float32)
    ds = TensorDataset(Xt)
    dl = DataLoader(ds, batch_size=batch, shuffle=False)
    preds, embeds = [], []
    with torch.no_grad():
        for (xb,) in dl:
            cls_out, _, feat = model(xb.to(DEVICE))
            preds.append(cls_out.argmax(dim=1).cpu().numpy())
            embeds.append(feat.cpu().numpy())
    return np.concatenate(preds), np.vstack(embeds)

# ============================================================================
# ## 6. 可视化工具函数

# ═══════════════════════════════════════════════════════════════════════════════
# 3. MMD — 最大均值差异最小化

# ============================================================================
# ## 7. 单组跨工况域适应实验

# ═══════════════════════════════════════════════════════════════════════════════

def mmd_rbf(X_src, X_tgt, kernel_mul=2.0, kernel_num=5):
    """
    多核RBF-MMD计算
    参考：Learning Transferable Features with Deep Adaptation Networks (DAN)
    """
    total = torch.cat([X_src, X_tgt], dim=0)
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    L2_distance = ((total0 - total1)**2).sum(2)

    # 多带宽核
    bandwidth = torch.sum(L2_distance.detach()) / (total.size(0)**2 - total.size(0))
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2_distance / bw) for bw in bandwidth_list]
    kernels = sum(kernel_val)

    n = X_src.size(0)
    m = X_tgt.size(0)
    XX = kernels[:n, :n].mean()
    YY = kernels[n:, n:].mean()
    XY = kernels[:n, n:].mean()
    YX = kernels[n:, :n].mean()
    return XX + YY - XY - YX


class MMDModel(nn.Module):
    """MMD域适应模型，与DANN共享相同骨干网络"""
    def __init__(self):
        super().__init__()
        self.feat_ext  = FeatureExtractor()
        self.label_cls = LabelClassifier()

    def forward(self, x):
        feat = self.feat_ext(x)
        out  = self.label_cls(feat)
        return out, feat


def train_mmd(X_src, y_src, X_tgt_unlabeled,
              epochs=EPOCHS_MMD, lr=LR, batch=BATCH_SIZE, mmd_weight=1.0):
    """
    MMD训练：
    - 分类损失（源域有标签）
    - MMD损失（对齐源域目标域特征分布）
    """
    Xs_t = torch.tensor(X_src[:, np.newaxis, :], dtype=torch.float32)
    ys_t = torch.tensor(y_src, dtype=torch.long)
    Xt_t = torch.tensor(X_tgt_unlabeled[:, np.newaxis, :], dtype=torch.float32)

    src_ds = TensorDataset(Xs_t, ys_t)
    tgt_ds = TensorDataset(Xt_t)
    src_dl = DataLoader(src_ds, batch_size=batch, shuffle=True, drop_last=True)
    tgt_dl = DataLoader(tgt_ds, batch_size=batch, shuffle=True, drop_last=True)

    model    = MMDModel().to(DEVICE)
    opt      = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch      = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cls_crit = nn.CrossEntropyLoss()

    cls_losses, mmd_losses = [], []

    for ep in range(epochs):
        ep_cls, ep_mmd = 0.0, 0.0
        n_batches = min(len(src_dl), len(tgt_dl))
        src_iter = iter(src_dl)
        tgt_iter = iter(tgt_dl)

        for _ in range(n_batches):
            xb_src, yb_src = next(src_iter)
            xb_src, yb_src = xb_src.to(DEVICE), yb_src.to(DEVICE)
            (xb_tgt,) = next(tgt_iter)
            xb_tgt = xb_tgt.to(DEVICE)

            opt.zero_grad()

            cls_out, feat_src = model(xb_src)
            _, feat_tgt       = model(xb_tgt)

            loss_cls = cls_crit(cls_out, yb_src)
            loss_mmd = mmd_rbf(feat_src, feat_tgt)
            loss     = loss_cls + mmd_weight * loss_mmd

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_cls += loss_cls.item()
            ep_mmd += loss_mmd.item()

        sch.step()
        cls_losses.append(ep_cls / n_batches)
        mmd_losses.append(ep_mmd / n_batches)

        if (ep + 1) % 20 == 0:
            print(f"    MMD Ep[{ep+1}/{epochs}] "
                  f"cls={ep_cls/n_batches:.4f} mmd={ep_mmd/n_batches:.4f}")

    return model, cls_losses, mmd_losses


def infer_mmd(model, X_feat, batch=256):
    model.eval()
    Xt = torch.tensor(X_feat[:, np.newaxis, :], dtype=torch.float32)
    ds = TensorDataset(Xt)
    dl = DataLoader(ds, batch_size=batch, shuffle=False)
    preds, embeds = [], []
    with torch.no_grad():
        for (xb,) in dl:
            out, feat = model(xb.to(DEVICE))
            preds.append(out.argmax(dim=1).cpu().numpy())
            embeds.append(feat.cpu().numpy())
    return np.concatenate(preds), np.vstack(embeds)

# ============================================================================
# ## 8. 主流程（手动运行）

# ═══════════════════════════════════════════════════════════════════════════════
# 4. 无适应基线（原始LSTM+SVM跨域）

# ═══════════════════════════════════════════════════════════════════════════════

class BaselineLSTM(nn.Module):
    """无域适应的基线LSTM分类器"""
    def __init__(self):
        super().__init__()
        self.feat_ext  = FeatureExtractor()
        self.label_cls = LabelClassifier()

    def forward(self, x):
        return self.label_cls(self.feat_ext(x))

    def get_embed(self, x):
        return self.feat_ext(x)


def train_baseline(X_src, y_src, epochs=EPOCHS_DANN, lr=LR, batch=BATCH_SIZE):
    Xs_t = torch.tensor(X_src[:, np.newaxis, :], dtype=torch.float32)
    ys_t = torch.tensor(y_src, dtype=torch.long)
    ds   = TensorDataset(Xs_t, ys_t)
    dl   = DataLoader(ds, batch_size=batch, shuffle=True)

    model    = BaselineLSTM().to(DEVICE)
    opt      = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch      = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit     = nn.CrossEntropyLoss()
    losses   = []

    model.train()
    for ep in range(epochs):
        ep_loss = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(xb)
        sch.step()
        losses.append(ep_loss / len(X_src))
    return model, losses


def infer_baseline(model, X_feat, batch=256):
    model.eval()
    Xt = torch.tensor(X_feat[:, np.newaxis, :], dtype=torch.float32)
    ds = TensorDataset(Xt)
    dl = DataLoader(ds, batch_size=batch, shuffle=False)
    preds, embeds = [], []
    with torch.no_grad():
        for (xb,) in dl:
            xb = xb.to(DEVICE)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
            embeds.append(model.get_embed(xb).cpu().numpy())
    return np.concatenate(preds), np.vstack(embeds)

# ═══════════════════════════════════════════════════════════════════════════════
# 5. 可视化工具

# ═══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, labels, title, save_path):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)));  ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FIGURE_FONT_SIZE)
    ax.set_yticklabels(labels, fontsize=FIGURE_FONT_SIZE)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f'{cm[i,j]}', ha='center', va='center', fontsize=FIGURE_FONT_SIZE,
                    color='white' if cm[i,j] > thresh else 'black')
    ax.set_xlabel('预测标签', fontsize=FIGURE_FONT_SIZE);  ax.set_ylabel('真实标签', fontsize=FIGURE_FONT_SIZE)
    ax.set_title(title, fontsize=FIGURE_FONT_SIZE, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI)
    plt.close()


def plot_tsne(embeds_src, embeds_tgt, y_src, y_tgt, title, save_path):
    """t-SNE可视化：对比源域和目标域的特征分布"""
    n_src = len(embeds_src)
    all_embeds = np.vstack([embeds_src, embeds_tgt])

    # 限制样本数以加快t-SNE
    max_samples = 600
    if len(all_embeds) > max_samples:
        idx = np.random.choice(len(all_embeds), max_samples, replace=False)
        src_mask = idx[idx < n_src]
        tgt_mask = idx[idx >= n_src] - n_src
        all_embeds_sub = np.vstack([embeds_src[src_mask], embeds_tgt[tgt_mask]])
        y_src_sub = y_src[src_mask]
        y_tgt_sub = y_tgt[tgt_mask]
        n_src_sub = len(src_mask)
    else:
        all_embeds_sub = all_embeds
        y_src_sub = y_src
        y_tgt_sub = y_tgt
        n_src_sub = n_src

    tsne = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30, max_iter=1000)
    coords = tsne.fit_transform(all_embeds_sub)

    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    colors = plt.cm.tab10(np.linspace(0, 1, NUM_CLASSES))

    # 左图：按域着色（域分布对齐效果）
    ax = axes[0]
    ax.scatter(coords[:n_src_sub, 0], coords[:n_src_sub, 1],
               c='steelblue', alpha=0.5, s=15, label='源域')
    ax.scatter(coords[n_src_sub:, 0], coords[n_src_sub:, 1],
               c='tomato', alpha=0.5, s=15, label='目标域')
    ax.legend(fontsize=FIGURE_FONT_SIZE);  ax.set_title(f'{title}\n域分布', fontsize=FIGURE_FONT_SIZE)
    ax.axis('off')

    # 右图：按故障类别着色
    ax = axes[1]
    for c in range(NUM_CLASSES):
        mask_s = y_src_sub == c
        mask_t = y_tgt_sub == c
        if mask_s.any():
            ax.scatter(coords[:n_src_sub][mask_s, 0], coords[:n_src_sub][mask_s, 1],
                       color=colors[c], marker='o', alpha=0.5, s=15)
        if mask_t.any():
            ax.scatter(coords[n_src_sub:][mask_t, 0], coords[n_src_sub:][mask_t, 1],
                       color=colors[c], marker='^', alpha=0.7, s=20,
                       label=FAULT_LABELS[c])
    ax.legend(fontsize=FIGURE_FONT_SIZE, ncol=2, loc='best');  ax.set_title(f'{title}\n故障类别', fontsize=FIGURE_FONT_SIZE)
    ax.axis('off')

    plt.suptitle(title, fontsize=FIGURE_FONT_SIZE, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI)
    plt.close()


def plot_loss_curves(losses_dict, title, save_path):
    """绘制多条损失曲线"""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    styles = ['-', '--', '-.', ':']
    colors_list = ['#1976D2', '#D32F2F', '#388E3C', '#F57C00']
    for i, (name, loss) in enumerate(losses_dict.items()):
        ax.plot(loss, linestyle=styles[i % 4], color=colors_list[i % 4],
                linewidth=1.5, label=name)
    ax.set_xlabel('训练轮次', fontsize=FIGURE_FONT_SIZE);  ax.set_ylabel('损失值', fontsize=FIGURE_FONT_SIZE)
    ax.set_title(title, fontsize=FIGURE_FONT_SIZE, fontweight='bold')
    ax.legend(fontsize=FIGURE_FONT_SIZE);  ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI)
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# 6. 单组跨工况域适应实验

# ═══════════════════════════════════════════════════════════════════════════════

def run_da_experiment(X_src_feat, y_src, X_tgt_feat, y_tgt,
                      src_names, tgt_name, out_dir):
    """
    对一组(3源→1目标)跨工况场景运行：
    (a) 无适应基线 (b) DANN (c) MMD
    返回三种方法的准确率
    """
    os.makedirs(out_dir, exist_ok=True)

    # 数据已归一化（22维手工特征）
    results = {}

    print(f"\n  目标工况: {tgt_name}  源工况: {'+'.join(src_names)}")

    # ── (a) 无适应基线 ────────────────────────────────────────────────────────
    print("  [a] 无适应基线 (No-Adaptation)...")
    model_base, loss_base = train_baseline(X_src_feat, y_src)
    pred_base, emb_base_src = infer_baseline(model_base, X_src_feat)
    pred_base_tgt, emb_base_tgt = infer_baseline(model_base, X_tgt_feat)
    acc_base = accuracy_score(y_tgt, pred_base_tgt)
    results['No-Adapt'] = acc_base
    print(f"    → 准确率: {acc_base*100:.2f}%")

    plot_confusion_matrix(
        confusion_matrix(y_tgt, pred_base_tgt), FAULT_LABELS,
        f'混淆矩阵 (无适应) - 测试:{tgt_name}',
        os.path.join(out_dir, 'cm_no_adapt.png')
    )

    # ── (b) DANN ──────────────────────────────────────────────────────────────
    print("  [b] DANN (Domain-Adversarial Neural Network)...")
    model_dann, loss_dann_cls, loss_dann_dom = train_dann(
        X_src_feat, y_src, X_tgt_feat
    )
    pred_dann, emb_dann_tgt = infer_dann(model_dann, X_tgt_feat)
    _, emb_dann_src = infer_dann(model_dann, X_src_feat)
    acc_dann = accuracy_score(y_tgt, pred_dann)
    results['DANN'] = acc_dann
    print(f"    → 准确率: {acc_dann*100:.2f}%")

    plot_confusion_matrix(
        confusion_matrix(y_tgt, pred_dann), FAULT_LABELS,
        f'混淆矩阵 (DANN) - 测试:{tgt_name}',
        os.path.join(out_dir, 'cm_dann.png')
    )

    # ── (c) MMD ──────────────────────────────────────────────────────────────
    print("  [c] MMD (Maximum Mean Discrepancy)...")
    model_mmd, loss_mmd_cls, loss_mmd_mmd = train_mmd(
        X_src_feat, y_src, X_tgt_feat
    )
    pred_mmd, emb_mmd_tgt = infer_mmd(model_mmd, X_tgt_feat)
    _, emb_mmd_src = infer_mmd(model_mmd, X_src_feat)
    acc_mmd = accuracy_score(y_tgt, pred_mmd)
    results['MMD'] = acc_mmd
    print(f"    → 准确率: {acc_mmd*100:.2f}%")

    plot_confusion_matrix(
        confusion_matrix(y_tgt, pred_mmd), FAULT_LABELS,
        f'混淆矩阵 (MMD) - 测试:{tgt_name}',
        os.path.join(out_dir, 'cm_mmd.png')
    )

    # ── 损失曲线 ──────────────────────────────────────────────────────────────
    plot_loss_curves(
        {'无适应(分类损失)': loss_base,
         'DANN(分类损失)': loss_dann_cls,
         'DANN(域对抗损失)': loss_dann_dom,
         'MMD(分类损失)': loss_mmd_cls},
        f'训练损失曲线 - 测试工况:{tgt_name}',
        os.path.join(out_dir, 'loss_curves.png')
    )

    # ── t-SNE可视化（DANN后） ─────────────────────────────────────────────────
    print("  [d] 绘制 t-SNE 特征分布...")
    # 限采样数量加速
    n_vis = min(300, len(X_src_feat), len(X_tgt_feat))
    idx_s = np.random.choice(len(X_src_feat), n_vis, replace=False)
    idx_t = np.random.choice(len(X_tgt_feat), n_vis, replace=False)

    plot_tsne(
        emb_base_src[idx_s], emb_base_tgt[idx_t],
        y_src[idx_s], y_tgt[idx_t],
        f'无适应特征分布 - 测试:{tgt_name}',
        os.path.join(out_dir, 'tsne_no_adapt.png')
    )
    plot_tsne(
        emb_dann_src[idx_s], emb_dann_tgt[idx_t],
        y_src[idx_s], y_tgt[idx_t],
        f'DANN适应后特征分布 - 测试:{tgt_name}',
        os.path.join(out_dir, 'tsne_dann.png')
    )
    plot_tsne(
        emb_mmd_src[idx_s], emb_mmd_tgt[idx_t],
        y_src[idx_s], y_tgt[idx_t],
        f'MMD适应后特征分布 - 测试:{tgt_name}',
        os.path.join(out_dir, 'tsne_mmd.png')
    )

    # ── 保存文字报告 ──────────────────────────────────────────────────────────
    with open(os.path.join(out_dir, 'da_report.txt'), 'w', encoding='utf-8') as f:
        f.write(f"域自适应跨工况实验报告\n")
        f.write(f"源域: {'+'.join(src_names)}  目标域: {tgt_name}\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*50 + "\n\n")
        for method, acc in results.items():
            f.write(f"{method:15s}: {acc*100:.2f}%\n")
        best = max(results, key=results.get)
        f.write(f"\n最佳方法: {best} ({results[best]*100:.2f}%)\n")
        f.write(f"域适应提升 vs 无适应基线:\n")
        for method in ['DANN', 'MMD']:
            delta = results[method] - results['No-Adapt']
            f.write(f"  {method}: {delta*100:+.2f}%\n")

        f.write(f"\n\nDANN分类详细报告:\n")
        f.write(classification_report(y_tgt, pred_dann,
                                      target_names=FAULT_LABELS, digits=4))
        f.write(f"\nMMD分类详细报告:\n")
        f.write(classification_report(y_tgt, pred_mmd,
                                      target_names=FAULT_LABELS, digits=4))

    return results

# ═══════════════════════════════════════════════════════════════════════════════
# 7. 主程序

# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print(" 基于域自适应迁移学习的轴承故障跨工况诊断")
    print(" 策略: DANN (对抗域适应) + MMD (最大均值差异)")
    print(f" 输出目录: {OUTPUT_DIR}")
    print("=" * 65)

    # ── 加载原始信号数据 ──────────────────────────────────────────────────────
    print("\n[1] 加载数据")
    raw_data = []
    files = [('X.npy','y.npy'),('X1.npy','y1.npy'),
              ('X2.npy','y2.npy'),('X3.npy','y3.npy')]
    for xf, yf in files:
        X = np.load(os.path.join(DATA_DIR, xf))
        Y = np.load(os.path.join(DATA_DIR, yf))
        if Y.ndim == 2 and Y.shape[1] > 1:
            Y = np.argmax(Y, axis=1)
        else:
            Y = Y.flatten().astype(int)
        raw_data.append((X, Y))
        print(f"  {xf}: X{X.shape}  y{Y.shape}")

    # ── 特征提取 ──────────────────────────────────────────────────────────────
    print("\n[2] 提取22维时域+频域特征 (约需1~2分钟)...")
    feat_data = []
    for i, (X_raw, y) in enumerate(raw_data):
        print(f"  工况 {CONDITION_NAMES[i]}...")
        X_feat = build_feat(X_raw)

        # 归一化（每个工况独立fit scaler）
        scaler = StandardScaler()
        X_feat = scaler.fit_transform(X_feat)

        feat_data.append((X_feat, y))
        print(f"    特征矩阵: {X_feat.shape}")

    # ── 跨工况域适应实验（4组）────────────────────────────────────────────────
    print("\n[3] 跨工况域自适应实验 (3源域→1目标域，共4组)")

    all_results = {}  # {tgt_cond: {method: acc}}

    for test_idx in range(4):
        tgt_name = CONDITION_NAMES[test_idx]
        src_names = [CONDITION_NAMES[j] for j in range(4) if j != test_idx]

        # 拼接3个源域
        X_srcs = np.vstack([feat_data[j][0] for j in range(4) if j != test_idx])
        y_srcs = np.concatenate([feat_data[j][1] for j in range(4) if j != test_idx])

        X_tgt, y_tgt = feat_data[test_idx]

        sub_dir = os.path.join(OUTPUT_DIR, f'test_{test_idx+1}_{tgt_name}')

        print(f"\n{'='*65}")
        print(f" 实验组 {test_idx+1}/4：目标工况 = {tgt_name}")
        print(f" 源域样本: {X_srcs.shape[0]}  目标域样本: {X_tgt.shape[0]}")
        print(f"{'='*65}")

        results = run_da_experiment(
            X_srcs, y_srcs, X_tgt, y_tgt,
            src_names, tgt_name, sub_dir
        )
        all_results[tgt_name] = results

    # ── 汇总对比图 ────────────────────────────────────────────────────────────
    print("\n[4] 绘制汇总对比图...")
    methods = ['No-Adapt', 'DANN', 'MMD']
    cond_labels = CONDITION_NAMES
    method_colors = ['#607D8B', '#1976D2', '#D32F2F']

    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, dpi=FIGURE_DPI)

    # 左图：分工况柱状图
    ax = axes[0]
    x = np.arange(len(cond_labels))
    width = 0.26
    for i, (method, color) in enumerate(zip(methods, method_colors)):
        accs = [all_results[cond][method]*100 for cond in cond_labels]
        bars = ax.bar(x + (i - 1)*width, accs, width,
                      label=method, color=color, edgecolor='white', linewidth=0.8)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.3,
                    f'{h:.1f}', ha='center', va='bottom', fontsize=FIGURE_FONT_SIZE,
                    fontweight='bold')
    ax.set_xticks(x);  ax.set_xticklabels(cond_labels, fontsize=FIGURE_FONT_SIZE)
    ax.set_ylim(0, 115);  ax.set_xlabel('测试工况', fontsize=FIGURE_FONT_SIZE)
    ax.set_ylabel('准确率 (%)', fontsize=FIGURE_FONT_SIZE)
    ax.set_title('跨工况分类准确率对比\n（各方法 vs 测试工况）', fontsize=FIGURE_FONT_SIZE, fontweight='bold')
    ax.legend(fontsize=FIGURE_FONT_SIZE);  ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=95, color='gray', linestyle='--', linewidth=1, alpha=0.7)

    # 右图：平均准确率折线图
    ax = axes[1]
    avg_accs = {m: np.mean([all_results[c][m] for c in cond_labels])*100
                for m in methods}
    styles_r = ['o-', 's-', '^-']
    for i, (method, color) in enumerate(zip(methods, method_colors)):
        per_cond = [all_results[c][method]*100 for c in cond_labels]
        label_map = {'No-Adapt': '无适应', 'DANN': 'DANN', 'MMD': 'MMD'}
        ax.plot(cond_labels, per_cond, styles_r[i], color=color,
                linewidth=2, markersize=8, label=f'{label_map[method]} (avg={avg_accs[method]:.1f}%)')
    ax.set_ylim(0, 110);  ax.set_xlabel('测试工况', fontsize=FIGURE_FONT_SIZE)
    ax.set_ylabel('准确率 (%)', fontsize=FIGURE_FONT_SIZE)
    ax.set_title('域自适应迁移效果折线图', fontsize=FIGURE_FONT_SIZE, fontweight='bold')
    ax.legend(fontsize=FIGURE_FONT_SIZE);  ax.grid(True, alpha=0.3)
    ax.axhline(y=95, color='gray', linestyle='--', linewidth=1, alpha=0.7)

    plt.suptitle('DANN & MMD 域自适应迁移学习 — 跨工况轴承故障诊断', 
                 fontsize=FIGURE_FONT_SIZE, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'da_comparison_summary.png'),
                dpi=FIGURE_DPI)
    plt.close()

    # ── 汇总文字报告 ──────────────────────────────────────────────────────────
    summary_path = os.path.join(OUTPUT_DIR, 'da_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("域自适应迁移学习跨工况诊断汇总报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*65 + "\n\n")
        f.write(f"{'测试工况':<12}" +
                "".join(f"{m:>12}" for m in methods) + "\n")
        f.write("-"*48 + "\n")
        for cond in cond_labels:
            row = f"{cond:<12}"
            for m in methods:
                row += f"{all_results[cond][m]*100:>11.2f}%"
            f.write(row + "\n")
        f.write("-"*48 + "\n")
        f.write(f"{'平均':<12}")
        for m in methods:
            f.write(f"{avg_accs[m]:>11.2f}%")
        f.write("\n\n")
        f.write("域适应提升幅度 (vs No-Adapt 基线):\n")
        for m in ['DANN', 'MMD']:
            delta = avg_accs[m] - avg_accs['No-Adapt']
            f.write(f"  {m}: {delta:+.2f}% (平均)\n")
            for cond in cond_labels:
                d = (all_results[cond][m] - all_results[cond]['No-Adapt'])*100
                f.write(f"    {cond}: {d:+.2f}%\n")

    # ── 终端汇总输出 ──────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print(" 最终结果汇总")
    print("="*65)
    print(f"{'测试工况':<12}" + "".join(f"{m:>12}" for m in methods))
    print("-"*48)
    for cond in cond_labels:
        row = f"{cond:<12}"
        for m in methods:
            row += f"{all_results[cond][m]*100:>11.2f}%"
        print(row)
    print("-"*48)
    row = f"{'平均':<12}"
    for m in methods:
        row += f"{avg_accs[m]:>11.2f}%"
    print(row)

    print(f"\n域适应提升 (vs 无适应基线):")
    for m in ['DANN','MMD']:
        delta = avg_accs[m] - avg_accs['No-Adapt']
        print(f"  {m}: {delta:+.2f}%")

    print(f"\n所有结果保存至: {OUTPUT_DIR}")
    print("文件夹结构:")
    print("  da_results/")
    print("  ├── test_1_1730rpm/  ← cm_*.png | loss_curves.png | tsne_*.png | da_report.txt")
    print("  ├── test_2_1750rpm/")
    print("  ├── test_3_1772rpm/")
    print("  ├── test_4_1797rpm/")
    print("  ├── da_comparison_summary.png  ← 汇总对比图")
    print("  └── da_summary.txt             ← 汇总文字报告")


# 如需完整复现实验，取消下一行注释：
# main()

# ============================================================================
# ## 9. 单独生成图 4.8

# 图4.8：1797 r/min目标工况下无适应基线 t-SNE 特征分布
from pathlib import Path

FIG48_PATH = Path.cwd() / "图4.8_1797rmin目标工况下无适应基线t-SNE特征分布.png"

def generate_fig48_no_adapt_tsne(output_path=FIG48_PATH, target_idx=3, n_vis=300):
    """只训练无适应基线并生成图4.8，不改变模型结构与训练参数。"""
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    files = [("X.npy", "y.npy"), ("X1.npy", "y1.npy"), ("X2.npy", "y2.npy"), ("X3.npy", "y3.npy")]
    feat_data = []
    for xf, yf in files:
        X = np.load(os.path.join(DATA_DIR, xf))
        y = np.load(os.path.join(DATA_DIR, yf))
        y = np.argmax(y, axis=1) if y.ndim == 2 and y.shape[1] > 1 else y.flatten().astype(int)
        X_feat = StandardScaler().fit_transform(build_feat(X))
        feat_data.append((X_feat, y))

    X_src = np.vstack([feat_data[i][0] for i in range(4) if i != target_idx])
    y_src = np.concatenate([feat_data[i][1] for i in range(4) if i != target_idx])
    X_tgt, y_tgt = feat_data[target_idx]

    model_base, _ = train_baseline(X_src, y_src)
    _, emb_src = infer_baseline(model_base, X_src)
    _, emb_tgt = infer_baseline(model_base, X_tgt)

    rng = np.random.default_rng(RANDOM_SEED)
    n_vis = min(n_vis, len(emb_src), len(emb_tgt))
    idx_s = rng.choice(len(emb_src), n_vis, replace=False)
    idx_t = rng.choice(len(emb_tgt), n_vis, replace=False)
    emb_src_sub, emb_tgt_sub = emb_src[idx_s], emb_tgt[idx_t]
    y_src_sub, y_tgt_sub = y_src[idx_s], y_tgt[idx_t]

    try:
        coords = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30, max_iter=1000, init="pca", learning_rate="auto").fit_transform(np.vstack([emb_src_sub, emb_tgt_sub]))
    except TypeError:
        coords = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30, n_iter=1000, init="pca", learning_rate="auto").fit_transform(np.vstack([emb_src_sub, emb_tgt_sub]))
    coords_src, coords_tgt = coords[:n_vis], coords[n_vis:]

    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    fig.suptitle("图4.8 1797 r/min目标工况下无适应基线t-SNE特征分布", fontsize=FIGURE_FONT_SIZE, y=1.02)

    ax = axes[0]
    ax.scatter(coords_src[:, 0], coords_src[:, 1], c="#4E79A7", s=26, alpha=0.58, marker="o", label="源域（1730/1750/1772 r/min）")
    ax.scatter(coords_tgt[:, 0], coords_tgt[:, 1], c="#E15759", s=30, alpha=0.68, marker="^", label="目标域（1797 r/min）")
    ax.set_title("(a) 源域与目标域分布", fontsize=FIGURE_FONT_SIZE)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.8)
    ax.legend(fontsize=FIGURE_FONT_SIZE)

    ax = axes[1]
    colors = plt.cm.tab10(np.linspace(0, 1, NUM_CLASSES))
    for cls_idx, label in enumerate(FAULT_LABELS):
        src_mask = y_src_sub == cls_idx
        tgt_mask = y_tgt_sub == cls_idx
        if src_mask.any():
            ax.scatter(coords_src[src_mask, 0], coords_src[src_mask, 1], color=colors[cls_idx], marker="o", alpha=0.42, s=22)
        if tgt_mask.any():
            ax.scatter(coords_tgt[tgt_mask, 0], coords_tgt[tgt_mask, 1], color=colors[cls_idx], marker="^", alpha=0.78, s=30, label=label)
    ax.set_title("(b) 故障类别分布", fontsize=FIGURE_FONT_SIZE)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.8)
    ax.legend(ncol=2, fontsize=FIGURE_FONT_SIZE)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path

# 运行本单元即可单独生成图4.8
# generate_fig48_no_adapt_tsne()




