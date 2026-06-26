# -*- coding: utf-8 -*-
# 由 毕设代码.ipynb 转出，用于《基于迁移学习的轴承故障诊断系统设计》附件提交。
# 可通过环境变量 BEARING_DATA_DIR 和 BEARING_OUTPUT_DIR 覆盖数据与输出路径。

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
  4. 对比实验：无适应 vs DANN vs MMD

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


# ═══════════════════════════════════════════════════════════════════════════════
# 1. 特征提取（22维）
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


# ═══════════════════════════════════════════════════════════════════════════════
# 2. DANN — 梯度反转层 + 域对抗网络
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
            nn.Linear(embed, 32), nn.ReLU(),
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
            nn.Linear(embed, 32), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)    # 0=源域, 1=目标域
        )
    def forward(self, x, lam=1.0):
        return self.net(grad_reverse(x, lam))


class DANNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat_ext   = FeatureExtractor()
        self.label_cls  = LabelClassifier()
        self.domain_cls = DomainClassifier()

    def forward(self, x, lam=1.0):
        feat = self.feat_ext(x)
        return self.label_cls(feat), self.domain_cls(feat, lam), feat


def compute_lambda(epoch, total_epochs, gamma=10.0):
    """渐进式 λ 调度（从0增长到1）"""
    p = epoch / total_epochs
    return 2.0 / (1.0 + np.exp(-gamma * p)) - 1.0


def train_dann(X_src, y_src, X_tgt_unlabeled,
               epochs=EPOCHS_DANN, lr=LR, batch=BATCH_SIZE):
    """DANN训练（源域有标签 + 目标域无标签）"""
    Xs_t = torch.tensor(X_src[:, np.newaxis, :], dtype=torch.float32)
    ys_t = torch.tensor(y_src, dtype=torch.long)
    Xt_t = torch.tensor(X_tgt_unlabeled[:, np.newaxis, :], dtype=torch.float32)

    src_dl = DataLoader(TensorDataset(Xs_t, ys_t),
                        batch_size=batch, shuffle=True, drop_last=True)
    tgt_dl = DataLoader(TensorDataset(Xt_t),
                        batch_size=batch, shuffle=True, drop_last=True)

    model    = DANNModel().to(DEVICE)
    opt      = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch      = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cls_crit = nn.CrossEntropyLoss()
    dom_crit = nn.CrossEntropyLoss()

    cls_losses, dom_losses = [], []
    model.train()

    for ep in range(epochs):
        lam = compute_lambda(ep, epochs)
        ep_cls, ep_dom = 0.0, 0.0
        n_batches = min(len(src_dl), len(tgt_dl))
        src_iter = iter(src_dl);  tgt_iter = iter(tgt_dl)

        for _ in range(n_batches):
            xb_s, yb_s = next(src_iter)
            xb_s, yb_s = xb_s.to(DEVICE), yb_s.to(DEVICE)
            (xb_t,) = next(tgt_iter)
            xb_t = xb_t.to(DEVICE)

            opt.zero_grad()
            cls_out, dom_out_s, _ = model(xb_s, lam)
            _, dom_out_t, _       = model(xb_t, lam)

            loss_cls = cls_crit(cls_out, yb_s)
            loss_dom = (dom_crit(dom_out_s, torch.zeros(xb_s.size(0), dtype=torch.long).to(DEVICE)) +
                        dom_crit(dom_out_t, torch.ones(xb_t.size(0),  dtype=torch.long).to(DEVICE))) * 0.5

            (loss_cls + loss_dom).backward()
            opt.step()
            ep_cls += loss_cls.item();  ep_dom += loss_dom.item()

        sch.step()
        cls_losses.append(ep_cls / n_batches)
        dom_losses.append(ep_dom / n_batches)
        if (ep + 1) % 20 == 0:
            print(f"    DANN Ep[{ep+1}/{epochs}] λ={lam:.3f} "
                  f"cls={ep_cls/n_batches:.4f} dom={ep_dom/n_batches:.4f}")

    return model, cls_losses, dom_losses


def infer_dann(model, X_feat, batch=256):
    model.eval()
    dl = DataLoader(TensorDataset(
        torch.tensor(X_feat[:, np.newaxis, :], dtype=torch.float32)),
        batch_size=batch, shuffle=False)
    preds, embeds = [], []
    with torch.no_grad():
        for (xb,) in dl:
            cls_out, _, feat = model(xb.to(DEVICE))
            preds.append(cls_out.argmax(dim=1).cpu().numpy())
            embeds.append(feat.cpu().numpy())
    return np.concatenate(preds), np.vstack(embeds)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. MMD — 最大均值差异最小化
# ═══════════════════════════════════════════════════════════════════════════════

def mmd_rbf(X_src, X_tgt, kernel_mul=2.0, kernel_num=5):
    """多核 RBF-MMD（参考 DAN 论文）"""
    total  = torch.cat([X_src, X_tgt], dim=0)
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    L2     = ((total0 - total1)**2).sum(2)

    bandwidth = torch.sum(L2.detach()) / (total.size(0)**2 - total.size(0))
    bandwidth /= kernel_mul ** (kernel_num // 2)
    kernels = sum(torch.exp(-L2 / (bandwidth * (kernel_mul**i)))
                  for i in range(kernel_num))

    n = X_src.size(0)
    return (kernels[:n,:n].mean() + kernels[n:,n:].mean()
            - kernels[:n,n:].mean() - kernels[n:,:n].mean())


class MMDModel(nn.Module):
    """MMD域适应模型"""
    def __init__(self):
        super().__init__()
        self.feat_ext  = FeatureExtractor()
        self.label_cls = LabelClassifier()

    def forward(self, x):
        feat = self.feat_ext(x)
        return self.label_cls(feat), feat


def train_mmd(X_src, y_src, X_tgt_unlabeled,
              epochs=EPOCHS_MMD, lr=LR, batch=BATCH_SIZE, mmd_weight=1.0):
    """MMD训练（分类损失 + MMD分布对齐损失）"""
    Xs_t = torch.tensor(X_src[:, np.newaxis, :], dtype=torch.float32)
    ys_t = torch.tensor(y_src, dtype=torch.long)
    Xt_t = torch.tensor(X_tgt_unlabeled[:, np.newaxis, :], dtype=torch.float32)

    src_dl = DataLoader(TensorDataset(Xs_t, ys_t),
                        batch_size=batch, shuffle=True, drop_last=True)
    tgt_dl = DataLoader(TensorDataset(Xt_t),
                        batch_size=batch, shuffle=True, drop_last=True)

    model    = MMDModel().to(DEVICE)
    opt      = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch      = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cls_crit = nn.CrossEntropyLoss()

    cls_losses, mmd_losses = [], []

    for ep in range(epochs):
        ep_cls, ep_mmd = 0.0, 0.0
        n_batches = min(len(src_dl), len(tgt_dl))
        src_iter = iter(src_dl);  tgt_iter = iter(tgt_dl)

        for _ in range(n_batches):
            xb_s, yb_s = next(src_iter)
            xb_s, yb_s = xb_s.to(DEVICE), yb_s.to(DEVICE)
            (xb_t,) = next(tgt_iter)
            xb_t = xb_t.to(DEVICE)

            opt.zero_grad()
            cls_out, feat_s = model(xb_s)
            _, feat_t       = model(xb_t)

            loss_cls = cls_crit(cls_out, yb_s)
            loss_mmd = mmd_rbf(feat_s, feat_t)
            loss     = loss_cls + mmd_weight * loss_mmd

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_cls += loss_cls.item();  ep_mmd += loss_mmd.item()

        sch.step()
        cls_losses.append(ep_cls / n_batches)
        mmd_losses.append(ep_mmd / n_batches)
        if (ep + 1) % 20 == 0:
            print(f"    MMD Ep[{ep+1}/{epochs}] "
                  f"cls={ep_cls/n_batches:.4f} mmd={ep_mmd/n_batches:.4f}")

    return model, cls_losses, mmd_losses


def infer_mmd(model, X_feat, batch=256):
    model.eval()
    dl = DataLoader(TensorDataset(
        torch.tensor(X_feat[:, np.newaxis, :], dtype=torch.float32)),
        batch_size=batch, shuffle=False)
    preds, embeds = [], []
    with torch.no_grad():
        for (xb,) in dl:
            out, feat = model(xb.to(DEVICE))
            preds.append(out.argmax(dim=1).cpu().numpy())
            embeds.append(feat.cpu().numpy())
    return np.concatenate(preds), np.vstack(embeds)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. 无适应基线（Not-DA LSTM分类器）
# ═══════════════════════════════════════════════════════════════════════════════

class BaselineLSTM(nn.Module):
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
    dl   = DataLoader(TensorDataset(Xs_t, ys_t), batch_size=batch, shuffle=True)

    model  = BaselineLSTM().to(DEVICE)
    opt    = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch    = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit   = nn.CrossEntropyLoss()
    losses = []

    model.train()
    for ep in range(epochs):
        ep_loss = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward();  opt.step()
            ep_loss += loss.item() * len(xb)
        sch.step()
        losses.append(ep_loss / len(X_src))
    return model, losses


def infer_baseline(model, X_feat, batch=256):
    model.eval()
    dl = DataLoader(TensorDataset(
        torch.tensor(X_feat[:, np.newaxis, :], dtype=torch.float32)),
        batch_size=batch, shuffle=False)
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
    """t-SNE双子图：域分布 + 故障类别分布"""
    n_src = len(embeds_src)
    all_embeds = np.vstack([embeds_src, embeds_tgt])

    max_samples = 600
    if len(all_embeds) > max_samples:
        idx       = np.random.choice(len(all_embeds), max_samples, replace=False)
        src_mask  = idx[idx < n_src]
        tgt_mask  = idx[idx >= n_src] - n_src
        all_embeds_sub = np.vstack([embeds_src[src_mask], embeds_tgt[tgt_mask]])
        y_src_sub = y_src[src_mask];  y_tgt_sub = y_tgt[tgt_mask]
        n_src_sub = len(src_mask)
    else:
        all_embeds_sub = all_embeds
        y_src_sub = y_src;  y_tgt_sub = y_tgt;  n_src_sub = n_src

    tsne   = TSNE(n_components=2, random_state=RANDOM_SEED,
                  perplexity=30, max_iter=1000)
    coords = tsne.fit_transform(all_embeds_sub)
    colors = plt.cm.tab10(np.linspace(0, 1, NUM_CLASSES))

    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, dpi=FIGURE_DPI)

    # 左：按域着色
    ax = axes[0]
    ax.scatter(coords[:n_src_sub,0], coords[:n_src_sub,1],
               c='steelblue', alpha=0.5, s=15, label='源域 (Source)')
    ax.scatter(coords[n_src_sub:,0], coords[n_src_sub:,1],
               c='tomato', alpha=0.5, s=15, label='目标域 (Target)')
    ax.legend(fontsize=FIGURE_FONT_SIZE);  ax.set_title(f'{title}\n域分布', fontsize=FIGURE_FONT_SIZE)
    ax.axis('off')

    # 右：按类别着色
    ax = axes[1]
    for c in range(NUM_CLASSES):
        ms = y_src_sub == c;  mt = y_tgt_sub == c
        if ms.any():
            ax.scatter(coords[:n_src_sub][ms,0], coords[:n_src_sub][ms,1],
                       color=colors[c], marker='o', alpha=0.5, s=15)
        if mt.any():
            ax.scatter(coords[n_src_sub:][mt,0], coords[n_src_sub:][mt,1],
                       color=colors[c], marker='^', alpha=0.7, s=20,
                       label=FAULT_LABELS[c])
    ax.legend(fontsize=FIGURE_FONT_SIZE, ncol=2);  ax.set_title(f'{title}\n故障类别', fontsize=FIGURE_FONT_SIZE)
    ax.axis('off')

    plt.suptitle(title, fontsize=FIGURE_FONT_SIZE, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIGURE_DPI)
    plt.close()


def plot_loss_curves(losses_dict, title, save_path):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    for i, (name, loss) in enumerate(losses_dict.items()):
        ax.plot(loss, linewidth=1.5, label=name)
    ax.set_xlabel('Epoch', fontsize=FIGURE_FONT_SIZE);  ax.set_ylabel('Loss', fontsize=FIGURE_FONT_SIZE)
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
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    print(f"\n  目标工况: {tgt_name}  源工况: {'+'.join(src_names)}")

    # (a) 无适应基线
    print("  [a] 无适应基线 (No-Adaptation)...")
    model_base, loss_base = train_baseline(X_src_feat, y_src)
    _, emb_base_src = infer_baseline(model_base, X_src_feat)
    pred_base_tgt, emb_base_tgt = infer_baseline(model_base, X_tgt_feat)
    acc_base = accuracy_score(y_tgt, pred_base_tgt)
    results['No-Adapt'] = acc_base
    print(f"    → 准确率: {acc_base*100:.2f}%")
    plot_confusion_matrix(confusion_matrix(y_tgt, pred_base_tgt), FAULT_LABELS,
        f'混淆矩阵 (无适应) - 测试:{tgt_name}', os.path.join(out_dir, 'cm_no_adapt.png'))

    # (b) DANN
    print("  [b] DANN (Domain-Adversarial Neural Network)...")
    model_dann, loss_dann_cls, loss_dann_dom = train_dann(X_src_feat, y_src, X_tgt_feat)
    pred_dann, emb_dann_tgt = infer_dann(model_dann, X_tgt_feat)
    _, emb_dann_src = infer_dann(model_dann, X_src_feat)
    acc_dann = accuracy_score(y_tgt, pred_dann)
    results['DANN'] = acc_dann
    print(f"    → 准确率: {acc_dann*100:.2f}%")
    plot_confusion_matrix(confusion_matrix(y_tgt, pred_dann), FAULT_LABELS,
        f'混淆矩阵 (DANN) - 测试:{tgt_name}', os.path.join(out_dir, 'cm_dann.png'))

    # (c) MMD
    print("  [c] MMD (Maximum Mean Discrepancy)...")
    model_mmd, loss_mmd_cls, loss_mmd_mmd = train_mmd(X_src_feat, y_src, X_tgt_feat)
    pred_mmd, emb_mmd_tgt = infer_mmd(model_mmd, X_tgt_feat)
    _, emb_mmd_src = infer_mmd(model_mmd, X_src_feat)
    acc_mmd = accuracy_score(y_tgt, pred_mmd)
    results['MMD'] = acc_mmd
    print(f"    → 准确率: {acc_mmd*100:.2f}%")
    plot_confusion_matrix(confusion_matrix(y_tgt, pred_mmd), FAULT_LABELS,
        f'混淆矩阵 (MMD) - 测试:{tgt_name}', os.path.join(out_dir, 'cm_mmd.png'))

    # 损失曲线
    plot_loss_curves({'No-Adapt(cls)': loss_base,
                      'DANN(cls)': loss_dann_cls,
                      'DANN(dom)': loss_dann_dom,
                      'MMD(cls)': loss_mmd_cls},
        f'训练损失曲线 - 测试工况:{tgt_name}', os.path.join(out_dir, 'loss_curves.png'))

    # t-SNE 可视化
    print("  [d] 绘制 t-SNE 特征分布...")
    n_vis = min(300, len(X_src_feat), len(X_tgt_feat))
    idx_s = np.random.choice(len(X_src_feat), n_vis, replace=False)
    idx_t = np.random.choice(len(X_tgt_feat), n_vis, replace=False)
    plot_tsne(emb_base_src[idx_s], emb_base_tgt[idx_t], y_src[idx_s], y_tgt[idx_t],
        f'无适应特征分布 - 测试:{tgt_name}', os.path.join(out_dir, 'tsne_no_adapt.png'))
    plot_tsne(emb_dann_src[idx_s], emb_dann_tgt[idx_t], y_src[idx_s], y_tgt[idx_t],
        f'DANN适应后特征分布 - 测试:{tgt_name}', os.path.join(out_dir, 'tsne_dann.png'))
    plot_tsne(emb_mmd_src[idx_s], emb_mmd_tgt[idx_t], y_src[idx_s], y_tgt[idx_t],
        f'MMD适应后特征分布 - 测试:{tgt_name}', os.path.join(out_dir, 'tsne_mmd.png'))

    # 文字报告
    with open(os.path.join(out_dir, 'da_report.txt'), 'w', encoding='utf-8') as f:
        f.write(f"域自适应跨工况实验报告\n源域: {'+'.join(src_names)}  目标域: {tgt_name}\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*50}\n\n")
        for method, acc in results.items():
            f.write(f"{method:15s}: {acc*100:.2f}%\n")
        best = max(results, key=results.get)
        f.write(f"\n最佳方法: {best} ({results[best]*100:.2f}%)\n")
        for method in ['DANN', 'MMD']:
            f.write(f"  {method} vs No-Adapt: {(results[method]-results['No-Adapt'])*100:+.2f}%\n")
        f.write(f"\nDANN详细报告:\n{classification_report(y_tgt, pred_dann, target_names=FAULT_LABELS, digits=4)}")
        f.write(f"\nMMD详细报告:\n{classification_report(y_tgt, pred_mmd, target_names=FAULT_LABELS, digits=4)}")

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

    # 加载原始信号
    print("\n[1] 加载数据")
    raw_data = []
    for xf, yf in [('X.npy','y.npy'),('X1.npy','y1.npy'),
                    ('X2.npy','y2.npy'),('X3.npy','y3.npy')]:
        X = np.load(os.path.join(DATA_DIR, xf))
        Y = np.load(os.path.join(DATA_DIR, yf))
        if Y.ndim == 2 and Y.shape[1] > 1:
            Y = np.argmax(Y, axis=1)
        else:
            Y = Y.flatten().astype(int)
        raw_data.append((X, Y))
        print(f"  {xf}: X{X.shape}  y{Y.shape}")

    # 特征提取
    print("\n[2] 提取22维时域+频域特征...")
    feat_data = []
    for i, (X_raw, y) in enumerate(raw_data):
        print(f"  工况 {CONDITION_NAMES[i]}...")
        X_feat = StandardScaler().fit_transform(build_feat(X_raw))
        feat_data.append((X_feat, y))
        print(f"    → {X_feat.shape}")

    # 跨工况域适应实验（4组）
    print("\n[3] 跨工况域自适应实验 (3源域→1目标域，共4组)")
    all_results = {}

    for test_idx in range(4):
        tgt_name  = CONDITION_NAMES[test_idx]
        src_names = [CONDITION_NAMES[j] for j in range(4) if j != test_idx]
        X_srcs = np.vstack([feat_data[j][0] for j in range(4) if j != test_idx])
        y_srcs = np.concatenate([feat_data[j][1] for j in range(4) if j != test_idx])
        X_tgt, y_tgt = feat_data[test_idx]

        print(f"\n{'='*65}")
        print(f" 实验组 {test_idx+1}/4：目标工况 = {tgt_name}")
        print(f" 源域: {X_srcs.shape[0]} 样本  目标域: {X_tgt.shape[0]} 样本")
        print(f"{'='*65}")

        all_results[tgt_name] = run_da_experiment(
            X_srcs, y_srcs, X_tgt, y_tgt,
            src_names, tgt_name,
            os.path.join(OUTPUT_DIR, f'test_{test_idx+1}_{tgt_name}')
        )

    # 汇总对比图
    print("\n[4] 绘制汇总对比图...")
    methods       = ['No-Adapt', 'DANN', 'MMD']
    method_colors = ['#607D8B', '#1976D2', '#D32F2F']
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    x = np.arange(len(CONDITION_NAMES));  width = 0.26

    ax = axes[0]
    for i, (m, c) in enumerate(zip(methods, method_colors)):
        accs = [all_results[cond][m]*100 for cond in CONDITION_NAMES]
        bars = ax.bar(x + (i-1)*width, accs, width, label=m, color=c,
                      edgecolor='white', linewidth=0.8)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+0.3,
                    f'{h:.1f}', ha='center', va='bottom', fontsize=FIGURE_FONT_SIZE, fontweight='bold')
    ax.set_xticks(x);  ax.set_xticklabels(CONDITION_NAMES)
    ax.set_ylim(0, 115);  ax.axhline(y=95, color='gray', linestyle='--', lw=1, alpha=0.7)
    ax.set_xlabel('测试工况', fontsize=FIGURE_FONT_SIZE);  ax.set_ylabel('准确率 (%)', fontsize=FIGURE_FONT_SIZE)
    ax.set_title('跨工况分类准确率对比', fontsize=FIGURE_FONT_SIZE, fontweight='bold')
    ax.legend(fontsize=FIGURE_FONT_SIZE);  ax.grid(axis='y', alpha=0.3)

    ax = axes[1]
    avg_accs = {m: np.mean([all_results[c][m] for c in CONDITION_NAMES])*100 for m in methods}
    for i, (m, c) in enumerate(zip(methods, method_colors)):
        per_cond = [all_results[cond][m]*100 for cond in CONDITION_NAMES]
        ax.plot(CONDITION_NAMES, per_cond, ['o-','s-','^-'][i], color=c,
                linewidth=2, markersize=8, label=f'{m} (avg={avg_accs[m]:.1f}%)')
    ax.set_ylim(0, 110);  ax.axhline(y=95, color='gray', linestyle='--', lw=1, alpha=0.7)
    ax.set_xlabel('测试工况', fontsize=FIGURE_FONT_SIZE);  ax.set_ylabel('准确率 (%)', fontsize=FIGURE_FONT_SIZE)
    ax.set_title('域自适应迁移效果', fontsize=FIGURE_FONT_SIZE, fontweight='bold')
    ax.legend(fontsize=FIGURE_FONT_SIZE);  ax.grid(True, alpha=0.3)

    plt.suptitle('DANN & MMD 域自适应迁移学习 — 跨工况轴承故障诊断',
                 fontsize=FIGURE_FONT_SIZE, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'da_comparison_summary.png'),
                dpi=FIGURE_DPI)
    plt.close()

    # 汇总文字报告
    with open(os.path.join(OUTPUT_DIR, 'da_summary.txt'), 'w', encoding='utf-8') as f:
        f.write("域自适应迁移学习跨工况诊断汇总报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*65}\n\n")
        f.write(f"{'测试工况':<12}" + "".join(f"{m:>12}" for m in methods) + "\n")
        f.write("-"*48 + "\n")
        for cond in CONDITION_NAMES:
            f.write(f"{cond:<12}" + "".join(f"{all_results[cond][m]*100:>11.2f}%" for m in methods) + "\n")
        f.write("-"*48 + "\n")
        f.write(f"{'平均':<12}" + "".join(f"{avg_accs[m]:>11.2f}%" for m in methods) + "\n\n")
        for m in ['DANN','MMD']:
            delta = avg_accs[m] - avg_accs['No-Adapt']
            f.write(f"{m} vs No-Adapt 平均提升: {delta:+.2f}%\n")

    # 终端输出
    print(f"\n{'='*65}\n 最终结果汇总\n{'='*65}")
    print(f"{'测试工况':<12}" + "".join(f"{m:>12}" for m in methods))
    print("-"*48)
    for cond in CONDITION_NAMES:
        print(f"{cond:<12}" + "".join(f"{all_results[cond][m]*100:>11.2f}%" for m in methods))
    print("-"*48)
    print(f"{'平均':<12}" + "".join(f"{avg_accs[m]:>11.2f}%" for m in methods))
    print(f"\n域适应提升 (vs No-Adapt):")
    for m in ['DANN','MMD']:
        print(f"  {m}: {avg_accs[m]-avg_accs['No-Adapt']:+.2f}%")
    print(f"\n结果保存至: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()




