<div align="center">

# Deep Learning with Differential Privacy

[![License](https://img.shields.io/badge/license-MIT-blue?style=for-the-badge)](#授權)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Opacus](https://img.shields.io/badge/Opacus-1.5-9146FF?style=for-the-badge)](https://opacus.ai)

</div>

## 總覽

本專案為隱私資訊安全課程 **HW2：Deep Learning with Differential Privacy** 的實作，
對應 Abadi 等人於 2016 的論文〈Deep Learning with Differential Privacy〉
所提出的 **DP-SGD** 演算法，於 MNIST 上量測「隱私強度 ε 與模型準確率」之間的取捨。

核心技術選擇：以 **Opacus (PyTorch)** 取代論文中使用的 TensorFlow Privacy，
原因是 Opacus 維護活躍、API 乾淨、且於 Apple Silicon 上相容性較佳。

### **實驗**
- 一組非私有 SGD **baseline**
- 三組 **DP-SGD**：目標 ε ∈ {0.5, 2, 8}，δ = 1e-5
- 每組配置跑 **3 個 seed**，同一 seed 內共用初始權重

### **擾動方式**
- 對每筆樣本的梯度做 L2 裁剪（C = 1.0）
- 加入高斯雜訊 N(0, σ²C²·I)
- 用 RDP accountant 追蹤 (ε, δ)

### **輸出**
- `results/summary.csv`：跨 seed 聚合（mean / std）
- `results/per_seed_summary.csv`：逐 seed 最終 epoch
- `results/metrics.csv`：每 epoch 長表
- `results/figures/*.png`：acc-vs-epoch、acc-vs-epsilon 圖

## 主要結果

<details>
<summary><strong>展開查看聚合結果</strong></summary>

<br>

| 實驗 | 模式 | σ | 目標 ε | 最終 ε | 測試準確率（mean ± σ, n=3） |
|:---:|:---:|:---:|:---:|:---:|:---:|
| baseline | baseline | — | — | ∞ | 69.08% ± 50.00 pp |
| dp_eps_0.5 | DP-SGD | 2.1094 | 0.50 | 0.495 ± 0.000 | 88.79% ± 0.06 pp |
| dp_eps_2.0 | DP-SGD | 0.8997 | 2.00 | 1.994 ± 0.000 | 95.97% ± 0.21 pp |
| dp_eps_8.0 | DP-SGD | 0.5713 | 8.00 | 7.983 ± 0.000 | 96.89% ± 0.15 pp |

> Baseline 在 3 個 seed 中有 1 個發散（seed 2，0.1135）；
> 這反映了 lr=0.1 + momentum=0.9 的脆弱性，而非 DP 機制本身。
> DP 實驗則穩定得多，跨 seed 的最大標準差僅 0.21 pp。

</details>

<br/>

## 系統需求

| 項目 | 需求 |
|------|------|
| 作業系統 | macOS / Linux |
| Python | 3.11 |
| 套件管理 | [uv](https://github.com/astral-sh/uv) |


<br/><br/>

---

<br/><br/>

## 開發環境建置

### 環境安裝
```bash
# clone 專案
git clone https://github.com/xinshoutw/ntust-114-2-security-hw2
cd ntust-114-2-security-hw2

# 安裝 uv（若尚未安裝）
brew install uv  # macOS
# 或: curl -LsSf https://astral.sh/uv/install.sh | sh

# 安裝依賴（會依 pyproject.toml / uv.lock 建立 .venv）
uv sync
```

### 單一組態訓練
```bash
# 非私有 baseline
uv run dp-train --mode baseline --epochs 15

# 指定 noise multiplier 的 DP-SGD
uv run dp-train --mode dp --noise-multiplier 1.0 --epochs 15

# 指定目標 ε，讓程式自動求 σ
uv run dp-train --mode dp --target-epsilon 2 --epochs 15
```

### 批次實驗
```bash
# 跑完 4 種組態 × 3 seed，並輸出 CSV 與圖表
uv run python scripts/run_experiments.py
```

## 專案架構

```
security/
├── src/
│   └── dp_mnist/
│       ├── data.py             # MNIST 載入（train / test split）
│       ├── model.py            # CNN 架構（~26k 參數，無 BatchNorm）
│       ├── train.py            # 非私有 baseline 訓練迴圈
│       ├── dp_train.py         # DP-SGD 訓練迴圈（Opacus PrivacyEngine）
│       ├── privacy.py          # 由目標 ε 反解 σ 的 RDP accountant
│       ├── seeding.py          # Python / NumPy / Torch RNG 同步
│       └── main.py             # CLI 入口（dp-train 指令）
├── scripts/
│   └── run_experiments.py      # 批次跑全部 seed × config
├── results/
│   ├── summary.csv             # 跨 seed 聚合
│   ├── per_seed_summary.csv    # 逐 seed 最終 epoch
│   ├── metrics.csv             # 每 epoch 長表
│   ├── runtime_meta.json       # 硬體 / 版本 / 時間
│   ├── runs/seed_*/            # 每次執行的原始 JSON
│   └── figures/                # acc_vs_epoch.png、acc_vs_epsilon.png
├── pyproject.toml              # uv 管理
└── .python-version
```

## 實作要點

| 模組 | 對應論文／套件 |
|------|---------------|
| `dp_train.py` | Abadi et al. 2016, Algorithm 1；Opacus `PrivacyEngine` |
| `privacy.py` | Opacus `get_noise_multiplier()`（RDP / moments accountant） |
| `model.py` | 論文 §4.1 MNIST CNN 變體，純 Conv + FC，無 BatchNorm |
| `seeding.py` | Python / NumPy / Torch + CUDA 的 RNG 同步 |
| `run_experiments.py` | 同 seed 共用 `state_dict` 作為初始權重 |

## 注意事項

- `PrivacyEngine` 以預設 `secure_mode=False` 建立。(ε, δ) 為**分析值**，
  假設理想高斯機制與密碼學安全的 RNG。
- Baseline 與 DP-SGD 使用不同 optimizer（baseline: SGD+momentum；DP: SGD 無 momentum），
  兩者之間的準確率差距同時包含「隱私機制」與「optimizer 改變」兩個因素；
  DP 實驗彼此之間的比較才能純粹歸因於 σ / ε。
