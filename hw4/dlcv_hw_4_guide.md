# DLCV 2025 Fall - Homework 4 Guide（PPT 對應整理）

## 📖 Slide 1-2: 作業簡介與結構
- 本作業共兩大題：
  - Problem 1：Video-based pose estimation using DUSt3R
  - Problem 2：Sparse-view 3D Gaussian Splatting
- 各佔總分 50%，皆包含實作 + 報告
- 評分架構：
  - Problem 1：30% 報告 + 20% 測試
  - Problem 2：50% 報告

---

## 🎯 Slide 3: Problem 1 概述
- 主題：影片生成模型能否幫助姿態估計？
- 挑戰：DUSt3R 在 wide-baseline 圖像對下效果差
- 解法：利用 InterPose 插值後圖像序列改善視覺匹配
- 實作任務：對原圖像對與插值影像序列個別執行 DUSt3R 並分析差異

---

## 🧪 Slide 4-6: Problem 1 評估與報告
### 📈 評估指標：
- Mean Rotation Error (MRE)
- R Accuracy
- AUC
- 執行指令：`bash scripts/public/run_check_metrics.sh`

### 📑 報告要求（30%）：
- **Q1** 說明 DUSt3R 與 VGGT 模型原理 + demo 展示
- **Q2**
  - (1) 原始 vs 插值序列 MRE 統計表
  - (2) 選 1 組無改善樣本做定性分析（含 MRE 數據與可視化）
- **Q3** 全體性能比較與原因分析（為何插值改善 / 無效？）

### 🧩 測試項目（20%）：
- Private Run 1：對 private wide-baseline pairs 推論 → MRE
- Private Run 2：對 private interpolated sequence 推論 → MRE

---

## 🎯 Slide 7: Problem 2 概述
- 任務：學習 sparse-view 圖像中所有 3D Gaussian，並渲染 novel views
- 給定：影像與相機參數
- 要求：訓練顆粒、渲染、評估品質
- 工具：請參照 InstantSplat 專案

---

## 📝 Slide 8-9: Problem 2 報告說明（50%）
### **Q1 (15%)**：理論與理解
- 解釋 sparse-view 挑戰：資訊不足、遮擋、幾何不連續
- 與 NeRF 比較：NeRF 精細但慢，GS 快速但精度略低
- 你認為最關鍵的元件與設計理念

### **Q2 (35%)**：實驗與分析
- 至少三組超參數設定（如學習率、iter、密度）
- 評估並報告 PSNR/SSIM/LPIPS 三項指標
- 結果可視化 + 差異分析（supersplat 額外加分）

---

## 🗂️ Slide 10: Dataset 結構
### Problem 1
- 40 組 public pairs
- 10 組 private pairs

### Problem 2
```
data/
  images/               # training + test images (7)
  sparse_3/0/           # 相機、點雲、影像資訊
  sparse_3/1/           # public test (4)
```

---

## ⚙️ Slide 14-17: 執行規範與 bash script 詳解
- 禁用命令：`sudo`, `rm`, `cp`, `pip`, `CUDA_VISIBLE_DEVICES` 等
- **bash hw4_1_1.sh** 原始 pairs：
  - `$1`: index txt
  - `$2`: 圖像對資料夾
  - `$3`: 模型 checkpoint
  - `$4`: 輸出結果位置
- **bash hw4_1_2.sh** 插值序列：
  - $1: Path to the TXT file containing the index.
  - $2: Path to the original image pair directory.
  - $3: Path to the interpolated sequence directory.
  - $4: Path to the model checkpoint.
  - $5: Path for the output prediction file.
  
- **bash hw4_2.sh** 渲染：
  - `$1`: 訓練/測試資料夾（與範例格式相同）
  - `$2`: 渲染結果輸出資料夾

---

## 🌐 Slide 18-19: 模型下載與環境
- Checkpoint 超過 50MB 可用 `hw4_download.sh` + `wget` / `gdown`
- 請確認下載權限設為公開
- 作業會在 Ubuntu 22.04 + RTX A4500 + bash 5.1 執行
- 測試時間限制：Problem 1：30 分鐘；Problem 2：3 分鐘

---

## ❌ Slide 20+: 注意事項
- 不可硬編路徑
- 所有報告與程式須具 reproducibility
- 如程式無法執行，有一次小修正機會（不能 retrain）
- 若格式錯誤 → 0 分
