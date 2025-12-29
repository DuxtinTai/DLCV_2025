# DLCV 2025 Fall – Homework 4 Guide (Updated Based on Slides)

本文件依照 **DLCV2025_HW4.pdf**（含 11/14、11/16 更新）完整整理，讓你在準備 HW4 時能快速了解所有規範、評分方式、報告要求、Dataset、Bash scripts 與注意事項。

---

# 📌 Problems & Grading Overview

| Problem | 內容 | 比重 |
|--------|------|------|
| **Problem 1** | Generative Video Models for Pose Estimation | **50%** |
| **Problem 2** | Sparse-View 3D Gaussian Splatting | **50%** |

---

# 🧩 Problem 1 — Can Generative Video Models Help Pose Estimation?

## 🔍 1.1 Task Description
最近的 DUSt3R 模型在一般情境下表現優秀，但 **在 large / wide-baseline image pairs 上效果不佳**。  
最新 InterPose (CVPR 2025 Highlight) 顯示：  
→ 透過 **video generative models 產生插值影像序列**，能大幅改善 pose estimation。

在此題，你需要：
1. 對 **原始 wide-baseline pairs** 執行 DUSt3R。
2. 對 **提供的 interpolated sequences** 執行 DUSt3R。
3. 分析兩者在 pose estimation 上的差異。

---

## 🧪 1.2 評估方式（11/16 更新）

採用三項指標：

- **Mean Rotation Error (MRE)**
- **R Accuracy**
- **AUC**

執行方式：

```bash
bash scripts/public/run_check_metrics.sh
```

你只需實作：

```
dust3r_inference.py → inference_one_scene() 的 TODO 區域
```

若正確，TA 環境執行結果會與標準答案一致（但不同 GPU/版本可能有輕微偏差）。

---

# 📝 1.3 Problem 1 報告（30%）

### **Q1 (10%)**
1. 解釋 **DUSt3R** 與 **VGGT** 的模型原理與差異（5%）  
2. 使用自己的圖片序列 demo DUSt3R，展示點雲與姿態（5%）

---

### **Q2 (10%)**

#### (1) Public Dataset 定量比較（5%）
- 對 **原始 pairs** 與 **interpolated sequences** 分別執行 DUSt3R。
- 回報兩者的最終 MRE、R Acc、AUC 表格。
- 預計會看到明顯差距（pair ≪ video）

（11/16 更新：硬體不同允許有微小誤差）

---

#### (2) Case Study — idx 3781（5%）【11/14 更新重點】

Sample 3781（public dataset）經過插值後：

➡ **PnP solver 會失敗**

要求你報告：

1. 原始 pair vs interpolated sequence 的 **MRE**  
2. 視覺化：  
   - DUSt3R 生成的點雲  
   - 插值序列本身的影像品質  
3. 分析 PnP 為什麼會失敗  
   - 提示：若 3D points **共線 / 共平面**，PnP 不可解

（作業需在  
`dust3r/dust3r/cloud_opt/init_im_poses.py`  
加入 try...except 捕捉 cv2.error）

---

### **Q3 (10%)**
比較：
- 原始 pairs 效能
- 插值序列效能

並用高層次觀察解釋為何插值通常能改善 wide-baseline 情況  
（關鍵：matches 更多、更穩定、視角差距縮小）

---

# 🚀 1.4 Problem 1 Implementation（20%）

## Private Run 1（10%）
- Input：private wide-baseline pairs  
- Metric：MRE

## Private Run 2（10%）
- Input：private interpolated sequences  
- Metric：MRE

若你程式正確，會拿到滿分。

---

# 🏔️ Problem 2 — Sparse-View 3D Gaussian Splatting

## 📘 2.1 Task Description

你需要：
1. 根據少量 views（7 張圖片）訓練自己的 **3D Gaussians**。
2. 給定 testing camera poses → **渲染 novel views**。
3. 評估輸出影像品質。

請參考：InstantSplat  
https://github.com/NVlabs/InstantSplat

---

# 📝 2.2 Problem 2 報告（50%）

## **Q1 (15%) — 理論理解**

必須回答三題：

1. Sparse-view 3DGS 的困難在哪？（5%）  
   - 遮擋、資訊不足、幾何不連續  
2. 與 NeRF 比較（5%）  
   - NeRF：高品質但慢  
   - GS：快、explicit，但容易 artifacts  
3. 你認為 3DGS 中最重要的設計？（5%）  
   - 通常包括 opacity、anisotropic covariance、densification 等

---

## **Q2 (35%) — 實驗與分析**

要求你：

- 至少 **三組設定**
- 每組需報告：
  - **PSNR**
  - **SSIM**
  - **LPIPS (vgg)**
- 可調參數（例）：
  - learning rate
  - iterations
  - densification
- 必須提供渲染可視化圖片，並分析差異  
- 使用 supersplat 視覺化可加分

---

# 📁 Dataset Summary

## Problem 1
- **40** public image pairs  
- **10** private image pairs

格式：  
```
pair_idx/
    0.png
    1.png
    K.npy
    R.npy
    T.npy
```

---

## Problem 2

資料結構：

```
data/
  images/
      {id}.png              # 7 張訓練 + public test
  sparse_3/
      0/                     # 訓練
          cameras.txt
          images.txt
          points3D.ply
          points3D_all.npy
          pointsColor_all.npy
      1/                     # public test
          cameras.txt
          images.txt
```

不可將 test data 用於訓練。

---

# 🧪 Bash Scripts（TA 會直接執行）

## Problem 1

### 原始 pairs：
```bash
bash hw4_1_1.sh $1 $2 $3 $4
```

| Arg | 說明 |
|-----|------|
| $1 | index TXT |
| $2 | original pair folder |
| $3 | checkpoint |
| $4 | output prediction file |

---

### 插值序列：

```bash
bash hw4_1_2.sh $1 $2 $3 $4 $5
```

| Arg | 說明 |
|-----|------|
| $1 | index TXT |
| $2 | original pair folder |
| $3 | interpolated sequence folder |
| $4 | checkpoint |
| $5 | output prediction file |

---

## Problem 2

```bash
bash hw4_2.sh $1 $2
```

| Arg | 說明 |
|-----|------|
| $1 | 包含 train+test data 的資料夾 |
| $2 | 輸出渲染 PNG 的路徑 |

必須在 **3 分鐘內結束**。

---

# ⚠️ Rules（最重要）

### 禁用指令（不得出現在 scripts 中）
- rm
- sudo
- cp / mv
- pip
- mkdir / cd
- CUDA_VISIBLE_DEVICES

### 必須使用
```
python3 your_testing_script.py
```

### 不可寫死路徑  
所有路徑必須用參數傳入。

---

# 🌐 Checkpoints Download

若模型 > 50MB：

- 建立 `hw4_download.sh`  
- 可使用 `wget` 或 `gdown`（需公開連結）  
- 必須支援 10 分鐘內下載完畢  

TA 會先執行：

```
bash hw4_download.sh
```

---

# 📦 Environment

- Ubuntu 22.04
- NVIDIA RTX A4500 (20GB)
- bash 5.1
- Python3 only
- **不可使用 sudo 或自定義環境操作**

---

# 💡 Common Mistakes & Reminders

- 使用 `os.path.join()` 處理路徑
- 使用 wget 時記得加引號 `"URL"`
- 若訓練時模型使用非 GPU0 → inference 時需注意 map_location
- 所有程式需可在 Linux 執行
- 若 TA 無法執行 → 給一次小修但會被扣分（30%）

---

# 📅 Deadline & Academic Honesty

- **2025/12/2 (Tue.) 23:59 GMT+8**
- 3 天 free late days
- 之後每天 -30%
- 嚴禁抄襲與共享程式碼  
- 報告需你親自撰寫

---

# ✔️ 完整更新結束

本 MD 檔已完整與 **最新投影片內容同步**（含 11/14 與 11/16 更新）。

