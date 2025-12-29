✅ InterPose-Lite Implementation Prompt (Markdown for Codex)

請依照以下規格，將我的 HW4 插值 + DUSt3R pipeline 改寫成一個 InterPose-Lite 的流程。
此流程是根據論文《Can Generative Video Models Help Pose Estimation?》中的 InterPose 方法簡化而得，目標是讓 mean MRE 顯著下降。

1. Input Setting

每個 sample 的輸入為兩張圖片：

head

tail

我會使用 VGGt/other interpolator 來生成 14 張 interpolated frames。

2. Goal

請將整個 pipeline 改成「InterPose-Lite」結構，包含：

生成多個版本的 interpolated sequences

每個 sequence 抽取少量 frame

多次 sampling 執行 DUSt3R

計算 pose medoid

計算 consistency score

選最佳序列

使用該序列的 medoid pose 作為最終輸出

請重新設計 code，使其可以整合到 Python 版本的 dust3r_inference.py 或額外建立新檔。
要求：易讀、易測試、功能模組化。

3. Pipeline Specification

請依照以下流程逐步實作：

Step 1 – Generate Multiple Interpolated Sequences

請生成至少 4 組 interpolated sequences：

seq1 = head → tail（seed=0）

seq2 = head → tail（seed=1）

seq3 = tail → head（seed=0，最後 reverse 回 head→tail）

seq4 = tail → head（seed=1，最後 reverse 回 head→tail）

請寫成一個函式：

def generate_interpolation_variants(head, tail):
    # return list of 4 sequences (each sequence = list of frames)

Step 2 – For Each Sequence, Extract Only 3 Middle Frames

不要使用全部 14 個 frame。
請為每條 sequence：

排序 frame

只取 3 個等距的位置

函式：

def select_three_middle_frames(interpolated_frames):
    # evenly pick 3 frames from 14

Step 3 – Pose Sampling: Run DUSt3R 11 Times Per Sequence

對每個 sequence：

做 11 次 sampling（1 次 uniform + 10 次 random）

每次組成 frames：

[head] + sampled_3_frames + [tail]


使用 DUSt3R（可使用較快速 config）

收集 11 個 pose

請寫函式：

def sample_poses_for_sequence(sequence_frames, head, tail, dust3r_model):
    # return list of 11 pose dictionaries

Step 4 – Compute Medoid Pose

對於一個序列的 11 個 pose：

計算所有 pose 之間的 rotation distance

找出使「與其他 pose 的距離總和最小」的 pose

該 pose = medoid pose

函式：

def compute_medoid_pose(poses):
    # return single pose dict

Step 5 – Compute D_med (Self-Consistency Score)

D_med = 所有 pose 與 medoid pose 的距離（可用 median）

函式：

def compute_D_med(poses, medoid_pose):
    # return float

Step 6 – Compute D_bias (Bias Term)

D_bias = 「原始 head-tail pose」與「medoid pose」的差距
（使用 rotation geodesic distance）

函式：

def compute_D_bias(original_pose, medoid_pose):
    # return float

Step 7 – Compute D_total = D_med + D_bias

請記錄每個 sequence 的 D_total。

Step 8 – Select Best Sequence + Output Final Pose

從 4 個序列中：

best_seq = argmin(D_total)
final_pose = best_seq.medoid_pose


請寫：

def select_best_sequence(seqs_results):
    # seqs_results 包含：medoid_pose, D_total, etc.
    # return best medoid pose

4. Finishing Integration

請將以上流程整合成一個可呼叫的主函式：

def run_interpose_lite(head_image_path, tail_image_path, interpolator, dust3r_model):
    # return final_pose_dict

5. Constraints

不要使用超過 3 個 interpolated frames（非常重要，避免降低 DUSt3R 品質）

不要嘗試用 14 個全部 frame

DUSt3R inference 可以使用低解析度版本以加速

所有距離一律使用 geodesic rotation distance（Riemannian SO(3) distance）

6. Output Format

請輸出：

乾淨可執行的 Python code（模組化、可整合）

嚴格按照本 markdown 結構實作

不要改動我的 DUSt3R 原始輸入/輸出格式

不要加入與主題無關的功能

7. End of Prompt

以上內容請完整遵照，不要省略任何 Step。