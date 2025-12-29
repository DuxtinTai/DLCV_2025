from huggingface_hub import snapshot_download
import os

repo_id = "yaguchi27/DLCV_Final1"
target_folder = "./DLCV_Final1" # 創建一個新的子資料夾來存放下載的內容

print(f"開始下載儲存庫快照: {repo_id}")

# 執行快照下載，它會遞迴地下載所有檔案到 target_folder
downloaded_path = snapshot_download(
    repo_id=repo_id, 
    repo_type="dataset", 
    local_dir=target_folder, # 指定下載目標資料夾
    # 設置為 True 以跳過 Git-LFS 追蹤的檔案（但 hf_hub 通常會自動處理 LFS 檔案的下載）
    # allow_patterns=["*.png", "*.json", "*/"] 
    # 這裡可以加入檔名過濾，但為了完整性，通常不加
)

print(f"\n✅ 資料集已完整下載到: {downloaded_path}")