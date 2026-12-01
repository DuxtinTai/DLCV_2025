import os
from PIL import Image

# 路徑請自行修改
mnistm_dir = "/home/sttai/hw2/dlcv-fall-2025-hw2-DUXTING-main/p1_out/mnistm/"
svhn_dir   = "/home/sttai/hw2/dlcv-fall-2025-hw2-DUXTING-main/p1_out/svhn/"
save_path  = "./p1_grid_100_digits.png"

# 取前10張
def select_images(folder, digit, k=10):
    files = sorted([f for f in os.listdir(folder) if f.startswith(f"{digit}_")])
    return [os.path.join(folder, f) for f in files[:k]]

# 蒐集每個digit的圖
digit_images = []
for d in range(10):
    folder = mnistm_dir if d % 2 == 0 else svhn_dir
    digit_images.append(select_images(folder, d, k=10))

# 讀取圖像 (假設28x28x3)
images = [[Image.open(p) for p in row] for row in digit_images]
w, h = images[0][0].size

# 建立大畫布
grid = Image.new("RGB", (10 * w, 10 * h))

# 拼接成 10x10
for i in range(10):       # rows: digits
    for j in range(10):   # cols: noise inputs
        grid.paste(images[i][j], (j * w, i * h))

grid.save(save_path)
print(f"✅ Saved to {save_path}")
