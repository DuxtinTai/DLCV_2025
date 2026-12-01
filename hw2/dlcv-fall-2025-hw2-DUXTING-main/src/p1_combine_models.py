import torch
from p1_train_v2 import ContextUnet, DDPM

class CombinedDDPM(torch.nn.Module):
    def __init__(self, ddpm1, ddpm2):
        super().__init__()
        self.ddpm1 = ddpm1
        self.ddpm2 = ddpm2

    def forward(self, x, c, mode=1):
        if mode == 1:
            return self.ddpm1(x, c)
        elif mode == 2:
            return self.ddpm2(x, c)
        else:
            raise ValueError("mode must be 1 (MNIST-M) or 2 (SVHN)")

    @torch.no_grad()
    def sample(self, n_sample, size, device, mode=1, guide_w=2.0, label=None):
        if mode == 1:
            return self.ddpm1.sample(n_sample, size, guide_w, label)
        elif mode == 2:
            return self.ddpm2.sample(n_sample, size, guide_w, label)
        else:
            raise ValueError("mode must be 1 or 2")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1?? MNIST-M �ҫ�
    ddpm1 = DDPM(
        model=ContextUnet(in_ch=3, n_feat=256, n_classes=10, T=500),
        n_T=500, device=device, betas=(1e-4, 0.02), drop_prob=0.0
    )
    ddpm1.load_state_dict(torch.load("./p1_mnistm_ckpt/model_199.pth", map_location=device))

    # 2?? SVHN �ҫ�
    ddpm2 = DDPM(
        model=ContextUnet(in_ch=3, n_feat=128, n_classes=10, T=500),
        n_T=500, device=device, betas=(1e-4, 0.02), drop_prob=0.0
    )
    ddpm2.load_state_dict(torch.load("./p1_svhn_ckpt/model_199.pth", map_location=device))

    # 3?? �զX
    combined = CombinedDDPM(ddpm1, ddpm2)
    torch.save(combined.state_dict(), "combined_ddpm.pth")

    print("[INFO] combined_ddpm.pth saved successfully")
