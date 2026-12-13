import torch
import torch.nn as nn


class AudioEncoder(nn.Module):
    """1D CNN over MFCC [B, 40, 125] -> [B, 128]."""
    def __init__(self, d=128):
        super().__init__()
        ch = [40, 64, 128, 128]
        layers = []
        for i in range(3):
            layers += [nn.Conv1d(ch[i], ch[i + 1], 3, 1, 1),
                       nn.BatchNorm1d(ch[i + 1]), nn.ReLU(), nn.MaxPool1d(2)]
        self.net = nn.Sequential(*layers)
        self.proj = nn.Linear(128, d)

    def forward(self, x):
        return self.proj(self.net(x).mean(dim=2))


class VisualEncoder(nn.Module):
    """2D CNN per frame [B, 8, 3, 112, 112] -> mean over frames -> [B, 128]."""
    def __init__(self, d=128):
        super().__init__()
        ch = [3, 32, 64, 128]
        layers = []
        for i in range(3):
            layers += [nn.Conv2d(ch[i], ch[i + 1], 3, 1, 1),
                       nn.BatchNorm2d(ch[i + 1]), nn.ReLU(), nn.MaxPool2d(2)]
        self.net = nn.Sequential(*layers)
        self.proj = nn.Linear(128, d)

    def forward(self, x):
        b, t = x.shape[:2]
        f = self.net(x.flatten(0, 1)).mean(dim=(2, 3))   # [B*T,128]
        return self.proj(f.view(b, t, -1).mean(dim=1))


class FusionModel(nn.Module):
    """mode: fusion | audio | visual | concat (MLP on concatenated embeddings)."""
    def __init__(self, num_classes=6, d=128, heads=4, layers=2, ff=512, mode="fusion"):
        super().__init__()
        self.mode = mode
        self.audio = AudioEncoder(d) if mode != "visual" else None
        self.visual = VisualEncoder(d) if mode != "audio" else None
        if mode == "fusion":
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.pos = nn.Parameter(torch.zeros(1, 3, d))
            nn.init.trunc_normal_(self.cls, std=0.02)
            nn.init.trunc_normal_(self.pos, std=0.02)
            enc = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.1,
                                             batch_first=True, norm_first=False)
            self.transformer = nn.TransformerEncoder(enc, layers)
        if mode == "concat":
            self.concat_proj = nn.Linear(2 * d, d)
        self.classifier = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.3),
                                        nn.Linear(64, num_classes))

    def forward(self, audio, frames):
        fa = self.audio(audio) if self.mode != "visual" else None
        fv = self.visual(frames) if self.mode != "audio" else None
        if self.mode == "audio":
            z = fa
        elif self.mode == "visual":
            z = fv
        elif self.mode == "concat":
            z = torch.relu(self.concat_proj(torch.cat([fa, fv], dim=1)))
        else:
            tok = torch.cat([self.cls.expand(fa.size(0), -1, -1),
                             fa.unsqueeze(1), fv.unsqueeze(1)], dim=1) + self.pos
            z = self.transformer(tok)[:, 0]
        return self.classifier(z)


if __name__ == "__main__":
    for m in ["fusion", "audio", "visual", "concat"]:
        net = FusionModel(mode=m).eval()
        n = sum(p.numel() for p in net.parameters() if p.requires_grad)
        out = net(torch.randn(2, 40, 125), torch.randn(2, 8, 3, 112, 112))
        print(m, f"{n:,}", tuple(out.shape))
