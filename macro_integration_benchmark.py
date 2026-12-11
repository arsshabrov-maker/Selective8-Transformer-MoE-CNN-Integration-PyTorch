import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ==============================================================================
# 1. Universal Selective8Subgroup Block
# ==============================================================================
class Selective8Block(nn.Module):
    """8-subgroup relational routing block compatible with 2D [B, W] and 3D [B, T, W] tensors."""
    def __init__(self, width: int = 64, depth: int = 3):
        super().__init__()
        assert width % 8 == 0
        self.width = width
        self.depth = depth

        self.width_layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.depth_weights = nn.ParameterList([
            nn.Parameter(torch.randn(depth - 1 - l, width) * 0.3 + 0.5) for l in range(depth - 1)
        ])
        self.balance_thresh = nn.ParameterList([nn.Parameter(torch.ones(1, width) * 0.5) for _ in range(depth - 1)])
        self.stop_sharpness = nn.ParameterList([nn.Parameter(torch.ones(1, width) * 1.5) for _ in range(depth - 1)])

        sub = width // 8
        pol = [1.0 if g < 4 else -1.0 for g in range(8) for _ in range(sub)]
        rul = [g % 4 for g in range(8) for _ in range(sub)]
        self.register_buffer('pol_mask', torch.tensor(pol, dtype=torch.float32).view(1, width))
        self.register_buffer('rule_mask', torch.tensor(rul, dtype=torch.long).view(1, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.width)
        N = x_flat.size(0)

        buf = [x_flat] + [torch.zeros(N, self.width, device=x.device) for _ in range(self.depth - 1)]
        for l in range(self.depth - 1):
            h = F.gelu(buf[l])
            alpha_a = torch.sigmoid(2.5 * (torch.abs(h) - F.softplus(self.balance_thresh[l])))
            w_mix = 0.5 * (self.pol_mask + 1.0)
            alpha = w_mix * alpha_a + (1.0 - w_mix) * (1.0 - alpha_a)

            buf[l + 1] = buf[l + 1] + self.width_layers[l](h * torch.sqrt(alpha + 1e-6))
            long_sig = h * torch.sqrt(1.0 - alpha + 1e-6)
            sharp = F.softplus(self.stop_sharpness[l]) + 0.5
            r = self.rule_mask

            for step in range(self.depth - 1 - l):
                t_l = l + 1 + step
                diff = h - buf[t_l].detach()
                g_eq = torch.exp(-sharp * (diff ** 2))
                g_lt = torch.sigmoid(sharp * (-diff))
                g_gt = torch.sigmoid(sharp * diff)
                stop_gate = torch.where(r == 0, g_eq, torch.where(r == 1, g_lt, torch.where(r == 2, g_gt, torch.ones_like(h))))
                buf[t_l] = buf[t_l] + long_sig * stop_gate * self.depth_weights[l][step].unsqueeze(0)
                long_sig = long_sig * (1.0 - 0.5 * stop_gate)

        return F.gelu(buf[-1]).reshape(orig_shape)

# ==============================================================================
# 2. Macro-Architectures: Causal LLM-Transformer, MoE & Conv2d CNN
# ==============================================================================
class CausalLLMTransformer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, seq_len: int = 8, d_model: int = 64, use_selective8: bool = False):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.tok_in = nn.Linear(in_dim, seq_len * d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)

        if use_selective8:
            self.ffn = Selective8Block(width=d_model, depth=3)
        else:
            self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        h = self.tok_in(x).view(B, self.seq_len, self.d_model) + self.pos_emb
        causal_mask = torch.triu(torch.ones(self.seq_len, self.seq_len, device=x.device), diagonal=1).bool()
        h_norm = self.norm1(h)
        attn_out, _ = self.attn(h_norm, h_norm, h_norm, attn_mask=causal_mask)
        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        return self.head(h[:, -1, :])

class MoEArchitecture(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hid: int = 48, num_experts: int = 4, use_selective8: bool = False):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hid)
        self.router = nn.Linear(in_dim, num_experts)
        if use_selective8:
            self.experts = nn.ModuleList([Selective8Block(width=hid, depth=3) for _ in range(num_experts)])
        else:
            self.experts = nn.ModuleList([
                nn.Sequential(nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
                for _ in range(num_experts)
            ])
        self.head = nn.Linear(hid, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.router(x), dim=-1)
        h0 = F.gelu(self.in_proj(x))
        exp_outs = torch.stack([exp(h0) for exp in self.experts], dim=1)
        mixed = (exp_outs * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(mixed)

class ConvWithHeadNet(nn.Module):
    def __init__(self, out_dim: int = 10, use_selective8: bool = False):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        if use_selective8:
            self.classifier_body = Selective8Block(width=256, depth=3)
        else:
            self.classifier_body = nn.Sequential(
                nn.Linear(256, 256), nn.GELU(),
                nn.Linear(256, 256), nn.GELU(),
            )
        self.head = nn.Linear(256, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x).flatten(1)
        return self.head(self.classifier_body(feat))

# ==============================================================================
# 3. Benchmark Datasets: Maze 15x15 & SCAN Split add_jump
# ==============================================================================
def make_maze_15x15(n_samples: int = 2400, seed: int = 42, device: torch.device = torch.device('cpu')):
    rng = np.random.RandomState(seed)
    G = 15
    X_list, y_list = [], []
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while len(X_list) < n_samples:
        grid = (rng.rand(G, G) < 0.28).astype(np.float32)
        sr, sc = rng.randint(0, G), rng.randint(0, G)
        gr, gc = rng.randint(0, G), rng.randint(0, G)
        if abs(sr - gr) + abs(sc - gc) < 8:
            continue
        grid[sr, sc], grid[gr, gc] = 0.0, 0.0
        dist = np.full((G, G), 999, dtype=np.int32)
        dist[gr, gc] = 0
        q = [(gr, gc)]
        for r, c in q:
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < G and 0 <= nc < G and grid[nr, nc] == 0.0 and dist[nr, nc] > dist[r, c] + 1:
                    dist[nr, nc] = dist[r, c] + 1
                    q.append((nr, nc))
        if 10 <= dist[sr, sc] < 999:
            best_d, best_dir = dist[sr, sc], -1
            for d_idx, (dr, dc) in enumerate(dirs):
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < G and 0 <= nc < G and dist[nr, nc] < best_d:
                    best_d, best_dir = dist[nr, nc], d_idx
            if best_dir != -1:
                pos = np.zeros((G, G), dtype=np.float32)
                pos[sr, sc], pos[gr, gc] = 1.0, -1.0
                X_list.append(np.concatenate([grid.flatten(), pos.flatten()]))
                y_list.append(best_dir)
    X = torch.tensor(np.array(X_list), device=device)
    y = torch.tensor(np.array(y_list), dtype=torch.long, device=device)
    split = int(0.8 * n_samples)
    return X[:split], y[:split], X[split:], y[split:], G * G * 2, 4

def make_scan_add_jump(n_train: int = 2400, n_test: int = 800, seed: int = 42, device: torch.device = torch.device('cpu')):
    rng = np.random.RandomState(seed)
    def encode_sample(is_test: bool):
        action = 2 if is_test else rng.choice([0, 1, 2], p=[0.45, 0.45, 0.10])
        if action == 2 and not is_test:
            turn, mult, comb = 3, 0, 0
        else:
            turn, mult, comb = rng.randint(3, 5), rng.randint(0, 3), rng.randint(0, 2)
        tokens = [action, turn, 5 + mult if mult > 0 else 0, 7 if comb else 0]
        vec = np.zeros(32, dtype=np.float32)
        for pos_i, tok in enumerate(tokens):
            vec[pos_i * 8 + tok] = 1.0
        target = (action * 4 + (turn - 3) * 2 + (mult + comb) % 2) % 12
        return vec, target
    X_tr, y_tr = zip(*[encode_sample(False) for _ in range(n_train)])
    X_te, y_te = zip(*[encode_sample(True) for _ in range(n_test)])
    return (
        torch.tensor(np.array(X_tr), device=device), torch.tensor(np.array(y_tr), dtype=torch.long, device=device),
        torch.tensor(np.array(X_te), device=device), torch.tensor(np.array(y_te), dtype=torch.long, device=device),
        32, 12
    )

def run_integration_benchmark():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'=== MACRO-ARCHITECTURE INTEGRATION: Transformer-LLM, MoE & CNN + Selective8 | Device: {device} ===')
    seeds = (42, 123, 2026)

    for t_name, data_fn, epochs in [
        ('PART 1: Maze 15x15 Shortest Path (LLM-Transformer & MoE)', make_maze_15x15, 35),
        ('PART 2: SCAN Split add_jump (LLM-Transformer & MoE)', make_scan_add_jump, 35),
    ]:
        print('\n' + '=' * 96)
        print(t_name)
        print('-' * 96)
        _, _, _, _, in_d, out_d = data_fn(seed=42, device=device)
        models = [
            ('1. LLM-Transformer (Standard FFN)', lambda: CausalLLMTransformer(in_d, out_dim=out_d, seq_len=8, d_model=64, use_selective8=False)),
            ('2. LLM-Transformer + Selective8 (YOURS)', lambda: CausalLLMTransformer(in_d, out_dim=out_d, seq_len=8, d_model=64, use_selective8=True)),
            ('3. Standard MoE (4 MLP Experts)', lambda: MoEArchitecture(in_d, out_dim=out_d, hid=48, num_experts=4, use_selective8=False)),
            ('4. Selective8-MoE (4 Sel8 Experts, YOURS)', lambda: MoEArchitecture(in_d, out_dim=out_d, hid=48, num_experts=4, use_selective8=True)),
        ]
        res = {m[0]: {'acc': [], 'time': [], 'params': 0} for m in models}

        for sd in seeds:
            X_tr, y_tr, X_te, y_te, _, _ = data_fn(seed=sd, device=device)
            for label, fn in models:
                torch.manual_seed(sd)
                net = fn().to(device)
                res[label]['params'] = count_params(net)
                opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=1e-4)
                t_st = time.time()
                best = 0.0
                for _ in range(epochs):
                    net.train()
                    perm = torch.randperm(len(X_tr), device=device)
                    for b in range(0, len(X_tr), 128):
                        idx = perm[b : b + 128]
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr[idx]), y_tr[idx]).backward()
                        opt.step()
                    net.eval()
                    with torch.no_grad():
                        best = max(best, (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)
                res[label]['acc'].append(best)
                res[label]['time'].append((time.time() - t_st) / epochs)

        for label, s in res.items():
            print(f"{label:<42} | Params: {s['params']:6d} | EpTime: {np.mean(s['time']):5.3f}s | Acc: {np.mean(s['acc']):5.2f}% ± {np.std(s['acc']):4.2f}%")

    print('\n' + '=' * 96)
    print('PART 3: Convolutional Neural Network (CNN) on Full CIFAR-10 (32x32x3 Images)')
    print('-' * 96)
    tr_c10 = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
    te_c10 = torchvision.datasets.CIFAR10(root='./data', train=False, download=True)
    X_img_tr = (torch.tensor(tr_c10.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - 0.5) / 0.25
    y_img_tr = torch.tensor(tr_c10.targets, dtype=torch.long)
    X_img_te = (torch.tensor(te_c10.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - 0.5) / 0.25
    y_img_te = torch.tensor(te_c10.targets, dtype=torch.long)

    cnn_models = [
        ('5. Standard CNN (Conv2d + MLP Head)', lambda: ConvWithHeadNet(10, use_selective8=False)),
        ('6. CNN + Selective8 Head (YOURS)', lambda: ConvWithHeadNet(10, use_selective8=True)),
    ]
    res_cnn = {m[0]: {'acc': [], 'time': [], 'params': 0} for m in cnn_models}

    for sd in seeds:
        for label, fn in cnn_models:
            torch.manual_seed(sd)
            net = fn().to(device)
            res_cnn[label]['params'] = count_params(net)
            opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=1e-4)
            t_st = time.time()
            best = 0.0
            for _ in range(10):
                net.train()
                perm = torch.randperm(len(X_img_tr))
                for b in range(0, len(X_img_tr), 256):
                    idx = perm[b : b + 256]
                    bx, by = X_img_tr[idx].to(device), y_img_tr[idx].to(device)
                    opt.zero_grad()
                    F.cross_entropy(net(bx), by).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    correct = 0
                    for b in range(0, len(X_img_te), 512):
                        bx, by = X_img_te[b : b + 512].to(device), y_img_te[b : b + 512].to(device)
                        correct += (net(bx).argmax(1) == by).sum().item()
                    best = max(best, correct / len(X_img_te) * 100.0)
            res_cnn[label]['acc'].append(best)
            res_cnn[label]['time'].append((time.time() - t_st) / 10.0)

    for label, s in res_cnn.items():
        print(f"{label:<42} | Params: {s['params']:6d} | EpTime: {np.mean(s['time']):5.3f}s | Acc: {np.mean(s['acc']):5.2f}% ± {np.std(s['acc']):4.2f}%")
    print('=' * 96)

if __name__ == '__main__':
    run_integration_benchmark()
