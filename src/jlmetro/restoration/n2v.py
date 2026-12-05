import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.e1, self.e2, self.b = _block(1, c), _block(c, 2 * c), _block(2 * c, 4 * c)
        self.d2, self.d1 = _block(6 * c, 2 * c), _block(3 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        b = self.b(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], 1))
        return self.out(d1)


_OFFS = torch.tensor([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if (dy, dx) != (0, 0)])


def _crops(stack, idx, ys, xs, p):
    ar = torch.arange(p, device=stack.device)
    yy = (ys[:, None] + ar)[:, :, None]
    xx = (xs[:, None] + ar)[:, None, :]
    return stack[idx[:, None, None], yy, xx]


def _reflect(i, size):
    i = torch.where(i < 0, -i, i)
    return torch.where(i > size - 1, 2 * (size - 1) - i, i)


def _n2v_mask(x, frac, gen):
    B, _, P, _ = x.shape
    m = int(max(1, round(frac * P * P)))
    dev = x.device
    by = torch.arange(B, device=dev).repeat_interleave(m)
    py = torch.randint(0, P, (B * m,), device=dev, generator=gen)
    px = torch.randint(0, P, (B * m,), device=dev, generator=gen)
    o = _OFFS.to(dev)[torch.randint(0, len(_OFFS), (B * m,), device=dev, generator=gen)]
    ny, nx = _reflect(py + o[:, 0], P), _reflect(px + o[:, 1], P)
    xm = x.clone()
    xm[by, 0, py, px] = x[by, 0, ny, nx]
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[by, 0, py, px] = True
    return xm, mask


def train(inputs, targets=None, steps=3000, batch=64, patch=64, lr=4e-4, mask_frac=0.02,
          seed=0, device="cuda", channels=32):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    xs = np.stack(inputs).astype(np.float32)
    mu, sd = float(xs.mean()), float(xs.std())
    X = torch.from_numpy((xs - mu) / sd).to(device)
    Y = None if targets is None else torch.from_numpy((np.stack(targets).astype(np.float32) - mu) / sd).to(device)
    N, H, W = X.shape
    net = UNet(channels).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses = []
    for it in range(steps):
        idx = torch.randint(0, N, (batch,), device=device, generator=gen)
        ys = torch.randint(0, H - patch + 1, (batch,), device=device, generator=gen)
        xs_ = torch.randint(0, W - patch + 1, (batch,), device=device, generator=gen)
        xb = _crops(X, idx, ys, xs_, patch)[:, None]
        yb = None if Y is None else _crops(Y, idx, ys, xs_, patch)[:, None]
        r = int(torch.randint(0, 4, (1,), generator=gen, device=device))
        flip = bool(torch.randint(0, 2, (1,), generator=gen, device=device))
        xb = torch.rot90(xb, r, (2, 3))
        xb = torch.flip(xb, (3,)) if flip else xb
        if yb is not None:
            yb = torch.rot90(yb, r, (2, 3))
            yb = torch.flip(yb, (3,)) if flip else yb
        if Y is None:
            xin, mask = _n2v_mask(xb, mask_frac, gen)
            loss = ((net(xin) - xb)[mask] ** 2).mean()
        else:
            loss = F.mse_loss(net(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 500 == 0 or it == steps - 1:
            losses.append((it, loss.item()))
    net.eval()
    return dict(net=net, mu=mu, sd=sd, losses=losses, mode="n2v" if targets is None else "supervised")


@torch.no_grad()
def predict(model, img, device="cuda"):
    net, mu, sd = model["net"], model["mu"], model["sd"]
    H, W = img.shape
    ph, pw = (-H) % 4, (-W) % 4
    x = torch.from_numpy(((img - mu) / sd).astype(np.float32)).to(device)[None, None]
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    y = net(x)[0, 0, :H, :W].double().cpu().numpy()
    return y * sd + mu
