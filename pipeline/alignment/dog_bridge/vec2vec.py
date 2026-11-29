"""vec2vec: translating between two embedding spaces WITHOUT paired examples.

Our own implementation of the method of Jha, Zhang, Shmatikov and Morris, "Harnessing the Universal Geometry of
Embeddings" (arXiv 2505.12540), written from the paper and the hyperparameters of the authors' default
configuration (github.com/rjha18/vec2vec, configs/unsupervised.toml, commit 5efb3c0); no code is copied (the
repository has no licence file).

Two spaces A and B. Each has an input adapter into a shared latent space and an output adapter out of it; one
shared trunk sits in between:

    translate A -> B   = out_B(trunk(in_A(x)))          reconstruct A = out_A(trunk(in_A(x)))

Nothing tells the model which x in A belongs to which y in B. It is trained with
  * adversarial losses (least squares): one discriminator per space tells real embeddings from translated ones,
    and one discriminator on the latent space tells which side a latent came from;
  * reconstruction: out_A(trunk(in_A(x))) should be x (cosine);
  * cycle consistency: A -> B -> A should give x back (cosine), and keep the batch's pairwise similarities;
  * vector space preservation (VSP): pairwise similarities inside a batch should survive the mapping.
Inputs and outputs are L2-normalised vectors.
"""

import time

import torch
from torch import nn

F = nn.functional


def _res(inp, out):
    """out + inp, with inp zero-padded or cut to out's width."""
    d = out.shape[1] - inp.shape[1]
    if d > 0:
        inp = F.pad(inp, (0, d))
    elif d < 0:
        inp = inp[:, :out.shape[1]]
    return out + inp


class ResMLP(nn.Module):
    """`depth` blocks with residual connections: Linear-SiLU, then (depth - 2) x Linear-SiLU-Norm-Dropout, then
    Linear-Dropout-SiLU-Linear."""

    def __init__(self, depth: int, d_in: int, d_hidden: int, d_out: int, norm: str = "batch", dropout: float = 0.1):
        super().__init__()
        make_norm = nn.BatchNorm1d if norm == "batch" else nn.LayerNorm
        blocks = []
        for i in range(depth):
            if i == 0:
                blocks.append(nn.Sequential(nn.Linear(d_in, d_out if depth == 1 else d_hidden), nn.SiLU()))
            elif i < depth - 1:
                blocks.append(nn.Sequential(nn.Linear(d_hidden, d_hidden), nn.SiLU(), make_norm(d_hidden), nn.Dropout(dropout)))
            else:
                blocks.append(nn.Sequential(nn.Linear(d_hidden, d_hidden), nn.Dropout(dropout), nn.SiLU(),
                                            nn.Linear(d_hidden, d_out)))
        self.blocks = nn.ModuleList(blocks)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        for block in self.blocks:
            x = _res(x, block(x))
        return x


class Translator(nn.Module):
    def __init__(self, dims: dict[str, int], d_latent: int = 1024, d_hidden: int = 1024, depth: int = 3,
                 trunk_depth: int = 4, norm: str = "batch"):
        super().__init__()
        self.inp = nn.ModuleDict({k: ResMLP(depth, d, d_hidden, d_latent, norm) for k, d in dims.items()})
        self.out = nn.ModuleDict({k: ResMLP(depth, d_latent, d_hidden, d, norm) for k, d in dims.items()})
        self.trunk = ResMLP(trunk_depth, d_latent, d_latent, d_latent, norm)

    def latent(self, x, side):
        return self.trunk(self.inp[side](x))

    def project(self, z, side):
        return F.normalize(self.out[side](z), dim=1)

    def translate(self, x, src, dst):
        return self.project(self.latent(x, src), dst)


def discriminator(d_in: int, d_hidden: int = 1024, depth: int = 5) -> nn.Module:
    layers = [nn.Linear(d_in, d_hidden)]
    for _ in range(depth - 2):
        layers += [nn.SiLU(), nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden)]
    layers += [nn.SiLU(), nn.Linear(d_hidden, 1)]
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return net


def vsp(x, y):
    """Vector space preservation: the pairwise cosines of batch x should equal those of y, and those between y and x."""
    x, y = F.normalize(x.detach(), dim=1), F.normalize(y, dim=1)
    s = x @ x.T
    return (s - y @ y.T).abs().mean() + (s - y @ x.T).abs().mean()


def cos_loss(x, y):
    return 1 - F.cosine_similarity(x, y, dim=1).mean()


DEFAULTS = dict(d_latent=1024, d_hidden=1024, depth=3, trunk_depth=4, norm="batch", disc_dim=1024, disc_depth=5,
                batch=256, lr=2e-5, disc_lr=1e-5, warmup=2000, w_rec=1.0, w_vsp=1.0, w_cc=10.0, w_cc_vsp=10.0,
                w_gan=1.0, w_latent_gan=1.0, w_vsp_translation=0.0)


def train(A: torch.Tensor, B: torch.Tensor, steps: int, seed: int = 0, evaluate=None, eval_every: int = 1000,
          log=print, **overrides):
    """A [n_a, d_a] and B [n_b, d_b]: L2-normalised embeddings of two UNPAIRED sets, on the training device.
    `evaluate(translator)` -> dict is called every `eval_every` steps (it may use pairs; training never does).
    Returns the translator and the history (one dict per evaluation, with the unsupervised losses of that step)."""
    cfg = {**DEFAULTS, **overrides}
    dev = A.device
    torch.manual_seed(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    net = Translator({"a": A.shape[1], "b": B.shape[1]}, cfg["d_latent"], cfg["d_hidden"], cfg["depth"],
                     cfg["trunk_depth"], cfg["norm"]).to(dev)
    discs = {"a": discriminator(A.shape[1], cfg["disc_dim"], cfg["disc_depth"]).to(dev),
             "b": discriminator(B.shape[1], cfg["disc_dim"], cfg["disc_depth"]).to(dev),
             "z": discriminator(cfg["d_latent"], cfg["disc_dim"], cfg["disc_depth"]).to(dev)}
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], betas=(0.5, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup"]))
    d_opts = {k: torch.optim.Adam(d.parameters(), lr=cfg["disc_lr"], betas=(0.5, 0.999), eps=6.25e-10) for k, d in discs.items()}
    history, t0 = [], time.time()
    for step in range(1, steps + 1):
        xa = A[torch.randint(len(A), (cfg["batch"],), generator=g).to(dev)]
        xb = B[torch.randint(len(B), (cfg["batch"],), generator=g).to(dev)]
        net.train()
        za, zb = net.latent(xa, "a"), net.latent(xb, "b")
        rec_a, rec_b = net.project(za, "a"), net.project(zb, "b")
        a2b, b2a = net.project(za, "b"), net.project(zb, "a")

        # discriminators (least squares: real -> 0, fake -> 1)
        d_loss = {}
        for k, real, fake in (("b", xb, a2b), ("a", xa, b2a), ("z", zb, za)):
            loss = ((discs[k](real.detach()) ** 2).mean() + ((discs[k](fake.detach()) - 1) ** 2).mean()) / 2
            d_opts[k].zero_grad()
            loss.backward()
            d_opts[k].step()
            d_loss[k] = float(loss.detach())

        # generator
        for d in discs.values():
            d.requires_grad_(False)
        gan = 0.5 * ((discs["b"](a2b) ** 2).mean() + (discs["a"](b2a) ** 2).mean())
        gan_z = 0.5 * (discs["z"](za) ** 2).mean()
        rec = (cos_loss(xa, rec_a) + cos_loss(xb, rec_b)) / 2
        l_vsp = (vsp(xa, rec_a) + vsp(xb, rec_b)) / 2
        back_a = net.translate(a2b.detach(), "b", "a")      # cycle: A -> B -> A, B -> A -> B
        back_b = net.translate(b2a.detach(), "a", "b")
        cc = (cos_loss(xa, back_a) + cos_loss(xb, back_b)) / 2
        cc_vsp = (vsp(xa, back_a) + vsp(xb, back_b)) / 2
        vsp_t = (vsp(xa, a2b)[None].mean() + vsp(xb, b2a)) / 2 if cfg["w_vsp_translation"] else torch.zeros((), device=dev)
        loss = (cfg["w_rec"] * rec + cfg["w_vsp"] * l_vsp + cfg["w_cc"] * cc + cfg["w_cc_vsp"] * cc_vsp
                + cfg["w_gan"] * gan + cfg["w_latent_gan"] * gan_z + cfg["w_vsp_translation"] * vsp_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        for d in discs.values():
            d.requires_grad_(True)

        if step % eval_every == 0 or step == steps:
            row = {"step": step, "seconds": round(time.time() - t0), "rec": float(rec), "vsp": float(l_vsp), "cc": float(cc),
                   "cc_vsp": float(cc_vsp), "gan": float(gan), "gan_latent": float(gan_z),
                   "disc_a": d_loss["a"], "disc_b": d_loss["b"], "disc_z": d_loss["z"]}
            if evaluate is not None:
                net.eval()
                with torch.no_grad():
                    row.update(evaluate(net))
            history.append(row)
            log("  " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    return net, history
