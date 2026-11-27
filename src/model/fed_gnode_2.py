import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _logit(p):
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def _inv_softplus(y):
    return math.log(math.expm1(y))


def _bounded_head(d_in, hidden, p0):
    """MLP whose sigmoid output starts near p0. Input: unit embedding only."""
    net = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, 1))
    with torch.no_grad():
        net[0].weight.mul_(0.5)
        net[2].weight.mul_(0.1)
        net[2].bias.fill_(_logit(p0))
    return net


def _season_feats(moy, device):
    """Calendar-month features, period = 12 months. moy: ints in 0..11."""
    m = torch.as_tensor(moy, device=device).float().view(-1, 1)
    ang = 2.0 * math.pi * m / 12.0
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)       # (M, 2)


class FedGNODE(nn.Module):
    """
    Client-local Graph Neural ODE (v2) for the units owned by ONE client.

        dC_i/dt = alpha_i(t) C_i (1 - C_i)
                  - sum_{j in own}  K_ij (C_i - C_j)
                  - sum_{j in halo} K_ij (C_i - Ch_j)      (halo frozen over the month)
                  - beta_i L_i(t) C_i

    alpha_i(t) = alpha_i * (1 + a * tanh(g_i . [sin, cos](month of year)))
    Initial own state and frozen halo both use the SAME learned causal smoother
    over the last `hist` months (hist=1 -> plain C(t_k)).

    Shared across clients (FedAvg): alpha_head, beta_head, season_head,
                                    hist_logits, raw_kappa, L_net
    Personal (never leaves client): emb.*
    One client + no halo == centralised v2 model (spatial / latent).
    """

    def __init__(self, A_oo, A_oh, T, variant="latent", d_e=16, hidden=16,
                 alpha_max=1.0, beta_max=5.0, alpha0=0.3, beta0=0.6,
                 kappa0=0.1, eps=0.01,
                 hist=4, seasonal=True, season_amp=0.5, use_trend=True):
        super().__init__()
        if variant not in ("spatial", "latent"):
            raise ValueError("variant must be 'spatial' or 'latent'")
        A_oo = torch.as_tensor(A_oo, dtype=torch.float32)
        A_oh = torch.as_tensor(A_oh, dtype=torch.float32)
        self.variant = variant
        self.T = max(int(T), 1)
        self.eps = float(eps)
        self.alpha_max = float(alpha_max)
        self.beta_max = float(beta_max)
        self.n_own = A_oo.shape[0]
        self.n_halo = A_oh.shape[1]

        self.register_buffer("A_oo", A_oo)
        self.register_buffer("A_oh", A_oh)
        self.register_buffer("idx", torch.arange(self.n_own))

        self.emb = nn.Embedding(self.n_own, d_e)                       # personal
        self.alpha_head = _bounded_head(d_e, hidden, alpha0 / self.alpha_max)
        self.beta_head = _bounded_head(d_e, hidden, beta0 / self.beta_max)
        self.raw_kappa = nn.Parameter(torch.tensor(_inv_softplus(kappa0)))

        # seasonal modulation of growth rate (shared head, personal embedding input)
        self.seasonal = bool(seasonal)
        self.season_amp = float(season_amp)
        self.season_head = nn.Linear(d_e, 2)
        with torch.no_grad():
            self.season_head.weight.mul_(0.1)
            self.season_head.bias.zero_()

        # learned causal smoother (oldest -> newest), shared
        self.hist = max(int(hist), 1)
        w0 = torch.tensor([0.5 ** (self.hist - 1 - j) for j in range(self.hist)])
        self.hist_logits = nn.Parameter(torch.log(w0 / w0.sum()))

        # latent enforcement
        self.use_trend = bool(use_trend)
        if variant == "latent":
            n_in = 2 + (1 if self.use_trend else 0) + d_e
            self.L_net = nn.Sequential(
                nn.Linear(n_in, 64), nn.Tanh(),
                nn.Linear(64, 32), nn.Tanh(),
                nn.Linear(32, 16), nn.Tanh(),
                nn.Linear(16, 1),
            )

        # calendar
        self.register_buffer("moy_all", torch.arange(self.T) % 12, persistent=False)
        self.n_train = self.T

        self._L = None
        self._Ch = None
        self._t_idx = 0
        self._moy = 0

    # ---- calendar / context -----------------------------------------
    def set_calendar(self, moy, n_train=None):
        m = torch.as_tensor(list(moy), dtype=torch.long)
        assert m.numel() == self.T, "calendar length must equal T"
        self.moy_all.copy_(m)
        if n_train is not None:
            self.n_train = int(n_train)

    def _smooth(self, win):
        """win: (hist, n) oldest first -> (n,) using the learned convex weights."""
        w = torch.softmax(self.hist_logits, dim=0)
        return (w[:, None] * win).sum(dim=0)

    def init_state(self, Cwin_own):
        return self._smooth(Cwin_own)

    def set_context(self, L_own, Chwin, t_idx):
        """L_own : observed enforcement of own units this month (ignored by 'latent').
        Chwin : (hist, n_halo) relayed values of neighbouring units of OTHER clients,
                last `hist` months ending at t_idx. Smoothed with the same weights
                as the own state, then frozen over the month."""
        self._t_idx = int(t_idx)
        self._moy = int(self.moy_all[self._t_idx])
        self._Ch = self._smooth(Chwin)
        if self.variant == "latent":
            self._L = self._L_at([self._t_idx])[0]
        else:
            self._L = L_own.view(-1).clamp(0.0, 1.0)

    # ---- coefficients ------------------------------------------------
    @property
    def alpha(self):
        return self.alpha_max * torch.sigmoid(
            self.alpha_head(self.emb(self.idx))).squeeze(-1)

    @property
    def beta(self):
        return self.beta_max * torch.sigmoid(
            self.beta_head(self.emb(self.idx))).squeeze(-1)

    def alpha_t(self):
        a = self.alpha
        if not self.seasonal:
            return a
        u = _season_feats([self._moy], a.device)[0]                  # (2,)
        g = self.season_head(self.emb(self.idx))                     # (n_own, 2)
        return a * (1.0 + self.season_amp * torch.tanh(g @ u))

    def _L_at(self, t_idx):
        dev = self.A_oo.device
        ii = torch.as_tensor(t_idx, dtype=torch.long, device=dev).view(-1)
        tf = _season_feats(self.moy_all[ii], dev)                    # (M, 2)
        if self.use_trend:
            tr = ii.clamp(max=self.n_train - 1).float().view(-1, 1) / float(self.n_train)
            tf = torch.cat([tf, tr], dim=1)                          # (M, 3)
        M, nf = tf.shape
        feat = torch.cat([tf[:, None, :].expand(M, self.n_own, nf),
                          self.emb(self.idx)[None].expand(M, self.n_own, -1)], dim=2)
        out = torch.sigmoid(self.L_net(feat)).squeeze(-1)            # (M, n_own)
        return self.eps + (1.0 - self.eps) * out                     # [eps, 1)

    # ---- vector field --------------------------------------------------
    def forward(self, t, C):
        C = C.view(-1)
        kappa = F.softplus(self.raw_kappa)
        Koo = kappa * self.A_oo
        diffusion = Koo.sum(dim=1) * C - Koo @ C
        if self.n_halo > 0:
            Koh = kappa * self.A_oh
            diffusion = diffusion + Koh.sum(dim=1) * C - Koh @ self._Ch
        return (self.alpha_t() * C * (1.0 - C)
                - diffusion
                - self.beta * self._L * C)

    def smoothness_loss(self, n):
        """Year-over-year change of L (same calendar month) over the first n
        training months. Allows seasonality, penalises drift."""
        n = int(n)
        if n <= 12:
            return torch.zeros((), device=self.A_oo.device)
        L = self._L_at(list(range(n)))
        return (L[12:] - L[:-12]).pow(2).mean()

    @torch.no_grad()
    def summary(self):
        a_eff = self.alpha.max().item() * ((1.0 + self.season_amp) if self.seasonal else 1.0)
        return {"alpha_eff_max": round(a_eff, 4),
                "beta_min": round(self.beta.min().item(), 4),
                "kappa": round(F.softplus(self.raw_kappa).item(), 4),
                "smooth_w": [round(x, 3) for x in
                             torch.softmax(self.hist_logits, 0).tolist()]}