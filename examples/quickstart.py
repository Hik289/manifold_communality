"""QuantileAdam on the 49 cutpoints of a 50-class ordinal regression (synthetic data, CPU, about 10 s)."""
import torch
import torch.nn.functional as F
from quantileadam import QuantileAdam, Thresholds

torch.manual_seed(0)
n, d, C = 4000, 8, 50
X = torch.randn(n, d)
z = X @ torch.randn(d) + torch.logit(torch.rand(n).clamp(1e-6, 1 - 1e-6))        # latent variable
y = torch.bucketize(z, torch.quantile(z, torch.arange(1, C) / C))                # C classes of equal frequency

net = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1))
cuts = Thresholds(torch.logit(torch.arange(1, C) / C))     # K = C - 1 cutpoints at equal masses
opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
qopt = QuantileAdam([cuts], lr=1e-2)                       # Adam in quantile coordinates


def nll(eta, t, y):
    cdf = torch.sigmoid(t.unsqueeze(0) - eta.unsqueeze(1))                       # P(Y <= k | x)
    p = torch.diff(F.pad(cdf, (1, 1), value=0.0).index_fill(1, torch.tensor([C]), 1.0), dim=1)
    return -torch.log(p.gather(1, y.unsqueeze(1)).clamp_min(1e-12)).mean()


def latent_sample(x):
    """A sample of the variable the cutpoints cut: the latent score plus logistic noise."""
    eta = net(x).squeeze(-1).detach().double()
    return (eta + torch.logit(torch.rand_like(eta).clamp(1e-6, 1 - 1e-6))).unsqueeze(1)


qopt.fit_charts({0: latent_sample(X)})
for epoch in range(30):
    for b in torch.randperm(n).split(256):
        loss = nll(net(X[b]).squeeze(-1), cuts.knots[0], y[b])
        opt.zero_grad(); qopt.zero_grad()
        loss.backward()
        cuts.last_input = latent_sample(X[b])              # the chart follows the latent variable
        opt.step(); qopt.step()
    if epoch % 10 == 9:
        with torch.no_grad():
            print(f'epoch {epoch + 1:3d}   train NLL {nll(net(X).squeeze(-1), cuts.knots[0], y):.3f}'
                  f'   (uniform guess: {torch.log(torch.tensor(float(C))):.3f})')
assert (torch.diff(cuts.knots[0]) > 0).all(), 'cutpoints must stay ordered'
print('cutpoints ordered:', bool((torch.diff(cuts.knots[0]) > 0).all()))
