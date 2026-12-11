import torch, time, sys
from quantileadam.kan import KAN
from quantileadam.optim import KnotOptimizer
dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
torch.set_num_threads(2)
X = torch.randn(13000, 8, device=dev); y = torch.randn(13000, 1, device=dev)
for mode in ['fixed', 'raw', 'quantile']:
    m = KAN([8, 32, 1]).to(dev)
    opt = torch.optim.Adam([p for n, p in m.named_parameters() if not n.endswith('knots')], lr=1e-3)
    ko = KnotOptimizer(list(m.layers), mode=mode, lr=1e-3)
    if mode == 'quantile':
        ins = {0: X[:4096].double(), 1: m.layers[0](X[:4096]).detach().double()}
        ko.fit_charts(ins); m.set_record(True)
    for l in m.layers: l.knots.requires_grad_(mode != 'fixed')
    t0 = time.time(); n = 0
    for i in range(0, 13000 - 256, 256):
        idx = torch.randint(0, 13000, (256,), device=dev)
        out = m(X[idx]); loss = ((out - y[idx]) ** 2).mean()
        opt.zero_grad(); ko.zero_grad(); loss.backward(); opt.step(); ko.step(); n += 1
    if dev != 'cpu': torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print(dev, mode, f'{dt*1000:.2f} ms/step -> {dt*n*2000/60:.1f} min per 2000 epochs', flush=True)
