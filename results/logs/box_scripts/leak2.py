import sys, torch, numpy as np
from df.enhance import enhance, init_df
torch.set_flush_denormal(True)
import os, time
if os.environ.get("NOCUDNN"): torch.backends.cudnn.enabled = False
t0 = time.time()
model, st, _ = init_df()
rng = np.random.default_rng(0)
def rss(): return int(open("/proc/self/statm").read().split()[1])*4096//2**20
for i in range(80):
    n = int(48000 * rng.uniform(2, 10))
    x = torch.from_numpy(rng.standard_normal(n).astype("float32")*0.05).unsqueeze(0)
    with torch.no_grad():
        y = enhance(model, st, x)
    if i % 20 == 0: print(sys.argv[1], i, rss(), "MB", flush=True)
print(sys.argv[1], "end", rss(), "MB", round(time.time()-t0,1), "s")
