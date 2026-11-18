import os, sys, resource, torch, numpy as np
from df.enhance import enhance, init_df
torch.set_flush_denormal(True)
model, st, _ = init_df()
x = torch.from_numpy(np.random.randn(48000*5).astype("float32")*0.05).unsqueeze(0)
def rss(): return int(open("/proc/self/statm").read().split()[1])*4096//2**20
for i in range(60):
    with torch.no_grad():
        y = enhance(model, st, x)
    if i % 15 == 0: print(sys.argv[1], i, rss(), "MB", flush=True)
print(sys.argv[1], "end", rss(), "MB")
