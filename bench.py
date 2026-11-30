"""bench.py - find out where the training time goes (run once, then delete)."""
import time
import torch
import torch.nn as nn
from model import MobileNetV3Mini

dev = "cuda"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| cuDNN", torch.backends.cudnn.version())
x = torch.randn(128, 3, 32, 32, device=dev)
y = torch.randint(0, 10, (128,), device=dev)
ce = nn.CrossEntropyLoss()

def run(name, benchmark=True, channels_last=False, amp=False, steps=40):
    torch.backends.cudnn.benchmark = benchmark
    torch.manual_seed(0)
    m = MobileNetV3Mini().to(dev)
    xx = x
    if channels_last:
        m = m.to(memory_format=torch.channels_last); xx = x.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = ce(m(xx), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    for _ in range(10): step()          # warm-up
    torch.cuda.synchronize(); t = time.time()
    for _ in range(steps): step()
    torch.cuda.synchronize(); ms = (time.time() - t) / steps * 1000
    print(f"{name:<32} {ms:7.1f} ms/step  ->  about {ms*391/1000:6.1f} s per epoch")

run("1. current settings")
run("2. cudnn.benchmark off", benchmark=False)
run("3. channels_last", channels_last=True)
run("4. mixed precision (fp16)", amp=True)
run("5. mixed precision + chan_last", amp=True, channels_last=True)
