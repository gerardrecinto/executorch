import sys, tempfile, torch
from pathlib import Path
from executorch.exir import to_edge
from executorch.runtime import Runtime
class Add(torch.nn.Module):
    def forward(self, x, y): return x + y
i = (torch.ones(2, 2), torch.ones(2, 2))
buf = to_edge(torch.export.export(Add(), i)).to_executorch().buffer
bad = 0
for name in ("models", "mod\u00e8les", "\u30e2\u30c7\u30eb"):
    p = Path(tempfile.mkdtemp()) / name / "model.pte"; p.parent.mkdir(); p.write_bytes(buf)
    try:
        Runtime.get().load_program(p).load_method("forward").execute(i); r = "ok"
    except RuntimeError as e: r = "RuntimeError " + ascii(str(e))[-60:]; bad += 1
    print("RESULT", ascii(name), r, flush=True)
sys.exit(bad)
