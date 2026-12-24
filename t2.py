import tempfile, torch
from executorch.exir import to_edge
from executorch.runtime import Runtime
class Add(torch.nn.Module):
    def forward(self, x, y): return x + y
i = (torch.ones(2, 2), torch.ones(2, 2))
buf = to_edge(torch.export.export(Add(), i)).to_executorch().buffer
with tempfile.NamedTemporaryFile() as f:
    f.write(buf); f.flush()
    try: Runtime.get().load_program(f.name); print("RESULT open tempfile ok")
    except RuntimeError as e: print("RESULT open tempfile", ascii(str(e))[-40:])
