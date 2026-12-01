"""Synthetic PyTorch tasks in KernelBench's file format, for TRAINING only.

A task is a head op (conv / linear / matmul / none) followed by a chain of tail ops
(activations, arithmetic, norms, reductions, pooling). Any chain whose op-name
signature equals a KernelBench Level 2 task's signature is rejected, so the test set
stays unseen.

    python -m kopt.synth 2000 data/synth/tasks.jsonl --seed 0
"""
import json
import random
import re
import sys

from kopt import kernelbench

ACTS = {  # name -> expression on `x`
    "ReLU": "torch.relu(x)", "LeakyReLU": "F.leaky_relu(x, negative_slope={a})", "GELU": "F.gelu(x)",
    "Tanh": "torch.tanh(x)", "Sigmoid": "torch.sigmoid(x)", "Swish": "x * torch.sigmoid(x)",
    "Mish": "F.mish(x)", "HardSwish": "F.hardswish(x)", "Hardtanh": "F.hardtanh(x, min_val={lo}, max_val={hi})",
    "ELU": "F.elu(x)", "Softplus": "F.softplus(x)", "HardSigmoid": "F.hardsigmoid(x)", "SELU": "F.selu(x)",
    "Softsign": "F.softsign(x)", "ReLU6": "F.relu6(x)", "Abs": "torch.abs(x)", "Square": "x * x",
    "Exp": "torch.exp(x * 0.1)", "Sqrt": "torch.sqrt(torch.abs(x) + 1e-6)",
}
ARITH = {
    "Scaling": "x * self.{p}", "Divide": "x / self.{p}", "Add": "x + self.{p}", "Subtract": "x - self.{p}",
    "Clamp": "torch.clamp(x, min={lo}, max={hi})", "Multiply": "x * self.{p}",
}


class Gen:
    def __init__(self, rng):
        self.r = rng
        self.init_args = []      # (name, value) - constructor arguments
        self.init_lines = []
        self.fwd = []
        self.ops = []
        self.n = 0

    def arg(self, name, value):
        base, i = name, 2
        while any(a == name for a, _ in self.init_args):
            name, i = f"{base}{i}", i + 1
        self.init_args.append((name, value))
        return name

    def uid(self, s):
        self.n += 1
        return f"{s}{self.n}"

    # ---------------- heads ----------------
    def head(self):
        r = self.r
        kind = r.choices(["Conv2d", "Conv3d", "ConvTranspose2d", "ConvTranspose3d", "Conv1d", "Gemm",
                          "Matmul", "BMM", "None"], [14, 6, 6, 6, 5, 16, 10, 4, 33])[0]
        if kind.startswith("Conv"):
            nd = int(kind[-2])
            cin, cout = r.choice([3, 8, 16, 32, 64]), r.choice([16, 32, 64, 128])
            ks = r.choice([1, 3, 3, 3, 5]) if nd < 3 else r.choice([1, 3, 3])
            b = r.choice([8, 16, 32, 64, 128]) if nd < 3 else r.choice([4, 8, 16])
            sp = {1: r.choice([1024, 4096, 16384]), 2: r.choice([32, 64, 128, 224]), 3: r.choice([16, 24, 32])}[nd]
            if nd == 2 and b * cout * sp * sp > 2 ** 27:
                b = max(4, 2 ** 27 // (cout * sp * sp))
            if nd == 1 and b * cout * sp > 2 ** 26:
                b = 8
            a_in, a_out, a_k = self.arg("in_channels", cin), self.arg("out_channels", cout), self.arg("kernel_size", ks)
            extra = ""
            stride, pad = r.choice([1, 1, 2]), r.choice([0, ks // 2])
            if r.random() < 0.6:
                extra = f", stride={stride}, padding={pad}"
            if "Transpose" not in kind and r.random() < 0.15:
                extra += ", bias=False"
            self.init_lines.append(f"self.conv = nn.{kind}({a_in}, {a_out}, {a_k}{extra})")
            self.fwd.append("x = self.conv(x)")
            self.shape = [b, cin] + [sp] * nd
            self.channels, self.spatial = cout, nd
        elif kind == "Gemm":
            fin, fout = r.choice([256, 512, 1024, 2048, 4096]), r.choice([256, 512, 1024, 2048, 4096])
            b = r.choice([64, 128, 256, 512, 1024, 2048])
            a_in, a_out = self.arg("in_features", fin), self.arg("out_features", fout)
            self.init_lines.append(f"self.linear = nn.Linear({a_in}, {a_out}{', bias=False' if r.random() < 0.15 else ''})")
            self.fwd.append("x = self.linear(x)")
            self.shape = [b, fin]
            self.channels, self.spatial = fout, 0
        elif kind == "Matmul":
            fin, fout = r.choice([256, 512, 1024, 2048]), r.choice([256, 512, 1024, 2048])
            b = r.choice([128, 256, 512, 1024])
            a_in, a_out = self.arg("in_features", fin), self.arg("out_features", fout)
            self.init_lines.append(f"self.weight = nn.Parameter(torch.randn({a_in}, {a_out}) * 0.02)")
            self.fwd.append(r.choice(["x = torch.matmul(x, self.weight)", "x = x @ self.weight"]))
            self.shape = [b, fin]
            self.channels, self.spatial = fout, 0
        elif kind == "BMM":
            b, n, m, k = r.choice([16, 32, 64]), r.choice([64, 128, 256]), r.choice([64, 128, 256]), r.choice([64, 128, 256])
            a_m, a_k = self.arg("inner_dim", m), self.arg("out_dim", k)
            self.init_lines.append(f"self.weight = nn.Parameter(torch.randn({a_m}, {a_k}) * 0.05)")
            self.fwd.append("x = torch.bmm(x, self.weight.unsqueeze(0).expand(x.shape[0], -1, -1))")
            self.shape = [b, n, m]
            self.channels, self.spatial = None, 0
            self.rank3 = True
        else:
            nd = r.choice([0, 0, 2])
            if nd == 0:
                self.shape = [r.choice([256, 1024, 4096, 8192]), r.choice([512, 1024, 4096, 8192])]
                self.channels, self.spatial = self.shape[1], 0
            else:
                c = r.choice([16, 32, 64])
                self.shape = [r.choice([16, 32, 64]), c, r.choice([64, 128]), r.choice([64, 128])]
                self.channels, self.spatial = c, 2
        if kind != "None":
            self.ops.append(kind)
        self.reduced = False

    # ---------------- tails ----------------
    def tail(self):
        r = self.r
        choices = ["act"] * 6 + ["arith"] * 5
        if not self.reduced:
            choices += ["norm"] * 2 + ["reduce"] * 2 + (["pool"] * 2 if self.spatial in (2, 3) else []) + ["bias", "residual"]
        k = r.choice(choices)
        if k == "act":
            name = r.choice(list(ACTS))
            e = ACTS[name].format(a=r.choice([0.01, 0.1, 0.2]), lo=r.choice([-1.0, -2.0, 0.0]), hi=r.choice([1.0, 2.0, 6.0]))
            if name == "ReLU" and r.random() < 0.3:
                e = "F.relu(x)"
            self.fwd.append(f"x = {e}")
            self.ops.append(name)
        elif k == "arith":
            name = r.choice(list(ARITH))
            p = ""
            if "{p}" in ARITH[name]:
                p = self.arg({"Scaling": "scaling_factor", "Divide": "divisor", "Add": "add_value",
                              "Subtract": "subtract_value", "Multiply": "multiplier"}[name],
                             r.choice([0.5, 1.5, 2.0, 3.0, 0.1, 1.25]))
                self.init_lines.append(f"self.{p} = {p}")
            lo = r.choice([-1.0, 0.0, -0.5])
            self.fwd.append("x = " + ARITH[name].format(p=p, lo=lo, hi=lo + r.choice([1.0, 2.0, 5.0])))
            self.ops.append(name)
        elif k == "bias" and self.channels:
            shape = [self.channels] + [1] * self.spatial
            self.init_lines.append(f"self.bias = nn.Parameter(torch.randn({', '.join(map(str, shape))}) * 0.02)")
            self.fwd.append("x = x + self.bias")
            self.ops.append("BiasAdd")
        elif k == "residual":
            v = self.uid("skip")
            self.fwd.append(f"{v} = x")
            self.tail()
            self.fwd.append(f"x = x + {v}" if not self.reduced else "x = x")
            if self.fwd[-1] == "x = x":
                self.fwd.pop()
            else:
                self.ops.append("ResidualAdd")
        elif k == "norm" and self.channels:
            if self.spatial == 0:
                name = r.choice(["LayerNorm", "BatchNorm", "GroupNorm"])
            else:
                name = r.choice(["BatchNorm", "GroupNorm", "InstanceNorm"])
            c = self.channels
            if getattr(self, "rank3", False):
                return
            if name == "BatchNorm":
                cls = "BatchNorm1d" if self.spatial == 0 else f"BatchNorm{self.spatial}d"
                self.init_lines.append(f"self.bn = nn.{cls}({c})")
                self.fwd.append("x = self.bn(x)")
            elif name == "GroupNorm":
                g = r.choice([g for g in (2, 4, 8, 16) if c % g == 0])
                a = self.arg("num_groups", g)
                self.init_lines.append(f"self.gn = nn.GroupNorm({a}, {c})")
                self.fwd.append("x = self.gn(x)")
            elif name == "InstanceNorm":
                self.init_lines.append(f"self.inorm = nn.InstanceNorm{self.spatial}d({c})")
                self.fwd.append("x = self.inorm(x)")
            else:
                self.init_lines.append(f"self.ln = nn.LayerNorm({c})")
                self.fwd.append("x = self.ln(x)")
            if any(l.split(" = ")[0] in ("self.bn", "self.gn", "self.inorm", "self.ln") for l in self.init_lines[:-1]
                   if l.split(" = ")[0] == self.init_lines[-1].split(" = ")[0]):
                self.init_lines.pop(); self.fwd.pop()
                return
            self.ops.append(name)
        elif k == "pool" and self.spatial in (2, 3):
            name = r.choice(["MaxPool", "AvgPool", "GlobalAvgPool"])
            d = self.spatial
            if name == "GlobalAvgPool":
                self.fwd.append(f"x = F.adaptive_avg_pool{d}d(x, 1)" if r.random() < 0.5 else
                                f"x = x.mean(dim={tuple(range(2, 2 + d))}, keepdim=True)")
                self.reduced = True
            else:
                ksz = self.arg("pool_kernel_size", 2)
                self.fwd.append(f"x = F.{'max' if name == 'MaxPool' else 'avg'}_pool{d}d(x, {ksz})")
            self.ops.append(name)
        elif k == "reduce":
            name = r.choice(["Sum", "Mean", "Max", "Min", "LogSumExp", "Softmax", "LogSoftmax"])
            dim = r.choice([1, -1])
            kd = r.choice(["True", "True", "False"])
            e = {"Sum": f"torch.sum(x, dim={dim}, keepdim={kd})", "Mean": f"torch.mean(x, dim={dim}, keepdim={kd})",
                 "Max": f"torch.max(x, dim={dim}, keepdim={kd})[0]", "Min": f"torch.min(x, dim={dim}, keepdim={kd})[0]",
                 "LogSumExp": f"torch.logsumexp(x, dim={dim}, keepdim={kd})",
                 "Softmax": f"torch.softmax(x, dim={dim})", "LogSoftmax": f"F.log_softmax(x, dim={dim})"}[name]
            self.fwd.append(f"x = {e}")
            if "oftmax" not in name:
                self.reduced = True
                self.channels = None
            self.ops.append(name)

    def build(self):
        r = self.r
        self.head()
        target = r.choice([1, 2, 2, 3, 3, 3, 4, 4, 5]) if self.ops else r.choice([2, 3, 3, 4, 5])
        guard = 0
        while len(self.ops) < target + (1 if self.ops and self.ops[0] in HEADS else 0) and guard < 30:
            self.tail()
            guard += 1
        if len(self.ops) < 2:
            return None
        doc = ", ".join(self.ops)
        names = [a for a, _ in self.init_args]
        lines = ["import torch", "import torch.nn as nn"]
        if any("F." in l for l in self.fwd):
            lines.append("import torch.nn.functional as F")
        lines += ["", "", "class Model(nn.Module):", f'    """{doc}."""', "",
                  f"    def __init__(self{''.join(', ' + n for n in names)}):", "        super().__init__()"]
        lines += ["        " + l for l in self.init_lines]
        lines += ["", "    def forward(self, x):"] + ["        " + l for l in self.fwd] + ["        return x", "", ""]
        dims = ["batch_size"] + [f"dim{i}" for i in range(1, len(self.shape))]
        for (n, v) in self.init_args:
            lines.append(f"{n} = {v!r}")
        shape_names = []
        for d, v in zip(dims, self.shape):
            # reuse a constructor arg when it defines this dimension
            match = next((n for n, val in self.init_args if val == v and n in ("in_channels", "in_features", "inner_dim")
                          and d == "dim1" or (n == "inner_dim" and d == "dim2" and val == v)), None)
            if match:
                shape_names.append(match)
            else:
                lines.append(f"{d} = {v}")
                shape_names.append(d)
        gen = r.choice(["torch.rand({s})", "torch.randn({s})", "torch.rand({s}) * 2 - 1"]).format(s=", ".join(shape_names))
        lines += ["", "", "def get_inputs():", f"    return [{gen}]", "", "",
                  "def get_init_inputs():", f"    return [{', '.join(names)}]", ""]
        return {"ops": self.ops, "src": "\n".join(lines)}


HEADS = {"Conv2d", "Conv3d", "ConvTranspose2d", "ConvTranspose3d", "Conv1d", "Gemm", "Matmul", "BMM"}


def kernelbench_signatures():
    sigs = set()
    for lv in (1, 2):
        for t in kernelbench.load(lv):
            name = re.sub(r"^\d+_", "", t["name"])
            sigs.add(tuple(p.lower() for p in name.split("_") if p))
    return sigs


def generate(n, seed=0):
    rng = random.Random(seed)
    banned = kernelbench_signatures()
    seen, out = set(), []
    while len(out) < n:
        t = Gen(rng).build()
        if not t:
            continue
        sig = tuple(o.lower() for o in t["ops"])
        if sig in banned or t["src"] in seen:
            continue
        seen.add(t["src"])
        t["id"] = f"syn_{seed}_{len(out):05d}"
        out.append(t)
    return out


if __name__ == "__main__":
    n, path = int(sys.argv[1]), sys.argv[2]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    with open(path, "w") as f:
        for t in generate(n, seed):
            f.write(json.dumps(t) + "\n")
