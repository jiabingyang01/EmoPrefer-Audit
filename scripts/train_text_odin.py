"""ODIN-style doubly-disentangled reward model (text), unified 5-fold CV protocol
matching every other judge in the paper (same KFold seed 42; saves p_a1 probs so it
enters the sliced/bootstrap evaluation in shortcut_probes.py / eval_split.py).

Per-description reward r(d) = r_C + r_L + r_G from a shared LoRA trunk (3 linear heads
on the last-token hidden state). Bradley-Terry on the SUM. ODIN decorrelation
(Chen et al., ICML'24): drive corr(r_C,len)->0 and corr(r_C,gen-prior)->0 while r_L
absorbs length and r_G absorbs the generator prior; plus head-weight orthogonality.
Inference uses only r_C (the decorrelated content head):
p_a1 = sigmoid(r_C(d1) - r_C(d2)).
"""
import os, argparse, random
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.model_selection import KFold
from collections import defaultdict

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
FILES = {"v1": "preference_emoprefer_with_modelnames.csv",
         "v2": "preference_emopreferv2_with_modelnames.csv"}
PROMPT = "Emotion description of a video clip:\n{d}\n\nRate how good this description is."


class Trunk(nn.Module):
    def __init__(self, base, hid):
        super().__init__(); self.base = base
        self.c = nn.Linear(hid, 1); self.l = nn.Linear(hid, 1); self.g = nn.Linear(hid, 1)

    def reward(self, ids, mask):
        out = self.base(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        h = out.hidden_states[-1]
        last = mask.sum(1) - 1
        h = h[torch.arange(h.size(0)), last].float()
        return self.c(h).squeeze(-1), self.l(h).squeeze(-1), self.g(h).squeeze(-1)


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="v2", choices=["v1", "v2"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=1.0, help="decorrelation weight")
    ap.add_argument("--lam_o", type=float, default=1.0, help="head orthogonality weight")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_len", type=int, default=400)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--model", default=MODEL, help="Hugging Face model ID or local path")
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    args = ap.parse_args()
    args.exp = args.exp or f"odin_{args.which}_f{args.fold}"
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda"
    from transformers import AutoTokenizer, AutoModel
    from peft import LoraConfig, get_peft_model

    df = pd.read_csv(Path(args.data_dir) / FILES[args.which]).dropna(
        subset=["a1", "a2", "preference"]).reset_index(drop=True)
    kf = KFold(args.nfold, shuffle=True, random_state=42)
    tr_idx, te_idx = list(kf.split(np.arange(len(df))))[args.fold]

    # generator win-rate prior + length, from TRAIN fold only
    wins = defaultdict(lambda: [0, 0])
    for i in tr_idx:
        r = df.iloc[i]
        if r["preference"] == "same": continue
        w = r["model1"] if r["preference"] == "a1" else r["model2"]
        lo = r["model2"] if r["preference"] == "a1" else r["model1"]
        wins[w][0] += 1; wins[w][1] += 1; wins[lo][1] += 1
    gp = {m: (w / t if t else 0.5) for m, (w, t) in wins.items()}

    def feat(r, which):
        d = str(r["a1"]) if which == 1 else str(r["a2"])
        m = r["model1"] if which == 1 else r["model2"]
        return len(d), gp.get(m, 0.5)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    base = get_peft_model(base, lora)
    model = Trunk(base, base.config.hidden_size).to(device).to(torch.bfloat16)
    model.c.to(torch.float32); model.l.to(torch.float32); model.g.to(torch.float32)

    def enc(texts):
        e = tok([PROMPT.format(d=str(t)[:1200]) for t in texts], return_tensors="pt",
                padding=True, truncation=True, max_length=args.max_len)
        return e["input_ids"].to(device), e["attention_mask"].to(device)

    def reward_sum(texts):
        ids, mask = enc(texts)
        q, l, g = model.reward(ids, mask)
        return q.float(), l.float(), g.float()

    pairs = []
    for i in tr_idx:
        r = df.iloc[i]
        if r["preference"] == "same": continue
        d1, d2 = str(r["a1"]), str(r["a2"])
        l1, g1 = feat(r, 1); l2, g2 = feat(r, 2)
        if r["preference"] == "a1":
            pairs.append((d1, d2, l1, g1, l2, g2))
        else:
            pairs.append((d2, d1, l2, g2, l1, g1))
    print(f"[{args.exp}] train pairs={len(pairs)} test={len(te_idx)} generators={len(gp)}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    for ep in range(args.epochs):
        random.shuffle(pairs); model.train(); tot = 0
        for s in range(0, len(pairs), args.bs):
            b = pairs[s:s + args.bs]
            win, lose = [x[0] for x in b], [x[1] for x in b]
            lw = torch.tensor([x[2] for x in b], dtype=torch.float32, device=device)
            gw = torch.tensor([x[3] for x in b], dtype=torch.float32, device=device)
            ll = torch.tensor([x[4] for x in b], dtype=torch.float32, device=device)
            gl_ = torch.tensor([x[5] for x in b], dtype=torch.float32, device=device)
            qw, lw_h, gw_h = reward_sum(win); ql, ll_h, gl_h = reward_sum(lose)
            rw = qw + lw_h + gw_h; rl = ql + ll_h + gl_h
            bt = -torch.nn.functional.logsigmoid(rw - rl).mean()
            Q = torch.cat([qw, ql]); L = torch.cat([lw_h, ll_h]); G = torch.cat([gw_h, gl_h])
            LEN = torch.cat([lw, ll]); GP = torch.cat([gw, gl_])
            dec = (pearson(Q, LEN).abs() + pearson(Q, GP).abs()
                   - pearson(L, LEN) - pearson(G, GP))
            orth = (model.c.weight @ model.l.weight.T).abs().mean() + (model.c.weight @ model.g.weight.T).abs().mean()
            loss = bt + args.lam * dec + args.lam_o * orth
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += bt.item()
        print(f"  ep{ep} bt={tot/max(1,len(pairs)//args.bs):.3f}", flush=True)

    # Inference uses r_C only: p_a1 = sigmoid(r_C(d1) - r_C(d2)).
    model.eval(); names, p_a1s, gts = [], [], []
    qs, ls, gs, lens, gps = [], [], [], [], []
    with torch.no_grad():
        for i in te_idx:
            r = df.iloc[i]
            q1, _, _ = reward_sum([str(r["a1"])]); q2, _, _ = reward_sum([str(r["a2"])])
            p = torch.sigmoid(q1 - q2).item()
            names.append(str(r["name"])); p_a1s.append(float(p)); gts.append(str(r["preference"]))
            if r["preference"] != "same":
                for wi, q in ((1, q1.item()), (2, q2.item())):
                    le, gpv = feat(r, wi); qs.append(q); lens.append(le); gps.append(gpv)
    qc_len = np.corrcoef(qs, lens)[0, 1] if len(qs) > 2 else float("nan")
    qc_g = np.corrcoef(qs, gps)[0, 1] if len(qs) > 2 else float("nan")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / f"{args.exp}_probs.npz",
             name=np.array(names, dtype=object), p_a1=np.array(p_a1s),
             gt=np.array(gts, dtype=object))
    print(f"[{args.exp}] DONE saved {len(names)} | corr(r_C,len)={qc_len:.2f} corr(r_C,gprior)={qc_g:.2f}", flush=True)


if __name__ == "__main__":
    main()
