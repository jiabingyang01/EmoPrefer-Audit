"""MER-Prefer with Qwen2.5-7B-Instruct as a position-robust preference classifier.

Model scores "is description A preferred over description B?" with a 2-way head.
Training is SYMMETRIC: each labeled pair contributes both (A=d1,B=d2) and
(A=d2,B=d1) with flipped label -> no position bias. Inference averages both
orders. Trained with LoRA (bf16). Evaluated with the OFFICIAL 2-class metric
(drop GT=='same', WAF over {a1,a2}).
"""
import os, argparse, random
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score, accuracy_score

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
FILES = {"v1": "preference_emoprefer.csv", "v2": "preference_emopreferv2.csv"}

PROMPT = ("You are an expert judge of emotion descriptions for a video clip. "
          "Two descriptions are given.\n\n[Description A]\n{A}\n\n[Description B]\n{B}\n\n"
          "Which description is the better, more faithful and well-grounded emotion "
          "description that a human would prefer? Answer with A or B.")


def official_metric(gt, pred):
    l2i = {"a1": 0, "a2": 1}; g, p = [], []
    for gl, pl in zip(gt, pred):
        if gl == "same": continue
        if pl == "same": pl = "a1"
        g.append(l2i[gl]); p.append(l2i[pl])
    return f1_score(g, p, average="weighted") * 100, accuracy_score(g, p) * 100


def load(which, data_dir):
    use = ["v1", "v2"] if which == "both" else [which]
    return pd.concat([pd.read_csv(Path(data_dir) / FILES[k]) for k in use],
                     ignore_index=True).dropna(subset=["a1", "a2", "preference"]).reset_index(drop=True)


class PrefDS(Dataset):
    """Each non-'same' pair -> 2 symmetric examples. label=1 means A preferred."""
    def __init__(self, df, idxs, tok, max_len=768, train=True, symmetric=True, debias_length=False):
        self.tok = tok; self.max_len = max_len; self.items = []
        import random as _r
        pairs = []
        for i in idxs:
            r = df.iloc[i]; pref = r["preference"]
            if pref == "same":
                continue
            d1, d2 = str(r["a1"]), str(r["a2"])
            win, lose = (d1, d2) if pref == "a1" else (d2, d1)
            pairs.append((d1, d2, 1 if pref == "a1" else 0, len(win) > len(lose)))
        if train and debias_length:  # counterfactual length-debias: balance winner-longer vs -shorter
            lo = [p for p in pairs if p[3]]; sh = [p for p in pairs if not p[3]]
            k = min(len(lo), len(sh)); _r.seed(0)
            pairs = _r.sample(lo, k) + _r.sample(sh, k)
            print(f"  [debias_length] balanced to {len(pairs)} pairs (longer/shorter each {k})", flush=True)
        for d1, d2, y, _ in pairs:
            self.items.append((d1, d2, y))
            if train and symmetric:  # add swapped for position robustness (ablation: off)
                self.items.append((d2, d1, 1 - y))

    def __len__(self): return len(self.items)

    def __getitem__(self, k):
        A, B, y = self.items[k]
        text = PROMPT.format(A=A[:1500], B=B[:1500])
        msg = [{"role": "user", "content": text}]
        ids = self.tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True,
                                           truncation=True, max_length=self.max_len)
        return {"input_ids": ids, "label": y}


def collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"]); ids[i, :n] = torch.tensor(b["input_ids"]); mask[i, :n] = 1
    y = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    return ids, mask, y


@torch.no_grad()
def eval_official(model, df, te, tok, device, bs=8, dual=True):
    model.eval()
    pred = np.array(["a1"] * len(df), dtype=object)
    proba1 = {}
    a_first = 0; n_dec = 0; inconsist = 0
    for start in range(0, len(te), bs):
        chunk = te[start:start + bs]
        # both orders
        p1 = _score(model, df, chunk, tok, device, swap=False)  # P(d1 pref) order1
        p2 = _score(model, df, chunk, tok, device, swap=True)   # P(d2 pref) order2 -> P(d1)=1-p2
        pfinal = 0.5 * (p1 + (1 - p2)) if dual else p1           # ablation: single-order = p1 only
        for j, i in enumerate(chunk):
            pred[i] = "a1" if pfinal[j] > 0.5 else "a2"
            proba1[int(i)] = float(pfinal[j])
            if df.iloc[i]["preference"] != "same":               # position-bias stats
                n_dec += 1
                a_first += int(p1[j] > 0.5)                       # order1 picks first position (d1)?
                inconsist += int((p1[j] > 0.5) != ((1 - p2[j]) > 0.5))  # two orders disagree?
    waf, acc = official_metric(df["preference"].values[te], pred[te])
    bias = {"a_first": a_first / max(1, n_dec), "inconsist": inconsist / max(1, n_dec)}
    return waf, acc, proba1, bias


@torch.no_grad()
def _score(model, df, idxs, tok, device, swap):
    items = []
    for i in idxs:
        r = df.iloc[i]; d1, d2 = str(r["a1"]), str(r["a2"])
        A, B = (d2, d1) if swap else (d1, d2)
        text = PROMPT.format(A=A[:1500], B=B[:1500])
        ids = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                      add_generation_prompt=True, truncation=True, max_length=640)
        items.append({"input_ids": ids, "label": 0})
    ids, mask, _ = collate(items, tok.pad_token_id)
    out = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
    pA = torch.softmax(out, -1)[:, 1].float().cpu().numpy()  # P(A preferred)
    return pA  # if not swap: P(d1 pref); if swap: P(d2 pref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="both", choices=["v1", "v2", "both"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--symmetric", type=int, default=1)
    ap.add_argument("--dual_eval", type=int, default=1)
    ap.add_argument("--debias_length", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    args = ap.parse_args()
    args.exp = args.exp or f"qwen_{args.which}_f{args.fold}"
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda"
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    df = load(args.which, args.data_dir)
    kf = KFold(args.nfold, shuffle=True, random_state=42)
    splits = list(kf.split(np.arange(len(df))))
    tr, te = splits[args.fold]
    print(f"[{args.exp}] n={len(df)} train={len(tr)} test={len(te)} "
          f"eval(non-same)={(df['preference'].values[te]!='same').sum()}", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa")
    model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = False
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type="SEQ_CLS")
    model = get_peft_model(model, lora).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_ds = PrefDS(df, tr, tok, max_len=args.max_len, train=True, symmetric=bool(args.symmetric), debias_length=bool(args.debias_length))
    dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    print(f"  train_examples(symmetric)={len(train_ds)} steps/epoch={len(dl)}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    ce = nn.CrossEntropyLoss()
    best = -1; best_proba1 = {}
    import time as _t
    for ep in range(args.epochs):
        model.train(); tot = 0; t0 = _t.time()
        opt.zero_grad()
        for step, (ids, mask, y) in enumerate(dl):
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            loss = ce(out, y.to(device)) / args.accum
            loss.backward(); tot += loss.item() * args.accum
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad()
            if (step + 1) % 150 == 0:
                print(f"    ep{ep} step{step+1}/{len(dl)} loss={tot/(step+1):.3f} "
                      f"({(step+1)/(_t.time()-t0):.1f} it/s)", flush=True)
        waf, acc, proba1, bias = eval_official(model, df, te, tok, device, dual=bool(args.dual_eval))
        if waf > best:
            best = waf; best_proba1 = proba1
        print(f"  ep{ep} loss={tot/len(dl):.3f} WAF={waf:.2f} ACC={acc:.2f} best={best:.2f} "
              f"a_first={bias['a_first']:.3f} inconsist={bias['inconsist']:.3f}", flush=True)
    print(f"[{args.exp}] FINAL best_WAF={best:.2f}", flush=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{args.exp}.txt").open("w", encoding="utf-8") as f:
        f.write(f"{args.exp}\tbest_WAF={best:.2f}\n")
    # save out-of-fold preference probabilities (for calibration + ensemble)
    idxs = sorted(best_proba1.keys())
    np.savez(output_dir / f"{args.exp}_probs.npz",
             idx=np.array(idxs), p_a1=np.array([best_proba1[i] for i in idxs]),
             gt=np.array([df["preference"].values[i] for i in idxs], dtype=object),
             name=np.array([str(df["name"].values[i]) for i in idxs], dtype=object))


if __name__ == "__main__":
    main()
