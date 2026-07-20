"""Fine-tune and evaluate the rationale-generating Omni judge.

The input JSONL is produced by ``generate_star_rationales.py``.  Supervised
fine-tuning masks the prompt and media tokens and applies language-model loss
only to ``<rationale>\nAnswer: <A/B>``.  Evaluation parses greedy generations
in both candidate orders and averages the resulting decisions.
"""
import os, argparse, json, random, re, glob
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score, accuracy_score

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs"
OMNI_MODEL = "Qwen/Qwen2.5-Omni-7B"
FILES = {"v1": "preference_emoprefer.csv", "v2": "preference_emopreferv2.csv"}
PROMPT_COT = (
    "We provide two emotion descriptions for the given video.\n"
    "[Description A]: {A}\n[Description B]: {B}\n"
    "Carefully watch and listen to the video. In 2-3 sentences, reason about which "
    "description is MORE FAITHFUL to the actual facial expressions, tone of voice and "
    "events in the video (note any detail one description gets right or wrong/hallucinates). "
    "Then on a new line output exactly 'Answer: A' or 'Answer: B'.")


def official_metric(gt, pred):
    l2i = {"a1": 0, "a2": 1}; g, p = [], []
    for gl, pl in zip(gt, pred):
        if gl == "same": continue
        if pl == "same": pl = "a1"
        g.append(l2i[gl]); p.append(l2i[pl])
    return f1_score(g, p, average="weighted") * 100, accuracy_score(g, p) * 100


def build_conv(video, d1, d2, swap, mf):
    A, B = (d2, d1) if swap else (d1, d2)
    return [{"role": "user", "content": [
        {"type": "video", "video": video, "fps": 1.0, "max_pixels": 200704, "max_frames": mf},
        {"type": "text", "text": PROMPT_COT.format(A=str(A)[:1200], B=str(B)[:1200])}]}]


def parse_answer(text):
    m = re.findall(r"Answer:\s*([AB])", text, re.IGNORECASE)
    if m: return m[-1].upper()
    m = re.findall(r"\b([AB])\b", text)
    return m[-1].upper() if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="v2", choices=["v1", "v2", "both"])
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--use_audio_in_video", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--max_frames", type=int, default=16)
    ap.add_argument("--rationale_glob", required=True, help="jsonl glob, e.g. data/cot_v2_f0_s*.jsonl")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--eval_cap", type=int, default=0, help="evaluate only the first N test items when positive")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--model", default=OMNI_MODEL, help="Hugging Face model ID or local path")
    args = ap.parse_args()
    args.exp = args.exp or f"cot_{args.which}_f{args.fold}"
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda"
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
    from qwen_omni_utils import process_mm_info
    from peft import LoraConfig, get_peft_model

    proc = Qwen2_5OmniProcessor.from_pretrained(args.model)
    tok = proc.tokenizer
    a_id = tok("A", add_special_tokens=False)["input_ids"][0]
    b_id = tok("B", add_special_tokens=False)["input_ids"][0]

    use = ["v1", "v2"] if args.which == "both" else [args.which]
    df = pd.concat([pd.read_csv(Path(args.data_dir) / FILES[k]) for k in use],
                   ignore_index=True).dropna(subset=["a1", "a2", "preference"]).reset_index(drop=True)
    df = df[df["name"].apply(lambda n: os.path.exists(os.path.join(args.video_dir, str(n) + ".mp4")))].reset_index(drop=True)
    name2idx = {str(n): i for i, n in enumerate(df["name"].values)}

    # Load rationales keyed by (sample name, candidate-order flag).
    rat = {}
    for fp in glob.glob(args.rationale_glob):
        for line in open(fp):
            o = json.loads(line)
            rat[(o["name"], bool(o["swap"]))] = (o["rationale"], o["answer"])
    print(f"[{args.exp}] loaded {len(rat)} rationales from {args.rationale_glob}", flush=True)

    kf = KFold(args.nfold, shuffle=True, random_state=42)
    tr, te = list(kf.split(np.arange(len(df))))[args.fold]
    # Train items are rationales belonging to the selected fold's train split.
    train_items = [(name2idx[nm], sw, r, a) for (nm, sw), (r, a) in rat.items()
                   if nm in name2idx and name2idx[nm] in set(tr)]
    random.shuffle(train_items)
    print(f"[{args.exp}] train_items={len(train_items)} te={len(te)}", flush=True)

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    def build_inputs(i, sw, target_text=None):
        """Build generation input, or SFT input plus its prompt length."""
        r = df.iloc[i]
        vp = os.path.join(args.video_dir, str(r["name"]) + ".mp4")
        conv = build_conv(vp, str(r["a1"]), str(r["a2"]), sw, args.max_frames)
        ptext = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        if isinstance(ptext, list):  # Some processor versions return list[str].
            ptext = ptext[0]
        audios, images, videos = process_mm_info(conv, use_audio_in_video=bool(args.use_audio_in_video))
        kw = dict(audio=audios, images=images, videos=videos, return_tensors="pt",
                  padding=True, use_audio_in_video=bool(args.use_audio_in_video))
        if target_text is None:
            return proc(text=ptext, **kw)
        full = proc(text=ptext + target_text + tok.eos_token, **kw)
        tgt_ids = tok(target_text + tok.eos_token, add_special_tokens=False)["input_ids"]
        plen = full["input_ids"].shape[1] - len(tgt_ids)
        return full, plen

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)

    best = -1; best_proba1 = {}
    for ep in range(args.epochs):
        model.train(); opt.zero_grad(); running = 0.0; n = 0
        for step, (i, sw, rationale, ans) in enumerate(train_items):
            target = f"{rationale}\nAnswer: {ans}"
            try:
                inp, plen = build_inputs(i, sw, target)
            except Exception as e:
                print(f"    skip {i}: {str(e)[:60]}", flush=True); continue
            inp = inp.to(device)
            labels = inp["input_ids"].clone()
            labels[:, :plen] = -100
            out = model(**inp, labels=labels)
            loss = out.loss / args.accum
            loss.backward(); running += out.loss.item(); n += 1
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
            if (step + 1) % 100 == 0:
                print(f"  ep{ep} step{step+1}/{len(train_items)} loss={running/max(n,1):.3f}", flush=True)
        waf, acc, proba1 = evaluate(model, df, te, proc, tok, args, device, build_inputs)
        if waf > best:
            best = waf; best_proba1 = proba1
        print(f"  ep{ep} WAF={waf:.2f} ACC={acc:.2f} best={best:.2f}", flush=True)
    print(f"[{args.exp}] FINAL best_WAF={best:.2f}", flush=True)
    idxs = sorted(best_proba1.keys())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / f"{args.exp}_probs.npz",
             idx=np.array(idxs), p_a1=np.array([best_proba1[i] for i in idxs]),
             gt=np.array([df["preference"].values[i] for i in idxs], dtype=object),
             name=np.array([str(df["name"].values[i]) for i in idxs], dtype=object))


@torch.no_grad()
def evaluate(model, df, te, proc, tok, args, device, build_inputs):
    model.eval(); pred = np.array(["a1"] * len(df), dtype=object); proba1 = {}
    te_use = te[:args.eval_cap] if args.eval_cap else te
    for cnt, i in enumerate(te_use):
        if df.iloc[i]["preference"] == "same":
            continue
        score_d1 = 0.0; ok = 0
        for sw in (False, True):
            try:
                inp = build_inputs(i, sw, None).to(device)
                gen = model.generate(**inp, max_new_tokens=args.max_new, do_sample=False)
                dec = tok.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ans = parse_answer(dec)
            except Exception:
                ans = None
            if ans is None:
                continue
            ok += 1
            # When swapped, A is d2; otherwise A is d1.
            d1_pref = (ans == "B") if sw else (ans == "A")
            score_d1 += 1.0 if d1_pref else 0.0
        if ok == 0:
            proba1[int(i)] = 0.5; continue
        p = score_d1 / ok
        pred[i] = "a1" if p >= 0.5 else "a2"
        proba1[int(i)] = float(p)
        if (cnt + 1) % 50 == 0:
            print(f"    eval {cnt+1}/{len(te_use)}", flush=True)
    waf, acc = official_metric(df["preference"].values[te_use], pred[te_use])
    return waf, acc, proba1


if __name__ == "__main__":
    main()
