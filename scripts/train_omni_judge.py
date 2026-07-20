"""Multimodal MER-Prefer: LoRA fine-tune Qwen2.5-Omni (thinker) to judge which of
two emotion descriptions is preferred, GROUNDED in the actual video+audio.

Generative + symmetric: prompt = (video, audio, [Desc A], [Desc B]) -> generate
'A' or 'B'. Each non-'same' pair -> 2 examples (both orders). LoRA on the thinker.
Eval with the official 2-class metric (dual-order averaging).

The script expects the official MER2026 media obtained under the dataset terms.
"""
import os, argparse, random, glob
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score, accuracy_score

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs"
OMNI_MODEL = "Qwen/Qwen2.5-Omni-7B"
MF = 12  # configurable max video frames
# preference csvs live in the official track3 dataset dir once downloaded; the repo
# copies (track3_emoprefer / v2) have the same columns (name,a1,a2,preference).
DS_REPO = DEFAULT_DATA_DIR
FILES = {"v1": "preference_emoprefer.csv", "v2": "preference_emopreferv2.csv"}

# official-style prompt (see MERTools/MER2026/MER2026_Track3/main_dpo_batch.py)
PROMPT = ("We provide two emotion descriptions for the given video.\n"
          "[Description A]: {A}\n[Description B]: {B}\n"
          "Based on what you actually see and hear in the video, which description is "
          "more faithful and better, and would be preferred by humans? "
          "Answer with a single letter: A or B.")
A_TOK, B_TOK = "A", "B"


def official_metric(gt, pred):
    l2i = {"a1": 0, "a2": 1}; g, p = [], []
    for gl, pl in zip(gt, pred):
        if gl == "same": continue
        if pl == "same": pl = "a1"
        g.append(l2i[gl]); p.append(l2i[pl])
    return f1_score(g, p, average="weighted") * 100, accuracy_score(g, p) * 100


def media_paths(name, video_dir, audio_dir):
    return os.path.join(video_dir, name + ".mp4"), os.path.join(audio_dir, name + ".wav")


def build_conv(video, audio, d1, d2, swap, use_audio_in_video):
    A, B = (d2, d1) if swap else (d1, d2)
    # cap video frames + resolution to keep the vision encoder memory bounded
    content = [{"type": "video", "video": video, "fps": 1.0, "max_pixels": 200704,
                "max_frames": MF}]
    if audio and os.path.exists(audio) and not use_audio_in_video:
        content.append({"type": "audio", "audio": audio})
    content.append({"type": "text", "text": PROMPT.format(A=str(A)[:1200], B=str(B)[:1200])})
    return [{"role": "user", "content": content}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="v1", choices=["v1", "v2", "both"])
    ap.add_argument("--video_dir", required=True, help="gated MER2026 track3 video dir")
    ap.add_argument("--audio_dir", default="", help="audio dir (or empty if audio-in-video)")
    ap.add_argument("--use_audio_in_video", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_frames", type=int, default=12)
    ap.add_argument("--data_csv", default="", help="override: a custom csv (name,a1,a2,preference)")
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--model", default=OMNI_MODEL, help="Hugging Face model ID or local path")
    ap.add_argument("--zero_shot", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--epochs_max_steps", type=int, default=0, help="cap steps/epoch for smoke test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exp", default=None)
    args = ap.parse_args()
    globals()["MF"] = args.max_frames
    args.exp = args.exp or f"omni_{args.which}_f{args.fold}"
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda"
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
    from qwen_omni_utils import process_mm_info
    from peft import LoraConfig, get_peft_model

    proc = Qwen2_5OmniProcessor.from_pretrained(args.model)
    tok = proc.tokenizer
    a_id = tok(A_TOK, add_special_tokens=False)["input_ids"][0]
    b_id = tok(B_TOK, add_special_tokens=False)["input_ids"][0]

    if args.data_csv:
        df = pd.read_csv(args.data_csv).dropna(subset=["a1", "a2", "preference"]).reset_index(drop=True)
    else:
        use = ["v1", "v2"] if args.which == "both" else [args.which]
        df = pd.concat([pd.read_csv(Path(args.data_dir) / FILES[k]) for k in use],
                       ignore_index=True).dropna(subset=["a1", "a2", "preference"]).reset_index(drop=True)
    # keep only samples whose video exists
    df = df[df["name"].apply(lambda n: os.path.exists(os.path.join(args.video_dir, str(n) + ".mp4")))].reset_index(drop=True)
    print(f"[{args.exp}] usable samples (video present)={len(df)}", flush=True)

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model = model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    kf = KFold(args.nfold, shuffle=True, random_state=42)
    tr, te = list(kf.split(np.arange(len(df))))[args.fold]

    def make_example(i, swap):
        r = df.iloc[i]
        vp, ap_ = media_paths(str(r["name"]), args.video_dir, args.audio_dir)
        conv = build_conv(vp, ap_, str(r["a1"]), str(r["a2"]), swap, args.use_audio_in_video)
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conv, use_audio_in_video=bool(args.use_audio_in_video))
        inp = proc(text=text, audio=audios, images=images, videos=videos, return_tensors="pt",
                   padding=True, use_audio_in_video=bool(args.use_audio_in_video))
        # target letter: A preferred?  swap flips which underlying desc is A
        pref = r["preference"]
        if swap:
            target = A_TOK if pref == "a2" else B_TOK
        else:
            target = A_TOK if pref == "a1" else B_TOK
        return inp, target

    # ---- training (generative LM loss on the answer letter) ----
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    train_idx = [(i, sw) for i in tr if df.iloc[i]["preference"] != "same" for sw in (False, True)]
    random.shuffle(train_idx)
    if args.zero_shot:
        model.eval()
        sh = np.arange(len(df))[args.shard::args.nshard]
        rows = []
        for cnt, i in enumerate(sh):
            gt = df.iloc[i]["preference"]
            if gt == "same":
                rows.append((int(i), "a1", gt, 0.5)); continue
            sa1 = 0.0
            for sw in (False, True):
                try:
                    inp, _ = make_example(i, sw); inp = inp.to(device)
                    lg = model(**inp).logits[:, -1, :]
                    pA = torch.softmax(lg[:, [a_id, b_id]], -1)[0, 0].item()
                    sa1 += pA if not sw else (1 - pA)
                except Exception as e:
                    print(f"  skip {i}: {str(e)[:50]}", flush=True)
            p = sa1 / 2.0
            rows.append((int(i), "a1" if p >= 0.5 else "a2", gt, float(p)))
            if (cnt + 1) % 20 == 0:
                print(f"  shard{args.shard} {cnt+1}/{len(sh)}", flush=True)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        indices = np.array([r[0] for r in rows])
        np.savez(
            output_dir / f"{args.exp}_s{args.shard}.npz",
            idx=indices,
            name=np.array([str(df.iloc[i]["name"]) for i in indices], dtype=object),
            pred=np.array([r[1] for r in rows], dtype=object),
            gt=np.array([r[2] for r in rows], dtype=object),
            p_a1=np.array([r[3] for r in rows]),
        )
        print(f"[{args.exp}] shard{args.shard} DONE n={len(rows)}", flush=True)
        return
    best = -1; best_proba1 = {}
    for ep in range(args.epochs):
        model.train(); opt.zero_grad(); running = 0.0
        for step, (i, sw) in enumerate(train_idx):
            if args.epochs_max_steps and step >= args.epochs_max_steps:
                break
            try:
                inp, target = make_example(i, sw)
            except Exception as e:
                print(f"    skip ex {i}: {type(e).__name__} {str(e)[:60]}", flush=True); continue
            inp = inp.to(device)
            tgt_id = a_id if target == A_TOK else b_id
            out = model(**inp)
            logits = out.logits[:, -1, :]  # next-token after prompt
            loss = nn.functional.cross_entropy(logits, torch.tensor([tgt_id], device=device)) / args.accum
            loss.backward(); running += loss.item() * args.accum
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
            if (step + 1) % 100 == 0:
                print(f"  ep{ep} step{step+1}/{len(train_idx)} loss={running/(step+1):.3f}", flush=True)
        waf, acc, proba1 = evaluate(model, df, te, proc, a_id, b_id, args, device, make_example)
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
def evaluate(model, df, te, proc, a_id, b_id, args, device, make_example):
    model.eval(); pred = np.array(["a1"] * len(df), dtype=object); proba1 = {}
    for i in te:
        if df.iloc[i]["preference"] == "same":
            continue
        score_a1 = 0.0
        for sw in (False, True):
            try:
                inp, _ = make_example(i, sw)
            except Exception:
                continue
            inp = inp.to(device)
            logits = model(**inp).logits[:, -1, :]
            pA = torch.softmax(logits[:, [a_id, b_id]], -1)[0, 0].item()  # P(answer=A)
            score_a1 += pA if not sw else (1 - pA)  # swap: A==d2 so P(d1)=1-pA
        pred[i] = "a1" if score_a1 >= 1.0 else "a2"
        proba1[int(i)] = float(score_a1 / 2.0)
    waf, acc = official_metric(df["preference"].values[te], pred[te])
    return waf, acc, proba1


if __name__ == "__main__":
    main()
