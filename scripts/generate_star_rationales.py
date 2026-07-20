"""Generate rejection-sampled STaR rationales for the CoT judge.

For both candidate orders, Qwen2.5-Omni generates a short rationale followed
by ``Answer: A`` or ``Answer: B``.  A sample is retained only when its parsed
answer matches the human label.  The resulting JSONL is consumed by
``train_omni_cot.py`` and must be generated from the corresponding train fold.
"""
import os, argparse, json, random, re
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import KFold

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


def build_conv(video, d1, d2, swap, max_frames):
    A, B = (d2, d1) if swap else (d1, d2)
    content = [{"type": "video", "video": video, "fps": 1.0, "max_pixels": 200704,
                "max_frames": max_frames},
               {"type": "text", "text": PROMPT_COT.format(A=str(A)[:1200], B=str(B)[:1200])}]
    return [{"role": "user", "content": content}]


def parse_answer(text):
    m = re.findall(r"Answer:\s*([AB])", text, re.IGNORECASE)
    if m:
        return m[-1].upper()
    # fallback: last standalone A/B
    m = re.findall(r"\b([AB])\b", text)
    return m[-1].upper() if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="v2", choices=["v1", "v2", "both"])
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--use_audio_in_video", type=int, default=1)
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--fold", type=int, default=0, help="generate only from this fold's train split")
    ap.add_argument("--max_frames", type=int, default=16)
    ap.add_argument("--k", type=int, default=4, help="samples drawn for each candidate order")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max_new", type=int, default=160)
    ap.add_argument("--lora", default="", help="optional LoRA adapter used for generation")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--all", type=int, default=0, help="generate from all non-tie pairs instead of one train fold")
    ap.add_argument("--out", default="")
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--model", default=OMNI_MODEL, help="Hugging Face model ID or local path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda"
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
    from qwen_omni_utils import process_mm_info

    proc = Qwen2_5OmniProcessor.from_pretrained(args.model)
    use = ["v1", "v2"] if args.which == "both" else [args.which]
    df = pd.concat([pd.read_csv(Path(args.data_dir) / FILES[k]) for k in use],
                   ignore_index=True).dropna(subset=["a1", "a2", "preference"]).reset_index(drop=True)
    df = df[df["name"].apply(lambda n: os.path.exists(os.path.join(args.video_dir, str(n) + ".mp4")))].reset_index(drop=True)
    kf = KFold(args.nfold, shuffle=True, random_state=42)
    if args.all:
        tr = [i for i in range(len(df)) if df.iloc[i]["preference"] != "same"]
    else:
        tr, _ = list(kf.split(np.arange(len(df))))[args.fold]
        tr = [i for i in tr if df.iloc[i]["preference"] != "same"]
    tr = tr[args.shard::args.nshard]

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    if args.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora)
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else output_dir / f"cot_{args.which}_f{args.fold}_s{args.shard}.jsonl"
    kept = 0; total = 0
    with open(out, "w") as fo:
        for cnt, i in enumerate(tr):
            r = df.iloc[i]; name = str(r["name"]); pref = r["preference"]
            vp = os.path.join(args.video_dir, name + ".mp4")
            for sw in (False, True):
                gold = ("A" if pref == "a2" else "B") if sw else ("A" if pref == "a1" else "B")
                conv = build_conv(vp, str(r["a1"]), str(r["a2"]), sw, args.max_frames)
                text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
                audios, images, videos = process_mm_info(conv, use_audio_in_video=bool(args.use_audio_in_video))
                try:
                    inp = proc(text=text, audio=audios, images=images, videos=videos,
                               return_tensors="pt", padding=True,
                               use_audio_in_video=bool(args.use_audio_in_video)).to(device)
                    with torch.no_grad():
                        gen = model.generate(**inp, max_new_tokens=args.max_new, do_sample=True,
                                             temperature=args.temp, num_return_sequences=args.k,
                                             top_p=0.9)
                    plen = inp["input_ids"].shape[1]
                    for g in gen:
                        total += 1
                        rdec = proc.tokenizer.decode(g[plen:], skip_special_tokens=True).strip()
                        ans = parse_answer(rdec)
                        if ans == gold:  # Rejection sampling retains correct answers only.
                            kept += 1
                            rationale = re.split(r"Answer:", rdec, flags=re.IGNORECASE)[0].strip()
                            fo.write(json.dumps({"name": name, "swap": sw, "gold": gold,
                                                 "rationale": rationale, "answer": gold}) + "\n")
                            break  # One accepted rationale per candidate order is sufficient.
                except Exception as e:
                    print(f"  skip {name} sw={sw}: {str(e)[:60]}", flush=True)
            if (cnt + 1) % 20 == 0:
                print(f"  shard{args.shard} {cnt+1}/{len(tr)} kept={kept}/{total}", flush=True)
    print(f"[gen_rationales {args.which} f{args.fold} s{args.shard}] DONE kept={kept}/{total} -> {out}", flush=True)


if __name__ == "__main__":
    main()
