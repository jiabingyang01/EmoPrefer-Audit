"""Cross-model zero-shot judge: Qwen2.5-VL-7B (and other VL backbones) on EmoPrefer-V2,
read off the A/B next-token logits, dual-order averaged, sharded across GPUs. Saves
results/<exp>_s<shard>.npz (name, p_a1, gt) -> aggregate to <exp>_f0_probs.npz for the
de-confounding slice analysis (shortcut_probes / eval_split). Tests whether the shortcut
behaviour (high Full, collapse on counter-stereotypical) generalizes beyond Qwen-Omni.
"""
import os, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs"
PROMPT = ("We provide two emotion descriptions for the given video.\n"
          "[Description A]: {A}\n[Description B]: {B}\n"
          "Based on what you actually see and hear in the video, which description is more "
          "faithful and better, and would be preferred by humans? Answer with a single letter: A or B.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_csv", default=str(DEFAULT_DATA_DIR / "preference_emopreferv2.csv"))
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--video_dir", default="data/mer2026_ext/video")
    ap.add_argument("--max_frames", type=int, default=12)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--exp", default="vl_zs")
    args = ap.parse_args()
    device = "cuda"
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    proc = AutoProcessor.from_pretrained(args.model, max_pixels=200704)
    tok = proc.tokenizer
    a_id = tok("A", add_special_tokens=False)["input_ids"][0]
    b_id = tok("B", add_special_tokens=False)["input_ids"][0]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    df = pd.read_csv(args.data_csv).dropna(
        subset=["a1", "a2", "preference"]).reset_index(drop=True)
    df = df[df["name"].apply(lambda n: os.path.exists(os.path.join(args.video_dir, str(n) + ".mp4")))].reset_index(drop=True)
    sh = np.arange(len(df))[args.shard::args.nshard]

    def score(name, A, B):
        vp = os.path.join(args.video_dir, str(name) + ".mp4")
        conv = [{"role": "user", "content": [
            {"type": "video", "video": vp, "max_pixels": 200704, "fps": 1.0, "max_frames": args.max_frames},
            {"type": "text", "text": PROMPT.format(A=str(A)[:1200], B=str(B)[:1200])}]}]
        text = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        imgs, vids, vkw = process_vision_info(conv, return_video_kwargs=True)
        inp = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt", **vkw).to(device)
        with torch.no_grad():
            lg = model(**inp).logits[:, -1, :]
        return torch.softmax(lg[:, [a_id, b_id]], -1)[0, 0].item()  # P(answer=A)

    names, p_a1s, gts = [], [], []
    for cnt, i in enumerate(sh):
        r = df.iloc[i]; name = str(r["name"]); gt = r["preference"]
        if gt == "same":
            names.append(name); p_a1s.append(0.5); gts.append(gt); continue
        try:
            pa = score(name, r["a1"], r["a2"])       # order1: A=d1 -> P(d1 pref)
            pb = score(name, r["a2"], r["a1"])       # order2: A=d2 -> P(d2 pref)
            p = 0.5 * (pa + (1 - pb))
        except Exception as e:
            print(f"  skip {name}: {str(e)[:60]}", flush=True); p = 0.5
        names.append(name); p_a1s.append(float(p)); gts.append(gt)
        if (cnt + 1) % 20 == 0:
            print(f"  shard{args.shard} {cnt+1}/{len(sh)}", flush=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / f"{args.exp}_s{args.shard}.npz",
             name=np.array(names, dtype=object), p_a1=np.array(p_a1s), gt=np.array(gts, dtype=object))
    print(f"[{args.exp} shard{args.shard}] DONE n={len(names)}", flush=True)


if __name__ == "__main__":
    main()
