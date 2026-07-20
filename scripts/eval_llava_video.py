"""Cross-FAMILY zero-shot judge: LLaVA-NeXT-Video-7B (LLaVA family, not Qwen) on
EmoPrefer-V2, A/B next-token logits, dual-order, sharded. Tests whether the shortcut
behaviour generalizes to a different model family. Saves results/<exp>_s<shard>.npz."""
import os, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, av

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs"
PROMPT = ("We provide two emotion descriptions for the given video.\n"
          "[Description A]: {A}\n[Description B]: {B}\n"
          "Based on what you see in the video, which description is more faithful and better, "
          "and would be preferred by humans? Answer with a single letter: A or B.")


def read_video(path, n=8):
    c = av.open(path)
    total = c.streams.video[0].frames or 0
    if total <= 0:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        if not frames:
            raise ValueError("no frames")
        idx = np.linspace(0, len(frames) - 1, n).astype(int)
        return np.stack([frames[i] for i in idx])
    idx = set(np.linspace(0, total - 1, n).astype(int)); out = []
    for i, f in enumerate(c.decode(video=0)):
        if i in idx:
            out.append(f.to_ndarray(format="rgb24"))
        if len(out) >= n:
            break
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_csv", default=str(DEFAULT_DATA_DIR / "preference_emopreferv2.csv"))
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--video_dir", default="data/mer2026_ext/video")
    ap.add_argument("--num_frames", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--exp", default="llava_zs")
    args = ap.parse_args()
    device = "cuda"
    from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor

    proc = LlavaNextVideoProcessor.from_pretrained(args.model)
    tok = proc.tokenizer
    a_id = tok("A", add_special_tokens=False)["input_ids"][0]
    b_id = tok("B", add_special_tokens=False)["input_ids"][0]
    model = LlavaNextVideoForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    df = pd.read_csv(args.data_csv).dropna(
        subset=["a1", "a2", "preference"]).reset_index(drop=True)
    df = df[df["name"].apply(lambda n: os.path.exists(os.path.join(args.video_dir, str(n) + ".mp4")))].reset_index(drop=True)
    sh = np.arange(len(df))[args.shard::args.nshard]

    def score(clip, A, B):
        conv = [{"role": "user", "content": [
            {"type": "video"}, {"type": "text", "text": PROMPT.format(A=str(A)[:1000], B=str(B)[:1000])}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True)
        inp = proc(text=text, videos=clip, return_tensors="pt")
        inp = {k: (v.to(device, torch.bfloat16) if v.dtype.is_floating_point else v.to(device)) for k, v in inp.items()}
        with torch.no_grad():
            lg = model(**inp).logits[:, -1, :]
        return torch.softmax(lg[:, [a_id, b_id]], -1)[0, 0].item()

    names, p_a1s, gts = [], [], []
    for cnt, i in enumerate(sh):
        r = df.iloc[i]; name = str(r["name"]); gt = r["preference"]
        if gt == "same":
            names.append(name); p_a1s.append(0.5); gts.append(gt); continue
        try:
            clip = read_video(os.path.join(args.video_dir, name + ".mp4"), args.num_frames)
            pa = score(clip, r["a1"], r["a2"]); pb = score(clip, r["a2"], r["a1"])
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
