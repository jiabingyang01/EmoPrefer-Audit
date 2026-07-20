"""Multimodal ODIN-style reward audit for MER-Prefer.

Each candidate is scored from the actual video, its audio, and one candidate
description.  A shared Qwen2.5-Omni LoRA trunk feeds three scalar heads:

    r(v, a, d) = r_C(v, a, d) + r_L(v, a, d) + r_G(v, a, d)

The Bradley--Terry loss trains the summed reward.  The ODIN-inspired terms make
r_C insensitive to description length and the train-fold generator prior while
r_L and r_G absorb those signals.  Evaluation uses r_C only.

The split and result format match the other release scripts: five shuffled
KFold splits with random_state=42 and one probability file per fold.

Example (one fold):

    CUDA_VISIBLE_DEVICES=0 python scripts/train_omni_odin.py --fold 0 \
      --video_dir data/video --use_audio_in_video
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "outputs"
DATA_FILES = {
    "v1": "preference_emoprefer_with_modelnames.csv",
    "v2": "preference_emopreferv2_with_modelnames.csv",
}
DEFAULT_MODEL = os.environ.get("QWEN_OMNI_MODEL", "Qwen/Qwen2.5-Omni-7B")
DEFAULT_VIDEO_DIR = os.environ.get("MER_VIDEO_DIR", "")
DEFAULT_AUDIO_DIR = os.environ.get("MER_AUDIO_DIR", "")

PROMPT = (
    "The video and its audio are followed by one candidate emotion description. "
    "Assess how faithfully the description reflects the visible and audible "
    "emotional evidence in this clip.\n\nCandidate description:\n{description}\n\n"
    "Return an internal quality assessment for this description."
)
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating "
    "text and speech."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--which", choices=("v1", "v2"), default="v2")
    parser.add_argument("--data_csv", default="", help="override dataset CSV")
    parser.add_argument("--data_dir", default=str(DATASET_DIR))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="local path or HF model ID")
    parser.add_argument("--video_dir", default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--audio_dir", default=DEFAULT_AUDIO_DIR)
    parser.add_argument(
        "--use_audio_in_video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="decode the audio track from each mp4; otherwise use --audio_dir",
    )
    parser.add_argument("--video_ext", default=".mp4")
    parser.add_argument("--audio_ext", default=".wav")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--nfold", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--bs", type=int, default=2, help="preference pairs per microbatch")
    parser.add_argument("--eval_bs", type=int, default=2)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--lam", type=float, default=1.0, help="decorrelation weight")
    parser.add_argument("--lam_o", type=float, default=1.0, help="head orthogonality weight")
    parser.add_argument(
        "--objective",
        choices=("odin", "single_head"),
        default="odin",
        help="ODIN decomposition or a direct single-head Bradley--Terry control",
    )
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--max_frames", type=int, default=12)
    parser.add_argument("--video_fps", type=float, default=1.0)
    parser.add_argument("--max_pixels", type=int, default=200704)
    parser.add_argument("--max_desc_chars", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp", default="")
    parser.add_argument("--max_train_pairs", type=int, default=0, help="smoke-test cap")
    parser.add_argument("--max_eval_pairs", type=int, default=0, help="smoke-test cap")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="validate paths, media coverage, and folds without loading the model",
    )
    args = parser.parse_args()
    if not 0 <= args.fold < args.nfold:
        parser.error("--fold must be in [0, nfold)")
    if args.bs < 2:
        parser.error("--bs must be at least 2 so the correlation loss is defined")
    if args.accum < 1:
        parser.error("--accum must be positive")
    if not args.use_audio_in_video and not args.audio_dir:
        parser.error("--audio_dir is required with --no-use_audio_in_video")
    args.exp = args.exp or f"odin_omni_{args.which}_f{args.fold}"
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def chunked(values: list[int], size: int) -> Iterable[list[int]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def resolve_media(directory: str, name: str, extension: str) -> str:
    path = Path(directory) / name
    if path.is_file():
        return str(path)
    if extension and not name.endswith(extension):
        path = Path(directory) / f"{name}{extension}"
    return str(path)


def pearson(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left.float() - left.float().mean()
    right = right.float() - right.float().mean()
    return (left * right).sum() / (left.norm() * right.norm() + 1e-6)


def official_metric(gt: list[str], p_a1: list[float]) -> tuple[float, float]:
    keep = [i for i, label in enumerate(gt) if label != "same"]
    gold = np.array([0 if gt[i] == "a1" else 1 for i in keep])
    pred = np.array([0 if p_a1[i] > 0.5 else 1 for i in keep])
    waf = f1_score(gold, pred, average="weighted") * 100
    acc = accuracy_score(gold, pred) * 100
    return float(waf), float(acc)


class RewardModel(nn.Module):
    def __init__(
        self, trunk: nn.Module, hidden_size: int, use_audio_in_video: bool
    ):
        super().__init__()
        self.trunk = trunk
        self.use_audio_in_video = use_audio_in_video
        self.c = nn.Linear(hidden_size, 1, dtype=torch.float32)
        self.l = nn.Linear(hidden_size, 1, dtype=torch.float32)
        self.g = nn.Linear(hidden_size, 1, dtype=torch.float32)

    def forward(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        # The LM head is replaced by Identity before PEFT wrapping, so ``logits``
        # is the final text hidden state.  This avoids materializing vocabulary
        # logits or retaining every layer's hidden state.
        output = self.trunk(
            **inputs,
            use_audio_in_video=self.use_audio_in_video,
            use_cache=False,
            return_dict=True,
        )
        hidden = output.logits
        last = inputs["attention_mask"].sum(dim=1) - 1
        pooled = hidden[
            torch.arange(hidden.shape[0], device=hidden.device), last
        ].float()
        return (
            self.c(pooled).squeeze(-1),
            self.l(pooled).squeeze(-1),
            self.g(pooled).squeeze(-1),
        )


def load_dataframe(args: argparse.Namespace) -> pd.DataFrame:
    csv_path = (
        Path(args.data_csv)
        if args.data_csv
        else Path(args.data_dir) / DATA_FILES[args.which]
    )
    if not csv_path.is_file():
        raise FileNotFoundError(f"dataset CSV not found: {csv_path}")
    df = pd.read_csv(csv_path).dropna(
        subset=["name", "model1", "a1", "model2", "a2", "preference"]
    )
    df = df.reset_index(drop=True)
    invalid = sorted(set(df["preference"]) - {"a1", "a2", "same"})
    if invalid:
        raise ValueError(f"unknown preference labels: {invalid}")
    return df


def fold_indices(df: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    splitter = KFold(args.nfold, shuffle=True, random_state=42)
    return list(splitter.split(np.arange(len(df))))[args.fold]


def generator_priors(df: pd.DataFrame, train_indices: np.ndarray) -> dict[str, float]:
    counts: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    for index in train_indices:
        row = df.iloc[index]
        if row.preference == "same":
            continue
        winner = str(row.model1 if row.preference == "a1" else row.model2)
        loser = str(row.model2 if row.preference == "a1" else row.model1)
        counts[winner][0] += 1
        counts[winner][1] += 1
        counts[loser][1] += 1
    return {name: wins / total for name, (wins, total) in counts.items()}


def preflight(
    df: pd.DataFrame,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    args: argparse.Namespace,
) -> None:
    if not args.video_dir:
        raise ValueError("video directory is empty; pass --video_dir or set MER_VIDEO_DIR")
    if not Path(args.video_dir).is_dir():
        raise FileNotFoundError(f"video directory not found: {args.video_dir}")
    if not args.use_audio_in_video and not Path(args.audio_dir).is_dir():
        raise FileNotFoundError(f"audio directory not found: {args.audio_dir}")
    if os.path.isabs(args.model) and not Path(args.model).is_dir():
        raise FileNotFoundError(f"local model directory not found: {args.model}")

    missing_video: list[str] = []
    missing_audio: list[str] = []
    for name in df["name"].astype(str):
        video = resolve_media(args.video_dir, name, args.video_ext)
        if not Path(video).is_file():
            missing_video.append(video)
        if not args.use_audio_in_video:
            audio = resolve_media(args.audio_dir, name, args.audio_ext)
            if not Path(audio).is_file():
                missing_audio.append(audio)
    if missing_video:
        examples = "\n  ".join(missing_video[:5])
        raise FileNotFoundError(
            f"missing videos for {len(missing_video)}/{len(df)} samples; examples:\n  {examples}"
        )
    if missing_audio:
        examples = "\n  ".join(missing_audio[:5])
        raise FileNotFoundError(
            f"missing audios for {len(missing_audio)}/{len(df)} samples; examples:\n  {examples}"
        )
    train_non_tie = sum(df.iloc[i].preference != "same" for i in train_indices)
    print(
        f"[{args.exp}] preflight OK | data={len(df)} | train={len(train_indices)} "
        f"(non-tie={train_non_tie}) | test={len(test_indices)} | "
        f"audio={'in-video' if args.use_audio_in_video else args.audio_dir}",
        flush=True,
    )


class MultimodalBatcher:
    def __init__(self, processor, process_mm_info, df: pd.DataFrame, args: argparse.Namespace):
        self.processor = processor
        self.process_mm_info = process_mm_info
        self.df = df
        self.args = args
        self.processor.tokenizer.padding_side = "right"
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

    def _conversation(self, index: int, side: int) -> list[dict]:
        row = self.df.iloc[index]
        name = str(row["name"])
        video = resolve_media(self.args.video_dir, name, self.args.video_ext)
        content: list[dict] = [
            {
                "type": "video",
                "video": video,
                "fps": self.args.video_fps,
                "max_pixels": self.args.max_pixels,
                "max_frames": self.args.max_frames,
            }
        ]
        if not self.args.use_audio_in_video:
            content.append(
                {
                    "type": "audio",
                    "audio": resolve_media(
                        self.args.audio_dir, name, self.args.audio_ext
                    ),
                }
            )
        description = str(row["a1" if side == 1 else "a2"])[
            : self.args.max_desc_chars
        ]
        content.append(
            {"type": "text", "text": PROMPT.format(description=description)}
        )
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]

    @staticmethod
    def _decode_video_audio(path: str, sample_rate: int = 16_000) -> np.ndarray:
        """Decode an MP4 audio track without requiring an ffmpeg executable."""
        import av

        chunks: list[np.ndarray] = []
        with av.open(path) as container:
            streams = [stream for stream in container.streams if stream.type == "audio"]
            if not streams:
                raise ValueError(f"video has no audio track: {path}")
            stream = streams[0]
            resampler = av.AudioResampler(
                format="fltp", layout="mono", rate=sample_rate
            )
            for frame in container.decode(stream):
                for output in resampler.resample(frame):
                    chunks.append(output.to_ndarray().reshape(-1).astype(np.float32))
            for output in resampler.resample(None):
                chunks.append(output.to_ndarray().reshape(-1).astype(np.float32))
        if not chunks:
            raise ValueError(f"decoded an empty audio track: {path}")
        return np.concatenate(chunks)

    def pair_inputs(self, indices: list[int]) -> dict[str, torch.Tensor]:
        conversations: list[list[dict]] = []
        audios: list[np.ndarray] = []
        images: list = []
        videos: list = []

        # Decode each clip once, then reuse the decoded media for its two
        # descriptions.  The processor still creates two independent sequences.
        for index in indices:
            conv1 = self._conversation(index, 1)
            conv2 = self._conversation(index, 2)
            conversations.extend([conv1, conv2])
            # qwen_omni_utils delegates MP4 audio to an external ffmpeg binary.
            # PyAV is already the video backend and gives the same 16-kHz mono
            # waveform without that system dependency.  Vision is still decoded
            # by the official utility.
            row_audio, row_images, row_videos = self.process_mm_info(
                conv1, use_audio_in_video=False
            )
            if self.args.use_audio_in_video:
                video = resolve_media(
                    self.args.video_dir,
                    str(self.df.iloc[index]["name"]),
                    self.args.video_ext,
                )
                row_audio = [self._decode_video_audio(video)]
            if row_audio is not None:
                audios.extend([row_audio[0], row_audio[0]])
            if row_images is not None:
                images.extend([row_images[0], row_images[0]])
            if row_videos is not None:
                videos.extend([row_videos[0], row_videos[0]])

        texts = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False
        )
        if isinstance(texts, str):
            texts = [texts]

        batch = self.processor(
            text=texts,
            audio=audios or None,
            images=images or None,
            videos=videos or None,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=self.args.use_audio_in_video,
        )
        return dict(batch)


def to_device(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def split_sides(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return values[0::2], values[1::2]


def score_pairs(
    model: RewardModel,
    batcher: MultimodalBatcher,
    indices: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Score a loss-level microbatch despite an upstream video batching bug.

    The upstream Qwen video processor groups clips by spatial shape but omits
    temporal length from that grouping key.  A heterogeneous batch can
    therefore try to stack, for example, a four-frame and an eight-frame clip.
    Pair-wise forwards avoid the bug while retaining one joint optimization
    graph, the fps/max-frames policy, and the loss-level microbatch.  They also
    keep peak memory stable for the longest clips; a joint four-candidate batch
    can approach the full capacity of an 80-GB A100.
    """
    outputs = [
        model(to_device(batcher.pair_inputs([index]), device)) for index in indices
    ]
    return tuple(torch.cat(head_values, dim=0) for head_values in zip(*outputs))


def pair_metadata(
    df: pd.DataFrame, indices: list[int], priors: dict[str, float], device: torch.device
) -> tuple[torch.Tensor, ...]:
    length1, length2, prior1, prior2, signs = [], [], [], [], []
    for index in indices:
        row = df.iloc[index]
        length1.append(len(str(row.a1)))
        length2.append(len(str(row.a2)))
        prior1.append(priors.get(str(row.model1), 0.5))
        prior2.append(priors.get(str(row.model2), 0.5))
        signs.append(1.0 if row.preference == "a1" else -1.0)
    tensor = lambda values: torch.tensor(values, dtype=torch.float32, device=device)
    return tensor(length1), tensor(length2), tensor(prior1), tensor(prior2), tensor(signs)


@torch.no_grad()
def evaluate(
    model: RewardModel,
    batcher: MultimodalBatcher,
    df: pd.DataFrame,
    indices: list[int],
    priors: dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, dict]:
    model.eval()
    names: list[str] = []
    gt: list[str] = []
    probabilities: list[float] = []
    q_values: list[float] = []
    lengths: list[float] = []
    prior_values: list[float] = []

    for batch_no, batch_indices in enumerate(chunked(indices, args.eval_bs), start=1):
        q, _, _ = score_pairs(model, batcher, batch_indices, device)
        q1, q2 = split_sides(q)
        p_a1 = torch.sigmoid(q1 - q2).cpu().tolist()
        for local, index in enumerate(batch_indices):
            row = df.iloc[index]
            names.append(str(row["name"]))
            gt.append(str(row["preference"]))
            probabilities.append(float(p_a1[local]))
            q_values.extend([float(q1[local].cpu()), float(q2[local].cpu())])
            lengths.extend([len(str(row.a1)), len(str(row.a2))])
            prior_values.extend(
                [
                    priors.get(str(row.model1), 0.5),
                    priors.get(str(row.model2), 0.5),
                ]
            )
        if batch_no % 25 == 0:
            print(f"  eval {min(batch_no * args.eval_bs, len(indices))}/{len(indices)}", flush=True)

    waf, accuracy = official_metric(gt, probabilities)
    corr_len = float(np.corrcoef(q_values, lengths)[0, 1])
    corr_prior = float(np.corrcoef(q_values, prior_values)[0, 1])
    arrays = {
        "name": np.asarray(names, dtype=object),
        "p_a1": np.asarray(probabilities, dtype=np.float32),
        "gt": np.asarray(gt, dtype=object),
    }
    metrics = {
        "waf": waf,
        "accuracy": accuracy,
        "corr_rc_length": corr_len,
        "corr_rc_generator_prior": corr_prior,
        "n_test": len(indices),
    }
    return arrays, metrics


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    df = load_dataframe(args)
    train_indices, test_indices = fold_indices(df, args)
    preflight(df, train_indices, test_indices, args)
    if args.preflight:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen2.5-Omni training")

    from peft import LoraConfig, get_peft_model
    from qwen_omni_utils import process_mm_info
    from transformers import (
        Qwen2_5OmniProcessor,
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    device = torch.device("cuda")
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    trunk = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    hidden_size = trunk.config.get_text_config().hidden_size
    trunk.config.use_cache = False
    # The reward model consumes hidden states and never needs vocabulary logits.
    trunk.lm_head = nn.Identity()
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    trunk = get_peft_model(trunk, lora)
    trunk.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    trunk.enable_input_require_grads()
    model = RewardModel(trunk, hidden_size, args.use_audio_in_video).to(device)
    if args.objective == "single_head":
        model.l.requires_grad_(False)
        model.g.requires_grad_(False)
    model.trunk.print_trainable_parameters()

    priors = generator_priors(df, train_indices)
    train_pairs = [int(i) for i in train_indices if df.iloc[i].preference != "same"]
    eval_pairs = [int(i) for i in test_indices]
    if args.max_train_pairs:
        train_pairs = train_pairs[: args.max_train_pairs]
    if args.max_eval_pairs:
        eval_pairs = eval_pairs[: args.max_eval_pairs]
    batcher = MultimodalBatcher(processor, process_mm_info, df, args)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.lr, weight_decay=args.weight_decay
    )
    print(
        f"[{args.exp}] train non-tie pairs={len(train_pairs)} | "
        f"eval pairs={len(eval_pairs)} | generators={len(priors)}",
        flush=True,
    )

    for epoch in range(args.epochs):
        random.shuffle(train_pairs)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = defaultdict(float)
        batches = list(chunked(train_pairs, args.bs))
        for step, batch_indices in enumerate(batches, start=1):
            q, length_head, generator_head = score_pairs(
                model, batcher, batch_indices, device
            )
            q1, q2 = split_sides(q)
            l1, l2 = split_sides(length_head)
            g1, g2 = split_sides(generator_head)
            len1, len2, prior1, prior2, sign = pair_metadata(
                df, batch_indices, priors, device
            )

            if args.objective == "odin":
                reward1 = q1 + l1 + g1
                reward2 = q2 + l2 + g2
                bt = -F.logsigmoid(sign * (reward1 - reward2)).mean()
                all_q = torch.stack((q1, q2), dim=1).flatten()
                all_l = torch.stack((l1, l2), dim=1).flatten()
                all_g = torch.stack((g1, g2), dim=1).flatten()
                all_len = torch.stack((len1, len2), dim=1).flatten()
                all_prior = torch.stack((prior1, prior2), dim=1).flatten()
                dec = (
                    pearson(all_q, all_len).abs()
                    + pearson(all_q, all_prior).abs()
                    - pearson(all_l, all_len)
                    - pearson(all_g, all_prior)
                )
                orth = (
                    (model.c.weight @ model.l.weight.T).abs().mean()
                    + (model.c.weight @ model.g.weight.T).abs().mean()
                )
                loss = bt + args.lam * dec + args.lam_o * orth
            else:
                bt = -F.logsigmoid(sign * (q1 - q2)).mean()
                dec = bt.new_zeros(())
                orth = bt.new_zeros(())
                loss = bt
            (loss / args.accum).backward()
            if step % args.accum == 0 or step == len(batches):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            totals["loss"] += float(loss.detach())
            totals["bt"] += float(bt.detach())
            totals["dec"] += float(dec.detach())
            totals["orth"] += float(orth.detach())
            if step % 25 == 0 or step == len(batches):
                denom = step
                print(
                    f"  epoch {epoch + 1}/{args.epochs} batch {step}/{len(batches)} "
                    f"loss={totals['loss']/denom:.4f} bt={totals['bt']/denom:.4f} "
                    f"dec={totals['dec']/denom:.4f} orth={totals['orth']/denom:.4f}",
                    flush=True,
                )

    arrays, metrics = evaluate(
        model, batcher, df, eval_pairs, priors, args, device
    )
    results_dir = Path(args.output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"{args.exp}_probs.npz"
    diagnostic_path = results_dir / f"{args.exp}_diagnostics.json"
    np.savez(result_path, **arrays)
    with diagnostic_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment": args.exp,
                "fold": args.fold,
                "nfold": args.nfold,
                "dataset": args.which,
                "model": args.model,
                "audio_mode": "in-video" if args.use_audio_in_video else args.audio_dir,
                "n_train_non_tie": len(train_pairs),
                **metrics,
                "args": vars(args),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(
        f"[{args.exp}] DONE | WAF={metrics['waf']:.2f} | ACC={metrics['accuracy']:.2f} "
        f"| corr(r_C,length)={metrics['corr_rc_length']:.3f} "
        f"| corr(r_C,prior)={metrics['corr_rc_generator_prior']:.3f} "
        f"| saved={result_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
