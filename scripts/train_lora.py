"""Fine-tune the grader with LoRA so its promised gains match the real gains.

This runs on a rented NVIDIA GPU (it cannot run on the Mac). It needs PyTorch,
Hugging Face transformers and PEFT.

Run:
    python scripts/train_lora.py --train data/train.jsonl --val data/train.val.jsonl --out adapters/promise_v1

Quick rehearsal on 8 examples:
    python scripts/train_lora.py --train data/train.jsonl --val data/train.val.jsonl --out adapters/test --limit 8

Other flags: --model Qwen/Qwen3.5-9B  --rank 64  --alpha 128  --lr 1e-4  --epochs 1
             --batch-size 4  --grad-accum 4  --max-len 4096  --seed 42  --overwrite

What it does, step by step:
  1. Reads the chat examples made by scripts/build_train_data.py.
  2. Turns each example into tokens. Only the assistant's answer (the three
     suggestions with corrected gains) counts towards the loss; the system
     prompt, the essay and the scores are hidden from the loss with -100.
  3. Adds small LoRA adapters to the model's attention and MLP layers. Only
     these adapters are trained; the 9B original weights stay frozen.
  4. Trains with a plain PyTorch loop and saves the adapter plus run.json.
"""

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

# The attention and MLP projections that get a LoRA adapter.
# Qwen3.5 has two kinds of layers. 8 of its 32 layers use ordinary attention
# (q_proj, k_proj, v_proj, o_proj). The other 24 use a different mixing step whose
# parts are named in_proj_qkv, in_proj_z and out_proj. Every layer has the same
# three MLP parts. (in_proj_a and in_proj_b are left out on purpose: older versions
# of the server ignored them.)
TARGET_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj",
                "in_proj_qkv", "in_proj_z", "out_proj",
                "gate_proj", "up_proj", "down_proj"]
IGNORE = -100   # label value that the loss skips


# ---------- loading ----------

def load_model(name):
    """Load the model in bf16 on the GPU. Some checkpoints only load as image+text models."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    try:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda")
        print("Loaded the model with AutoModelForCausalLM")
    except Exception as e:   # broad on purpose: any failure means "try the other class"
        print(f"AutoModelForCausalLM failed ({type(e).__name__}: {e}); trying AutoModelForImageTextToText")
        model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda")
        print("Loaded the model with AutoModelForImageTextToText")
    return model


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------- turning examples into tokens ----------

def chat_text(tokenizer, messages, add_generation_prompt):
    """Write the messages in the model's chat format, with thinking turned off."""
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False,
                                             add_generation_prompt=add_generation_prompt)
    except TypeError:
        # Some chat templates do not know the enable_thinking argument.
        return tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=add_generation_prompt)


def encode(tokenizer, messages):
    """Token ids and labels for one example. Labels are -100 everywhere except the answer.

    The split point: everything up to and including the start of the assistant turn
    is the prompt. We get it by writing the conversation WITHOUT the answer, ending
    with the assistant header, and counting its tokens.
    """
    full = chat_text(tokenizer, messages, add_generation_prompt=False)
    prompt = chat_text(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        # The prompt should be the exact start of the full text. If not, the mask could be wrong.
        print("Warning: the prompt is not an exact start of the full example; the mask may be off by a few tokens")
    labels = [IGNORE] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


def make_batch(items, pad_id):
    """Pad every example in the batch to the longest one."""
    longest = max(len(x["input_ids"]) for x in items)
    ids, labels, mask = [], [], []
    for x in items:
        n_pad = longest - len(x["input_ids"])
        ids.append(x["input_ids"] + [pad_id] * n_pad)
        labels.append(x["labels"] + [IGNORE] * n_pad)
        mask.append([1] * len(x["input_ids"]) + [0] * n_pad)
    return {"input_ids": torch.tensor(ids).cuda(),
            "labels": torch.tensor(labels).cuda(),
            "attention_mask": torch.tensor(mask).cuda()}


def batches(examples, size):
    return [examples[i:i + size] for i in range(0, len(examples), size)]


# ---------- LoRA ----------

def lora_targets(model):
    """Full names of the layers that get an adapter.

    Only layers inside the language model: we skip anything in the vision part,
    which some checkpoints include even when we only use text.
    """
    names = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.split(".")[-1] not in TARGET_NAMES:
            continue
        if "visual" in name or "vision" in name:
            continue
        names.append(name)
    return names


# ---------- validation ----------

@torch.no_grad()
def validation_loss(model, val_examples, batch_size, pad_id):
    """Average loss per answer token over the validation set."""
    model.eval()
    total, tokens = 0.0, 0
    for group in batches(val_examples, batch_size):
        batch = make_batch(group, pad_id)
        loss = model(**batch).loss
        # The model shifts labels by one, so count the answer tokens after the first position.
        n = (batch["labels"][:, 1:] != IGNORE).sum().item()
        total += loss.item() * n
        tokens += n
    model.train()
    return total / max(tokens, 1)


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="train on only the first N examples (a rehearsal)")
    ap.add_argument("--overwrite", action="store_true", help="replace an adapter that is already saved in --out")
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "adapter_config.json").exists() and not args.overwrite:
        print(f"{out} already holds an adapter. Use --overwrite to replace it, or pick another --out.")
        sys.exit(0)
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. This script must run on an NVIDIA GPU.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 1. Tokenizer and examples.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    train_rows = read_jsonl(args.train)
    if args.limit:
        train_rows = train_rows[:args.limit]
    val_rows = read_jsonl(args.val)

    def encode_all(rows, label):
        kept, dropped = [], 0
        for row in rows:
            ex = encode(tokenizer, row["messages"])
            if len(ex["input_ids"]) > args.max_len:
                dropped += 1
            else:
                kept.append(ex)
        lengths = [len(ex["input_ids"]) for ex in kept]
        print(f"{label}: {len(kept)} examples kept, {dropped} dropped for being longer than {args.max_len} tokens"
              + (f" (longest kept: {max(lengths)} tokens)" if lengths else ""))
        return kept, dropped

    train_examples, train_dropped = encode_all(train_rows, "Train")
    val_examples, val_dropped = encode_all(val_rows, "Validation")
    if not train_examples:
        sys.exit("No training examples left.")

    # 2. Model with LoRA adapters.
    model = load_model(args.model)
    model.config.use_cache = False            # the cache is only useful when generating
    model.gradient_checkpointing_enable()     # saves memory: recompute activations instead of storing them
    model.enable_input_require_grads()        # needed for checkpointing when the base weights are frozen

    targets = lora_targets(model)
    print(f"LoRA adapters on {len(targets)} layers")
    if not targets:
        sys.exit("None of the target layer names were found in this model.")
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                      target_modules=targets, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.train()

    # 3. Optimizer and learning-rate schedule.
    #    The learning rate rises over the first 5% of steps, then falls along a cosine curve.
    steps_per_epoch = math.ceil(math.ceil(len(train_examples) / args.batch_size) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)
    print(f"{total_steps} optimizer steps ({steps_per_epoch} per epoch); "
          f"each step sees {args.batch_size * args.grad_accum} examples")

    # 4. The training loop.
    train_log, val_log = [], []
    step, recent, skipped_for_memory = 0, [], 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        order = train_examples[:]
        random.shuffle(order)   # a new order every epoch
        groups = batches(order, args.batch_size)
        for i, group in enumerate(groups, start=1):
            # If one unusually long essay does not fit in the GPU's memory, skip it
            # (and the few essays gathered for this update) instead of losing the whole run.
            out_of_memory = False
            try:
                loss = model(**make_batch(group, pad_id)).loss
                # Divide so that the summed gradients over grad_accum batches are an average.
                (loss / args.grad_accum).backward()
                recent.append(loss.item())
            except torch.cuda.OutOfMemoryError:
                out_of_memory = True
            if out_of_memory:
                loss = None
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                skipped_for_memory += 1
                print(f"batch {i}: out of GPU memory, skipped ({skipped_for_memory} so far)", flush=True)
                if skipped_for_memory > 200:
                    sys.exit("Too many batches did not fit in memory. Stopping.")
                continue

            # Take an optimizer step every grad_accum batches, and at the end of the epoch.
            if i % args.grad_accum == 0 or i == len(groups):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 20 == 0 or step == total_steps:
                    avg = sum(recent) / len(recent)
                    train_log.append({"step": step, "loss": round(avg, 4)})
                    print(f"step {step}/{total_steps}  train loss {avg:.4f}  "
                          f"lr {scheduler.get_last_lr()[0]:.2e}  ({time.time() - t0:.0f}s)", flush=True)
                    recent = []

        if val_examples:
            vl = validation_loss(model, val_examples, args.batch_size, pad_id)
            val_log.append({"epoch": epoch, "loss": round(vl, 4)})
            print(f"epoch {epoch} done  validation loss {vl:.4f}", flush=True)

    # 5. Save the adapter and a record of the run.
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    run = {
        "flags": vars(args),
        "train_examples": len(train_examples), "train_dropped": train_dropped,
        "val_examples": len(val_examples), "val_dropped": val_dropped,
        "lora_layers": len(targets), "optimizer_steps": total_steps, "batches_skipped_for_memory": skipped_for_memory,
        "train_loss": train_log, "val_loss": val_log,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"Saved the adapter and run.json to {out}")


if __name__ == "__main__":
    main()
