#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os, math, argparse, random
import torch
from datasets import load_dataset
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTTrainer, SFTConfig
from transformers import EarlyStoppingCallback
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import json
import hashlib, math
from collections import defaultdict


# ---------- CONSTANTS (your fixed paths & defaults) ----------
BASE_SAVE_DIR = "/share/pi/ema2016/users/sronaghi/proxy_tuning/sft_qwen"

MODEL_PATH = "/share/pi/ema2016/models/Qwen3-30B-A3B-Instruct-2507"

SEED = 3407
MAX_SEQ_LEN = 8196

# LoRA / Training knobs (good defaults for V100 + 4-bit)
LORA_R = 32
LORA_ALPHA = 32
LORA_DROPOUT = 0

PER_DEVICE_TRAIN_BATCH_SIZE = 2
GRAD_ACC_STEPS = 4
LR = 2e-4
NUM_EPOCHS = 5
WARMUP_STEPS = 5
MAX_STEPS = 60
EVAL_STEPS = 50
PATIENCE = 10
LOGGING_STEPS = 1
SAVE_STEPS = 50
SAVE_TOTAL_LIMIT = 2

# W&B defaults (you can override via env if you like)
WANDB_PROJECT_DEFAULT = "qwen_sft"
WANDB_ENTITY_DEFAULT  = "sronaghi-stanford-university"  
# ------------------------------------------------------------

def pct_tag(p: float) -> str:
    """0.005 -> '0p5pct', 0.01 -> '1pct', 0.1 -> '10pct'."""
    pct = p * 100
    s = f"{pct:.1f}" if pct % 1 else f"{int(pct)}"
    return s.replace(".", "p") + "pct"


def hash_subset(ds, pct):
    selected = []
    for i, ex in enumerate(ds):
        # deterministic hash (0-1 float)
        h = int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 10_000 / 10_000
        if h < pct:
            selected.append(i)
    return ds.select(selected)


def take_percent(ds, pct: float, label_col: str = "gold"):
    return hash_subset(ds, pct)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# def take_percent(ds, pct: float, seed: int):
#     n = len(ds)
#     k = max(1, math.floor(n * pct))
#     print(f"[data] Taking {k} / {n} samples ({pct*100:.3f}%)")
#     return ds.shuffle(seed=seed).select(range(k))

# def compute_f1(eval_preds):
#     logits, labels = eval_preds
#     preds = np.argmax(logits, axis=-1)
#     mask = labels != -100  # ignore masked tokens
#     preds = preds[mask]
#     labels = labels[mask]
#     return {"f1": f1_score(labels, preds, average="macro")}

def main(args):
    
    train_json = f"/share/pi/ema2016/users/sronaghi/proxy_tuning/datasets/{args.task}/train.jsonl"
    val_json   = f"/share/pi/ema2016/users/sronaghi/proxy_tuning/datasets/{args.task}/val.jsonl"
    set_seed(SEED)

    tag = pct_tag(args.dataset_percent)
    task_tag = f"{args.task}_{tag}"
    out_base = os.path.join(BASE_SAVE_DIR, task_tag)
    lora_dir = os.path.join(out_base, "lora")
    merged_dir = os.path.join(out_base, "merged_fp16")
    os.makedirs(lora_dir, exist_ok=True)
    os.makedirs(merged_dir, exist_ok=True)

    # --- W&B: set sensible defaults (can be overridden via env) ---
    os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT_DEFAULT)
    os.environ.setdefault("WANDB_ENTITY",  WANDB_ENTITY_DEFAULT)
    os.environ.setdefault("WANDB_NAME",    f"sft_qwen_{task_tag}")

    # --- Load base model + LoRA ---
    print(f"[model] Loading base model: {MODEL_PATH}")
    model, tokenizer = FastModel.from_pretrained(
        model_name=MODEL_PATH,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,
        load_in_8bit=False,
        full_finetuning=False,
    )

    model = FastModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=False,
        loftq_config=None,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="qwen3-instruct")

    # --- Datasets (your fixed paths) ---
    train_dataset = load_dataset("json", data_files=train_json, split="train")
    val_dataset   = load_dataset("json", data_files=val_json,   split="train")
    

    train_dataset = take_percent(train_dataset, args.dataset_percent)
    val_dataset   = take_percent(val_dataset,   args.dataset_percent)

    train_dataset_size = len(train_dataset)
    steps_per_epoch = max(1, train_dataset_size // 8)
    EVAL_STEPS = max(1, steps_per_epoch // 4)
    PATIENCE = max(1, steps_per_epoch // 3)
    SAVE_STEPS = EVAL_STEPS

#     def formatting_prompts_func(examples):
#         texts = []
#         for i in range(len(examples["prompt"])):
#             conversation = [
#                 {"role": "user",      "content": examples["prompt"][i]},
#                 {"role": "assistant", "content": examples["gold"][i]},
#             ]
#             text = tokenizer.apply_chat_template(
#                 conversation,
#                 tokenize=False,
#                 add_generation_prompt=False,
#             )
#             texts.append(text)
#         return {"text": texts}


    def formatting_prompts_func(examples):
        def to_assistant_text(gold):
            return json.dumps({"labels": gold}, ensure_ascii=False)
            # # Accept str, list[str], dict, etc. Always return a string.
            # if isinstance(gold, list):
            #     # Prefer a stable JSON shape for multilabels
            #     return json.dumps({"labels": gold}, ensure_ascii=False)
            # if isinstance(gold, dict):
            #     return json.dumps(gold, ensure_ascii=False)
            # if gold is None:
            #     return ""
            # return str(gold)

        texts = []
        prompts = examples["prompt"]
        golds   = examples["gold"]
        for i in range(len(prompts)):
            user_text = prompts[i] if isinstance(prompts[i], str) else str(prompts[i])
            asst_text = to_assistant_text(golds[i])

            conversation = [
                {"role": "user",      "content": user_text},
                {"role": "assistant", "content": asst_text},
            ]
            text = tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(text)
            if i == 0:
                print("text: ", text)
        return {"text": texts}

    train_dataset = train_dataset.map(formatting_prompts_func, batched=True,
                                      remove_columns=train_dataset.column_names)
    val_dataset   = val_dataset.map(formatting_prompts_func,   batched=True,
                                      remove_columns=val_dataset.column_names)

    # --- Trainer config ---
    sft_args = SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACC_STEPS,
        warmup_ratio=0.03,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LR,
        logging_steps=LOGGING_STEPS,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=SEED,
        report_to=["wandb"],            # always log to wandb by default
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        output_dir=out_base,   
    )


    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=sft_args,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=PATIENCE,
            early_stopping_threshold=0.0,
        )],
    )

    # Train only on responses (mask instructions)
    # trainer = train_on_responses_only(
    #     trainer,
    #     instruction_part="[INST]",
    #     response_part="[/INST]",
    # )

    # Quick peek
    ex = trainer.train_dataset[0]
    print("[peek] inputs:\n", tokenizer.decode(ex["input_ids"]))
    # print("[peek] labels (masked):\n", tokenizer.decode(
    #     [tokenizer.pad_token_id if x == -100 else x for x in ex["labels"]]
    # ).replace(tokenizer.pad_token, " "))

    # --- Train ---
    print(f"[train] Starting training for percent {args.dataset_percent} ({task_tag})")
    trainer_stats = trainer.train()
    print("[train] Done. Stats:", trainer_stats)
    
    # --- Save LoRA adapter + tokenizer ---
    print(f"[save] LoRA adapter -> {lora_dir}")
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)

    # --- Always save merged FP16 full model ---
    print(f"[save] Merged FP16 -> {merged_dir}")
    try:
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
    except RuntimeError as e:
        print("[warn] Merged FP16 save failed (likely OOM). You still have LoRA weights.")
        print("       Error:", str(e))

    print("[done] Artifacts saved under:", out_base)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        choices=["mednli", "mtsample_specialty", "falls_prediction", "clip"],
        type=str,
    )
    parser.add_argument(
        "--dataset_percent",
        type=float,
    )
    args = parser.parse_args()
    main(args)

