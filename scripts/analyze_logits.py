import os
import torch
import pandas as pd
from transformers import AutoTokenizer

# CSV_PATH = "/share/pi/ema2016/users/sronaghi/proxy_tuning/results/medhelm/proxy_tuning_qwen330b_mellama13bchat_llama13bbase_10_logprobs_20_20251201_072401/proxy_tuning_qwen330b_mellama13bchat_llama13bbase_10_logprobs_20_20251201_072401.csv"  # your csv
CSV_PATH = "/share/pi/ema2016/users/sronaghi/proxy_tuning/results/medhelm/proxy_tuning_qwen330b_mellama13bchat_llama13bbase_10_logprobs_20_20251201_072707/proxy_tuning_qwen330b_mellama13bchat_llama13bbase_10_logprobs_20_20251201_072707.csv"
BASE_MODEL_PATH = "/share/pi/ema2016/models/Qwen3-30B-A3B-Instruct-2507"  # qwen base

df = pd.read_csv(CSV_PATH)

# tokenizer used for the base model
tok = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True)

rows = []

for _, row in df.iterrows():
    logits_path = row["logits_path"]          # absolute paths in your screenshot
    req_id      = row["request_id"]
    prompt      = row["prompt"]
    output      = row["output"]

    if not isinstance(logits_path, str) or not os.path.exists(logits_path):
        print(f"[WARN] Missing logits file for {req_id}: {logits_path}")
        continue

    d = torch.load(logits_path, map_location="cpu")

    token_ids    = d["token_ids"]
    base_tok_ids = d["base_tok_ids"]
    base_lp      = d["base_lp"]
    dexpert_lp   = d["dexpert_lp"]
    argdiff      = d["argdiff"]

    T = len(token_ids)

    # decode full CAPT sequence once (for human-readable context)
    capt_tokens = tok.convert_ids_to_tokens(token_ids.tolist())
    capt_text   = tok.decode(token_ids.tolist(), skip_special_tokens=True)

    for t in range(T):
        changed = bool(argdiff[t].item())
        chosen_id = int(token_ids[t].item())
        base_id   = int(base_tok_ids[t].item())

        chosen_tok = tok.convert_ids_to_tokens(chosen_id)
        base_tok   = tok.convert_ids_to_tokens(base_id)

        base_lp_t    = float(base_lp[t].item())
        dexpert_lp_t = float(dexpert_lp[t].item())
        delta_lp     = dexpert_lp_t - base_lp_t

        rows.append(
            {
                "request_id": req_id,
                "step": t,
                "changed": changed,
                "chosen_token_id": chosen_id,
                "base_token_id": base_id,
                "chosen_token_str": chosen_tok,
                "base_token_str": base_tok,
                "base_lp": base_lp_t,
                "dexpert_lp": dexpert_lp_t,
                "delta_lp": delta_lp,
                "prompt": prompt,
                "output": output,
                "capt_decoded_so_far": tok.decode(token_ids[: t + 1].tolist(), skip_special_tokens=True),
            }
        )

changes_df = pd.DataFrame(rows)
changes_df.to_csv("/share/pi/ema2016/users/sronaghi/capt_token_changes_mtsp_12_6.csv", index=False)
print("Saved per-token CAPT analysis to capt_token_changes.csv")

# Fraction of tokens changed
overall_change_rate = changes_df["changed"].mean()
print(f"Fraction of tokens changed by CAPT: {overall_change_rate:.3f}")

# Change rate by request
by_req = (
    changes_df.groupby("request_id")["changed"]
    .mean()
    .reset_index()
    .rename(columns={"changed": "change_rate"})
)
print(by_req.sort_values("change_rate", ascending=False).head())

# Distribution of log-prob deltas on changed vs unchanged tokens
print("Δlog p (changed)  :", changes_df.loc[changes_df.changed, "delta_lp"].describe())
print("Δlog p (unchanged):", changes_df.loc[~changes_df.changed, "delta_lp"].describe())

step_change_rates = (
    changes_df.groupby("step")["changed"]
    .mean()
    .reset_index()
    .rename(columns={"changed": "change_rate"})
)

print(step_change_rates.head(40))

changed_df = changes_df[changes_df["changed"] == True].copy()


from transformers import AutoTokenizer

# Load tokenizer used for the base model
tok = AutoTokenizer.from_pretrained(
    "/share/pi/ema2016/models/Qwen3-30B-A3B-Instruct-2507",
    use_fast=True
)

def decode_token(tok_id):
    return tok.convert_ids_to_tokens([tok_id])[0]

changed_df["capt_token"] = changed_df["chosen_token_id"].apply(decode_token)
changed_df["base_token"] = changed_df["base_token_id"].apply(decode_token)



changed_df.to_csv("/share/pi/ema2016/users/sronaghi/capt_changed_tokens_only_mtsp_12_6.csv", index=False)
