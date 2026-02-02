# import token csv wih these headers -- 
# request_id,step,changed,chosen_token_id,base_token_id,chosen_token_str,base_token_str,base_lp,dexpert_lp,delta_lp,prompt,output,capt_decoded_so_far

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns
from transformers import AutoTokenizer
import matplotlib.patches as mpatches

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

token_csv_path = "token_changes.csv"
token_csv_df = pd.read_csv(token_csv_path)

# return top 25% most frequent tokens, frequency, mean delta LP, and STD. 
# for the sake of simplicity, we decode tokens and strip them so 
# we can analyze semantic meaning; this means that multiple token ids can map
# to the same token. 

df = token_csv_df.copy()


def decode_and_strip(tid):
    s = tokenizer.decode([int(tid)], skip_special_tokens=False)
    s = s.strip()
    return s

df = df[df["chosen_token_id"].notna()].copy()
df["decoded_token"] = df["chosen_token_id"].apply(decode_and_strip)
# drop empty tokens
df = df[df["decoded_token"] != ""]

summary = (
    df.groupby("decoded_token", as_index=False)
      .agg(
          frequency=("decoded_token", "size"),
          mean_delta_lp=("delta_lp", "mean"),
          std_delta_lp=("delta_lp", "std"),
      )
)

summary["std_delta_lp"] = summary["std_delta_lp"].fillna(0.0)

# top 25% most frequent
cutoff = summary["frequency"].quantile(0.75)
top25 = summary[summary["frequency"] >= cutoff].copy()

# order by mean delta LP
top25 = top25.sort_values(["mean_delta_lp", "frequency"], ascending=[False, False]).reset_index(drop=True)

# print(top25)
# we manually analyzed tokens to come up with token categories


# csv file of category, token 
token_categories_csv = "token_categories.csv"
token_categories_df = cat_df = pd.read_csv(token_categories_csv)
# dict of category and category examples 
category_examples = {
    "Clinical Decision Action Headers": ["Perform", "Monitor"],
    "Clinical Reporting Verbs": ["underwent", "reported"],
    "Temporal Anchors": ["early", "during"],
    "Clinical Planning Headers": ["Refer", "Schedule"],
    "Clinical Assessment Terms": ["indicated", "findings"],
    "Condition State Descriptors": ["acute", "severe"],
    "Clinical Hedging / Uncertainty": ["likely", "possible"],
    "Clinical Course Descriptors": ["recurrent", "stability"],
    "Anatomy": ["bone", "pelvic"],
    "Symptoms": ["symptoms", "sensation"],
    "Diagnostics": ["MRI", "CT"],
    "Risks/Complications": ["complications", "risks"],
    "Surgical terms": ["Surgical", "anesthesia"],
    "Physiological Progress": ["healing", "swelling"],
    "Follow-up Care": ["Avoid", "instructions"],
    "Diagnoses": ["pneumonia", "carcinoma"],
    "Medical Roots": ["neph", "throm"],
    "Time Units": ["days", "hours"],
    "Treatment Terms": ["antibiotics", "course"],
    "Time Demographic Modifiers": ["-year", "-old"],
    "Clinical Acronyms": ["GI", "VT"],
    "Reproductive and Gynecologic Terms": ["uterus", "ovarian"],
    "Gender Terms": ["female", "men"],
    "Formatting Tokens": ["(", "\\n"],
    "General Morphemes": ["ing", "ization"],
    "Musculoskeletal Function": ["joint", "tear"],
    "Medical Suffixes": ["ascular", "esthesia"]
}

EXCLUDE_CATEGORIES = {
    "Temporal Anchors",
    "Risks/Complications",
    "Follow-up Care",
    "Time Units",
    "Gender Terms",
    "Musculoskeletal Function",
    "Treatment Terms", 
    "Symptoms",
    "Surgical Terms", 
}

# EXCLUDE_CATEGORIES = {}
# EXCLUDE_CATEGORIES = {
#     "Anatomy",
#     "Risks/Complications",
#     "Follow-up Care",
#     "Time Units",
#     "Gender Terms",
#     "Surgical Terms", 
#     "Diagnoses", 
#     "Reproductive and Gynecologic Terms", 
#     "Symptoms"
    
    
    
# }
palette = sns.color_palette("colorblind", 15)

cat_values = defaultdict(list)              # category -> [delta_lp]
cat_token_values = defaultdict(lambda: defaultdict(list))  # category -> token -> [delta_lp]


token_to_category = dict(zip(token_categories_df["Token"], token_categories_df["Category"]))

# for each row in df
for _, row in df.iterrows():
    if row["decoded_token"] in token_to_category:
        category = token_to_category[row["decoded_token"]]
        lp = row["delta_lp"]
        cat_values[category].append(lp)
        cat_token_values[category][row["decoded_token"]].append(lp)



cats_ordered = sorted(
    [c for c in cat_values.keys() if c not in EXCLUDE_CATEGORIES],
    key=lambda c: np.mean(cat_values[c])
)

# For printing tokens and categories

for category in cats_ordered:
    vals = np.array(cat_values[category])

    print(f"\nCategory: {category}")
    print(f"  Mean LP: {vals.mean():.4f}")
    print(f"  Std  LP: {vals.std(ddof=1) if len(vals) > 1 else 0.0:.4f}")
    
    token_stats = []
    for token, tvals in cat_token_values[category].items():
        tvals = np.array(tvals)
        token_stats.append((
            token,
            np.median(tvals),
            tvals.mean(),
            tvals.std(ddof=1) if len(tvals) > 1 else 0.0,
            len(tvals),
        ))

    token_stats.sort(key=lambda x: x[2])  # sort by median (or x[2] for mean)
    cat_token_mean = {
        cat: [np.mean(v) for v in tok_dict.values()]   # list of per-token means
        for cat, tok_dict in cat_token_values.items()
        if len(tok_dict) > 0
    }
    
    
    for token, med, mean, std, n in token_stats:
        print(
            f"    {token:20s} "
            f"n={n:4d} "
            f"median={med: .4f} "
            f"mean={mean: .4f} "
            f"std={std: .4f}"
        )
# Token-level–averaged (frequency-invariant) distribution
token_level_avg_data = [cat_token_mean[c] for c in cats_ordered]

# Frequency-weighted (occurrence-level) distribution
frequency_weighted_data = [cat_values[c] for c in cats_ordered]
data = token_level_avg_data

cat_gap = 1.6
K = len(cats_ordered)
base_pos = np.arange(K) * cat_gap + 1.0

fig_w = 9
fig_h = max(6, K * cat_gap * 0.45)
fig, ax = plt.subplots(figsize=(fig_w, fig_h))

# Alternating background bands
for i, y in enumerate(base_pos):
    if i % 2 == 0:
        ax.axhspan(y - cat_gap/2, y + cat_gap/2, color="#f7f7f7", zorder=0)

# Boxplot at the *spaced* y-positions
bp = ax.boxplot(
    data,
    positions=base_pos,          # <-- key fix
    widths=cat_gap * 0.55,       # <-- make boxes match your spacing
    patch_artist=True,
    showfliers=False,
    vert=False,
    boxprops=dict(facecolor=palette[0], edgecolor="black"),
    whiskerprops=dict(color="black"),
    capprops=dict(color="black"),
    medianprops=dict(color="black", linewidth=1.2),
)
for box, vals in zip(bp["boxes"], data):
    median = np.median(vals)
    if median < 0:
        box.set_facecolor(palette[0])  # negative
    else:
        box.set_facecolor(palette[1])  # positive

# Build y labels (category + examples)
ytick_labels = []
# for c in cats_ordered:
#     ex = category_examples.get(c, [])
#     if ex:
#         ytick_labels.append(f"{c}\n(e.g. {', '.join(ex)})")
#     else:
#         ytick_labels.append(c)

category_display_names = {
    "Reproductive and Gynecologic Terms": "Gynecologic Terms"
}

# Then modify the y-tick labels section:
ytick_labels = []
for c in cats_ordered:
    # Use display name if available, otherwise use original
    display_name = category_display_names.get(c, c)
    ex = category_examples.get(c, [])
    if ex:
        ytick_labels.append(f"{display_name}\n(e.g. {', '.join(ex)})")
    else:
        ytick_labels.append(display_name)

# Set y ticks ONCE, matching base_pos
ax.set_yticks(base_pos)
ax.set_yticklabels(ytick_labels)

pad = 0.1 * cat_gap
ax.set_ylim(base_pos[0] - cat_gap/2 - pad, base_pos[-1] + cat_gap/2 + pad)

# ax.set_ylabel("Category")
ax.grid(axis="x", alpha=0.2)
ax.axvline(0.0, color="gray", linewidth=0.8)
ax.set_xlabel(r"Mean $\Delta$ log-prob difference")

# Give long labels room
fig.subplots_adjust(left=0.38)   # tweak 0.32–0.5 depending on label length

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 20,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
})


legend_elements = [
    mpatches.Patch(
        facecolor=palette[1],
        edgecolor="black",
        label=r"Positive $\Delta$ log-prob (clinical influence)"
    ),
    mpatches.Patch(
        facecolor=palette[0],
        edgecolor="black",
        label=r"Negative $\Delta$ log-prob (general influence)"
    ),
]

ax.legend(
    handles=legend_elements,
    loc="upper left",
    bbox_to_anchor=(0.01, 0.99),  # inside top-left corner
    frameon=True,
    framealpha=0.95,
    fontsize=11,
    borderpad=0.4,
    handlelength=1.2,
)

plt.show()
