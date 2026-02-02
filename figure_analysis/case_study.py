import os
import re
import html
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib as mpl
import textwrap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np
from collections import defaultdict
import seaborn as sns
from transformers import AutoTokenizer

# ============================================================
# EXPECTED INPUTS (must exist)
# - token_csv_df : pandas DataFrame with columns:
#   request_id, step, prompt, chosen_token_id, base_token_id, changed, delta_lp
# - tokenizer    : HF tokenizer
# - palette      : [neg_color, pos_color]
# ============================================================

# -----------------------
# Output / Rendering Settings
# -----------------------



tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

token_csv_path = "token_changes.csv"
token_csv_df = pd.read_csv(token_csv_path)
palette = sns.color_palette("colorblind", 15)

OUT_DIR = "token_viz_all_samples"
os.makedirs(OUT_DIR, exist_ok=True)

BASE_FIGSIZE = (6,25)   # start size
FONT_SIZE = 10

MARGIN_LEFT, MARGIN_RIGHT = 0.02, 0.98
TOP_Y, BOTTOM_Y = 0.98, -0.02

DELTA_SCALE = 3.0
BBOX_PAD = 0.03

ONLY_WITH_CHANGES = True
MAX_SAMPLES = None

# optional span filter
SPAN_START_MARKER = None
SPAN_END_MARKER = None

# prompt behavior
PROMPT_FORCE_SINGLE_PARAGRAPH = True  # flatten newlines to spaces, wrap as one paragraph
PROMPT_TEXT_INSET_X = 0.02            # inside the prompt box (axes fraction)
PROMPT_TEXT_INSET_Y = 0.04

# prompt height policy
PROMPT_MAX_FRACTION = 0.33            # prompt can take at most 33% of figure height

# auto-grow if token area cuts off
AUTO_GROW_FIG_IF_CUTOFF = True
MAX_GROW_ITERS = 6
GROW_FACTOR = 1.20


# -----------------------
# Helpers
# -----------------------
def safe_filename(x):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x))


def clean_prompt_minimal(s: str) -> str:
    """Keep content; remove only transcription marker; avoid injecting newlines."""
    if not isinstance(s, str):
        return ""
    s = html.unescape(s)
    s = s.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "")
    s = re.sub(r"\s*\(Medical Transcription Sample Report\)\s*", " ", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{2,}", "\n", s)
    return s.strip()


def _mix_with_white(rgb, intensity):
    rgb = np.array(rgb)
    white = np.array([1.0, 1.0, 1.0])
    return tuple(white * (1 - intensity) + rgb * intensity)


def get_color_from_delta(delta_lp: float):
    intensity = min(abs(delta_lp) / DELTA_SCALE, 1.0)
    if abs(delta_lp) < 0.01:
        return (0.97, 0.97, 0.97)
    neg_rgb = mcolors.to_rgb(palette[0])
    pos_rgb = mcolors.to_rgb(palette[1])
    return _mix_with_white(neg_rgb, intensity) if delta_lp < 0 else _mix_with_white(pos_rgb, intensity)


def filter_tokens_by_text_span(tokens, start_marker, end_marker):
    full = []
    ends = []
    pos = 0
    for t in tokens:
        s = t["text"]
        pos += len(s)
        ends.append(pos)
        full.append(s)
    full_text = "".join(full)

    s_idx = full_text.find(start_marker)
    if s_idx == -1:
        raise ValueError(f"start_marker not found: {start_marker!r}")

    e_idx = full_text.find(end_marker, s_idx + len(start_marker))
    if e_idx == -1:
        raise ValueError(f"end_marker not found: {end_marker!r}")
    e_idx = e_idx + len(end_marker)

    start_tok = next(i for i, end in enumerate(ends) if end > s_idx)
    end_tok = next(i for i, end in enumerate(ends) if end >= e_idx)
    return tokens[start_tok:end_tok]


def wrap_single_paragraph(s: str, width: int) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return "\n".join(textwrap.wrap(s, width=width)) if s else ""


def compute_wrap_chars_for_prompt(fig, prompt_fp):
    """
    Compute wrap width based on the actual prompt BOX inner width in pixels.
    This prevents horizontal clipping.
    """
    # figure width in pixels
    fig_w_px = fig.get_figwidth() * fig.dpi

    # prompt box spans [MARGIN_LEFT, MARGIN_RIGHT] in axes fraction of the prompt axis.
    # we also inset the text by PROMPT_TEXT_INSET_X on both sides.
    inner_frac = (MARGIN_RIGHT - MARGIN_LEFT) - 2 * PROMPT_TEXT_INSET_X
    avail_px = fig_w_px * inner_frac

    # measure monospace char width in pixels
    ax_tmp = fig.add_axes([0, 0, 1, 1])
    ax_tmp.axis("off")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    tmp = ax_tmp.text(0, 0, "M" * 200, fontproperties=prompt_fp, alpha=0.0, transform=ax_tmp.transAxes)
    bb = tmp.get_window_extent(renderer=renderer)
    tmp.remove()
    ax_tmp.remove()

    char_px = bb.width / 200.0
    return max(20, int(avail_px / char_px))


def estimate_prompt_frac(prompt_wrapped, fontsize, fig_h_in):
    n_lines = prompt_wrapped.count("\n") + 1 if prompt_wrapped else 1
    line_spacing = 1.20
    line_h_in = (fontsize / 72.0) * line_spacing
    pad_in = 0.28
    prompt_h_in = n_lines * line_h_in + pad_in
    return min(prompt_h_in / fig_h_in, PROMPT_MAX_FRACTION)


# -----------------------
# Core renderer (one request_id)
# -----------------------
def render_one_request(df_all, request_id, figsize):
    req_data = (
        df_all[df_all["request_id"] == request_id]
        .sort_values("step")
        .reset_index(drop=True)
    )
    if len(req_data) == 0:
        return None, False

    prompt_text_raw = req_data.iloc[0]["prompt"]
    prompt_text = clean_prompt_minimal(prompt_text_raw)

    # tokens
    tokens_with_metadata = []
    for _, row in req_data.iterrows():
        chosen_token = tokenizer.decode([int(row["chosen_token_id"])], skip_special_tokens=False)
        info = {
            "text": chosen_token,
            "changed": bool(row["changed"]),
            "delta_lp": float(row["delta_lp"]),
        }
        if info["changed"]:
            info["base_text"] = tokenizer.decode([int(row["base_token_id"])], skip_special_tokens=False)
        tokens_with_metadata.append(info)

    if SPAN_START_MARKER is not None and SPAN_END_MARKER is not None:
        tokens_to_render = filter_tokens_by_text_span(tokens_with_metadata, SPAN_START_MARKER, SPAN_END_MARKER)
    else:
        tokens_to_render = tokens_with_metadata

    # --- Build figure and compute prompt wrapping correctly ---
    fig = plt.figure(figsize=figsize)
    prompt_fp = FontProperties(family="monospace", size=FONT_SIZE)

    wrap_chars = compute_wrap_chars_for_prompt(fig, prompt_fp)

    if PROMPT_FORCE_SINGLE_PARAGRAPH:
        prompt_wrapped = wrap_single_paragraph(prompt_text, wrap_chars)
    else:
        # preserve existing newlines but still wrap each line
        lines = []
        for para in prompt_text.split("\n"):
            para = re.sub(r"\s+", " ", para).strip()
            if para:
                lines.extend(textwrap.wrap(para, width=wrap_chars))
        prompt_wrapped = "\n".join(lines)

    # prompt height fraction based on wrapped lines
    fig_h_in = figsize[1]
    prompt_frac = estimate_prompt_frac(prompt_wrapped, FONT_SIZE, fig_h_in)

    legend_frac = 0.05
    text_frac = max(0.05, 1.0 - prompt_frac - legend_frac)

    # NO spacer row -> removes big blank gap
    gs = fig.add_gridspec(
        3, 1,
        height_ratios=[prompt_frac, text_frac, legend_frac],
        hspace=0.01
    )

    ax_prompt = fig.add_subplot(gs[0, 0])
    ax_text   = fig.add_subplot(gs[1, 0])
    ax_legend = fig.add_subplot(gs[2, 0])

    fig.subplots_adjust(left=0.06, right=0.98, top=0.985, bottom=0.06)

    ax_prompt.axis("off")
    ax_text.set_xlim(0, 1); ax_text.set_ylim(0, 1); ax_text.axis("off")
    ax_legend.set_xlim(0, 1); ax_legend.set_ylim(0, 1); ax_legend.axis("off")

    # --- prompt box ---
    prompt_box_y0, prompt_box_y1 = 0.02, 0.98
    # ax_prompt.add_patch(
    #     Rectangle(
    #         (MARGIN_LEFT, prompt_box_y0),
    #         (MARGIN_RIGHT - MARGIN_LEFT),
    #         (prompt_box_y1 - prompt_box_y0),
    #         transform=ax_prompt.transAxes,
    #         facecolor="#f5f5f5",
    #         edgecolor="#dddddd",
    #         linewidth=0.8,
    #         zorder=0
    #     )
    # )
    ax_prompt.text(
        MARGIN_LEFT,
        MARGIN_RIGHT,
        prompt_wrapped,
        fontproperties=prompt_fp,
        ha="left",
        va="top",
        transform=ax_prompt.transAxes,
        clip_on=True,
        zorder=2
    )
    
    # ax_prompt.text(
    #     0,
    #     0,
    #     prompt_wrapped,
    #     fontproperties=prompt_fp,
    #     ha="left",
    #     va="top",
    #     transform=ax_prompt.transAxes,
    #     clip_on=True,
    #     zorder=2
    # )

    # --- token renderer ---
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    fp_reg  = FontProperties(family="monospace", size=FONT_SIZE, weight="normal")
    fp_bold = FontProperties(family="monospace", size=FONT_SIZE, weight="bold")

    def text_size_axes(s: str, fontprops: FontProperties):
        if s == "":
            return 0.0, 0.0
        t = ax_text.text(0, 0, s, fontproperties=fontprops, transform=ax_text.transAxes, alpha=0.0)
        bb = t.get_window_extent(renderer=renderer)
        t.remove()
        axbb2 = ax_text.get_window_extent(renderer=renderer)
        return bb.width / axbb2.width, bb.height / axbb2.height

    _, base_h = text_size_axes("Ag", fp_reg)
    LINE_HEIGHT = base_h * 1.75

    current_x = MARGIN_LEFT
    current_y = TOP_Y
    cutoff = False

    def newline():
        nonlocal current_x, current_y, cutoff
        current_x = MARGIN_LEFT
        current_y -= LINE_HEIGHT
        if current_y < BOTTOM_Y:
            cutoff = True

    def draw_text_with_highlight(x, y, s, fontprops, bg_color, color="black", strike=False):
        if s == "":
            return 0.0

        txt = ax_text.text(
            x, y, s,
            fontproperties=fontprops,
            color=color,
            transform=ax_text.transAxes,
            zorder=3,
            va="baseline",
            clip_on=True,
            bbox=dict(
                boxstyle=f"square,pad={BBOX_PAD}",
                facecolor=bg_color,
                edgecolor="none",
                linewidth=0
            )
        )

        bb = txt.get_window_extent(renderer=renderer)
        axbb2 = ax_text.get_window_extent(renderer=renderer)
        w = bb.width / axbb2.width

        if strike:
            y_pix = bb.y0 + 0.55 * bb.height
            x0_pix, x1_pix = bb.x0, bb.x1
            inv = ax_text.transAxes.inverted()
            x0_ax, y_ax = inv.transform((x0_pix, y_pix))
            x1_ax, _    = inv.transform((x1_pix, y_pix))
            ax_text.plot([x0_ax, x1_ax], [y_ax, y_ax],
                         color=color, linewidth=1.2,
                         transform=ax_text.transAxes, zorder=4, clip_on=True)

        return w

    def render_parts(parts, bg_color):
        nonlocal current_x, current_y, cutoff
        for part in parts:
            s = part["text"]
            font = part["font"]
            color = part.get("color", "black")
            strike = part.get("strike", False)
            suppress_newlines = part.get("suppress_newlines", False)

            if suppress_newlines and s:
                s = s.replace("\r\n", "").replace("\n", "").replace("\r", "")
            if not s:
                continue

            segments = s.split("\n")
            for i, seg in enumerate(segments):
                if seg:
                    w_seg, _ = text_size_axes(seg, font)
                    if current_x + w_seg > MARGIN_RIGHT and current_x > MARGIN_LEFT:
                        newline()
                        if cutoff:
                            return
                    w_drawn = draw_text_with_highlight(current_x, current_y, seg, font,
                                                       bg_color=bg_color, color=color, strike=strike)
                    current_x += w_drawn

                if i < len(segments) - 1:
                    newline()
                    if cutoff:
                        return

    for tinfo in tokens_to_render:
        if cutoff:
            break
        bg = get_color_from_delta(tinfo["delta_lp"])
        if tinfo["changed"]:
            parts = [
                {"text": tinfo["base_text"], "font": fp_reg,  "strike": True,  "suppress_newlines": True},
                {"text": tinfo["text"],      "font": fp_bold, "strike": False},
            ]
            render_parts(parts, bg_color=bg)
        else:
            render_parts([{"text": tinfo["text"], "font": fp_reg}], bg_color=bg)

    # --- legend ---
    legend_elements = [
        mpatches.Patch(facecolor=mcolors.to_rgb(palette[0]), edgecolor="none",
                       label=r"Negative $\Delta$ log-prob"),
        mpatches.Patch(facecolor=mcolors.to_rgb(palette[1]), edgecolor="none",
                       label=r"Positive $\Delta$ log-prob"),
    ]
    ax_legend.legend(
        handles=legend_elements,
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=2.2,
        columnspacing=2.5
    )

    return fig, cutoff


# -----------------------
# Render ALL requests
# -----------------------
df_all = token_csv_df.copy()

if ONLY_WITH_CHANGES:
    req_ids = (
        df_all[df_all["changed"] == True]["request_id"]
        .dropna()
        .unique()
        .tolist()
    )
else:
    req_ids = df_all["request_id"].dropna().unique().tolist()

# sort by changed count desc
changed_counts = (
    df_all[df_all["changed"] == True]
    .groupby("request_id")
    .size()
    .to_dict()
)
req_ids.sort(key=lambda rid: (-changed_counts.get(rid, 0), str(rid)))

if MAX_SAMPLES is not None:
    req_ids = req_ids[:MAX_SAMPLES]

print(f"Rendering {len(req_ids)} request(s) into: {OUT_DIR}")

mpl.rcParams["figure.dpi"] = 200
mpl.rcParams["savefig.dpi"] = 300
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

for i, rid in enumerate(req_ids, 1):
    cur_figsize = BASE_FIGSIZE
    fig = None
    cutoff = False

    for it in range(MAX_GROW_ITERS if AUTO_GROW_FIG_IF_CUTOFF else 1):
        if fig is not None:
            plt.close(fig)

        fig, cutoff = render_one_request(df_all, rid, cur_figsize)
        if fig is None:
            break

        if not cutoff:
            break

        cur_figsize = (cur_figsize[0], cur_figsize[1] * GROW_FACTOR)

    if fig is None:
        print(f"[{i}/{len(req_ids)}] request_id={rid} -> skipped (no rows)")
        continue

    safe_rid = safe_filename(rid)
    pdf_path = os.path.join(OUT_DIR, f"tokens_{safe_rid}.pdf")
    png_path = os.path.join(OUT_DIR, f"tokens_{safe_rid}.png")

    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)

    n_changed = int((df_all[df_all["request_id"] == rid]["changed"] == True).sum())
    msg = f"[{i}/{len(req_ids)}] request_id={rid} changed={n_changed} saved -> {pdf_path} , {png_path}"
    if cutoff:
        msg += "  (⚠️ still cut off after auto-grow)"
    print(msg)

print("Done.")
