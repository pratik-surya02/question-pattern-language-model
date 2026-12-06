
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")   # save charts to files without opening windows
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from preprocessing import tokenize
from question_explorer import (
    get_opening_words,
    PUNCTUATION,
    SPECIAL_TOKENS
)


# ==========================================
# CHART STYLE
# ==========================================

TEXT = "#191919"
TEXT_LIGHT = "#666666"
GRID = "#e6e6e6"

# One fixed colour per model, used in every chart
MODEL_COLOURS = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
MODEL_NAMES = {1: "Unigram", 2: "Bigram", 3: "Trigram"}
SINGLE_COLOUR = "#257de0"

# Partial questions shown in the next-word charts
EXAMPLE_INPUTS = ["what is the", "how do i", "which is the best", "how"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": TEXT,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT_LIGHT,
    "xtick.color": TEXT_LIGHT,
    "ytick.color": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})


def thousands(x, _):
    """Axis labels: 500k for large values, 1,500 for small ones."""
    if abs(x) >= 10000:
        return f"{x / 1000:,.0f}k"
    return f"{x:,.0f}"


def save_chart(fig, charts_dir, file_name):
    path = os.path.join(charts_dir, file_name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("Chart saved:", file_name)
    return path


# ==========================================
# 1. DATASET SIZE CHART
# ==========================================

def chart_dataset_sizes(dataset_counts, charts_dir):
    """
    Questions available versus questions sampled
    for the training and validation splits.
    """

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))

    splits = [
        ("Training split",
         dataset_counts["train_available"],
         dataset_counts["train_selected"]),
        ("Validation split (held-out)",
         dataset_counts["validation_available"],
         dataset_counts["validation_selected"]),
    ]

    for ax, (title, available, selected) in zip(axes, splits):

        values = [available, selected]

        bars = ax.barh(
            [1, 0], values,
            color=["#bcd6f5", SINGLE_COLOUR],
            height=0.55, edgecolor="white", linewidth=2
        )

        ax.set_yticks([1, 0])
        ax.set_yticklabels(["Questions available", "Questions sampled"])
        ax.set_title(title, loc="left")
        ax.set_xlim(0, available * 1.32)
        ax.xaxis.set_major_formatter(FuncFormatter(thousands))
        ax.xaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)

        for bar, value in zip(bars, values):
            ax.text(
                value + available * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{value:,}", va="center"
            )

        ax.text(
            0, -0.75,
            f"Sample = {selected / available:.1%} of available questions",
            fontsize=8.5, color=TEXT_LIGHT,
            transform=ax.get_yaxis_transform()
        )

    fig.tight_layout(w_pad=3)

    return save_chart(fig, charts_dir, "01_dataset_sizes.png")


# ==========================================
# 2. TOKENISED QUESTION CHART
# ==========================================

def chart_sample_tokens(sentence, charts_dir):
    """
    Draw a tokenised question as boxes.
    Punctuation tokens are highlighted.
    """

    fig, ax = plt.subplots(figsize=(7.2, 2.5))

    ax.set_xlim(0, 100)
    ax.axis("off")

    x, y, height = 0.5, 25, 4.2

    for i, token in enumerate(sentence):

        width = max(len(token) * 1.3 + 2.0, 3.6)

        if x + width > 99.5:
            x = 0.5
            y -= 7

        is_punctuation = token in PUNCTUATION
        is_stray = is_punctuation and i == 0

        face = "#fde3d6" if is_punctuation else "#e8f1fc"

        if is_stray:
            edge = "#ec4647"
        elif is_punctuation:
            edge = "#f47230"
        else:
            edge = "#257de0"

        ax.add_patch(FancyBboxPatch(
            (x, y - height / 2), width, height,
            boxstyle="round,pad=0,rounding_size=0.8",
            fc=face, ec=edge, lw=2.2 if is_stray else 1.0
        ))

        ax.text(
            x + width / 2, y, token,
            ha="center", va="center", fontsize=9,
            family="DejaVu Sans Mono"
        )

        x += width + 0.9

    legend_y = y - 7.5

    legend = [
        (0.5, "#e8f1fc", "#257de0", 1.0, "word token"),
        (18, "#fde3d6", "#f47230", 1.0, "punctuation token (kept)"),
        (54, "#fde3d6", "#ec4647", 2.2, "punctuation as first token"),
    ]

    for lx, face, edge, lw, label in legend:
        ax.add_patch(FancyBboxPatch(
            (lx, legend_y - 1.2), 3, 2.4,
            boxstyle="round,pad=0,rounding_size=0.5",
            fc=face, ec=edge, lw=lw
        ))
        ax.text(lx + 4, legend_y, label, va="center",
                fontsize=8.5, color=TEXT_LIGHT)

    ax.text(99.5, legend_y, f"{len(sentence)} tokens", va="center",
            ha="right", fontsize=8.5, color=TEXT_LIGHT)

    ax.set_ylim(legend_y - 3, 28)

    return save_chart(fig, charts_dir, "02_sample_tokens.png")


# ==========================================
# 3. MODEL SIZE CHART
# ==========================================

def chart_model_sizes(models, charts_dir):
    """
    Number of distinct n-grams learned by each model.
    """

    orders = sorted(models)
    names = [MODEL_NAMES[n] for n in orders]
    values = [len(models[n].ngram_counts) for n in orders]
    colours = [MODEL_COLOURS[n] for n in orders]

    fig, ax = plt.subplots(figsize=(6.4, 3.0))

    bars = ax.bar(names, values, color=colours, width=0.55,
                  edgecolor="white", linewidth=2)

    top = max(values)

    for i, (bar, value) in enumerate(zip(bars, values)):

        label = f"{value:,}"

        if i > 0:
            label += f"\n(× {value / values[i - 1]:.1f} vs previous)"

        ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02,
                label, ha="center", va="bottom", fontsize=9.5)

    vocabulary_size = len(models[orders[0]].vocabulary)

    ax.text(0.0, 1.04,
            f"All models share the same vocabulary V = {vocabulary_size:,}",
            transform=ax.transAxes, fontsize=9, color=TEXT_LIGHT)

    ax.set_ylabel("Distinct n-grams")
    ax.set_ylim(0, top * 1.23)
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.tick_params(axis="x", colors=TEXT)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)

    return save_chart(fig, charts_dir, "03_model_sizes.png")


# ==========================================
# 4. QUESTION OPENING CHARTS
# ==========================================

def count_openings(sentences, length):

    counter = Counter()

    for sentence in sentences:

        words = get_opening_words(sentence)

        if len(words) >= length:
            counter[tuple(words[:length])] += 1

    return counter


def chart_question_openings(sentences, length, charts_dir, file_name, top_k=10):
    """
    Horizontal bar chart of the most frequent
    question openings of a given length.
    """

    counter = count_openings(sentences, length)

    top = sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:top_k]

    labels = [" ".join(pattern) for pattern, _ in top][::-1]
    values = [count for _, count in top][::-1]

    total = len(sentences)
    coverage = sum(values) / total

    fig, ax = plt.subplots(figsize=(6.4, 3.6))

    bars = ax.barh(labels, values, color=SINGLE_COLOUR, height=0.62,
                   edgecolor="white", linewidth=2)

    largest = max(values)

    for bar, value in zip(bars, values):
        ax.text(value + largest * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{value:,}  ({value / total:.2%})",
                va="center", fontsize=9)

    word_name = {2: "two", 3: "three"}.get(length, str(length))

    ax.set_title(
        f"Top {top_k} {word_name}-word openings  "
        f"(top {top_k} cover {coverage:.1%} of questions)",
        loc="left"
    )

    ax.set_xlim(0, largest * 1.3)
    ax.set_xlabel(f"Number of training questions (out of {total:,})")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)

    return save_chart(fig, charts_dir, file_name)


# ==========================================
# 5. EVALUATION CHARTS
# ==========================================

def chart_model_metric(results, key, scale, label_format,
                       y_label, note, charts_dir, file_name):
    """
    Bar chart of one evaluation measure for all models.
    """

    orders = [n for n in (1, 2, 3) if f"{n}-gram" in results]

    names = [MODEL_NAMES[n] for n in orders]
    values = [results[f"{n}-gram"][key] * scale for n in orders]
    colours = [MODEL_COLOURS[n] for n in orders]

    fig, ax = plt.subplots(figsize=(6.4, 3.0))

    bars = ax.bar(names, values, color=colours, width=0.55,
                  edgecolor="white", linewidth=2)

    top = max(values)

    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02,
                label_format.format(value), ha="center", va="bottom")

    ax.text(0.0, 1.04, note, transform=ax.transAxes,
            fontsize=9, color=TEXT_LIGHT)

    ax.set_ylabel(y_label)
    ax.set_ylim(0, top * 1.15)
    ax.tick_params(axis="x", colors=TEXT)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)

    return save_chart(fig, charts_dir, file_name)


# ==========================================
# 6. LAPLACE SMOOTHING CHART
# ==========================================

def find_unseen_bigram(bigram_model):
    """
    Same selection as the smoothing demonstration:
    the most frequent normal context and the first
    vocabulary word that never followed it.
    """

    contexts = [
        (context, count)
        for context, count in bigram_model.context_counts.items()
        if len(context) == 1
        and context[0] not in SPECIAL_TOKENS
        and context[0] not in PUNCTUATION
    ]

    best_context, context_count = max(
        contexts, key=lambda item: (item[1], item[0])
    )

    for word in sorted(bigram_model.vocabulary):

        if word in SPECIAL_TOKENS or word in PUNCTUATION:
            continue

        if bigram_model.ngram_counts[best_context + (word,)] == 0:
            return best_context[0], word, context_count

    return best_context[0], None, context_count


def chart_laplace_smoothing(models, charts_dir):
    """
    Show how much probability Laplace smoothing moves to
    unseen words, and the probability of one unseen bigram.
    """

    bigram_model = models.get(2)

    if bigram_model is None:
        print("Bigram model unavailable - smoothing chart skipped.")
        return None

    context, unseen_word, context_count = find_unseen_bigram(bigram_model)

    if unseen_word is None:
        print("No unseen bigram found - smoothing chart skipped.")
        return None

    vocabulary_size = len(bigram_model.vocabulary)
    total = context_count + vocabulary_size

    probability = bigram_model.probability(unseen_word, (context,))

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(8.6, 3.4),
        gridspec_kw={"height_ratios": [1, 1.1], "hspace": 0.7}
    )

    observed_share = context_count / total
    smoothing_share = vocabulary_size / total

    ax.barh([0], [observed_share], color=SINGLE_COLOUR, height=0.5,
            edgecolor="white", linewidth=2)
    ax.barh([0], [smoothing_share], left=[observed_share], color="#f47230",
            height=0.5, edgecolor="white", linewidth=2)

    ax.text(observed_share / 2, 0,
            f"Observed counts\n{context_count:,}  ({observed_share:.1%})",
            ha="center", va="center", color="white", fontweight="bold")

    smoothing_label = (
        f"\"+1\" smoothing counts\n{vocabulary_size:,}  ({smoothing_share:.1%})"
    )

    if smoothing_share >= 0.22:
        # Wide enough: label inside the orange segment
        ax.text(observed_share + smoothing_share / 2, 0, smoothing_label,
                ha="center", va="center", color="white",
                fontweight="bold", fontsize=9.5)
    else:
        # Too thin: label below the bar, aligned to the right
        ax.text(1.0, -0.42, smoothing_label.replace("\n", "  "),
                ha="right", va="top", color="#f47230",
                fontweight="bold", fontsize=9)

    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(
        f"Probability after \"{context}\" under Laplace smoothing  "
        f"(C + V = {context_count:,} + {vocabulary_size:,} = {total:,})",
        loc="left", fontsize=10
    )

    ax2.axis("off")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_title(f"Probability of the unseen bigram \"{context} {unseen_word}\"",
                  loc="left", fontsize=10)

    rows = [
        ("No smoothing (MLE)", f"0 / {context_count:,} = 0",
         "#ec4647", "✗  perplexity becomes infinite"),
        ("Laplace (add-one)",
         f"(0+1) / ({context_count:,}+{vocabulary_size:,}) = {probability:.10f}",
         "#008a17", "✓  greater than zero"),
    ]

    for i, (name, formula, colour, note) in enumerate(rows):

        y = 0.72 - i * 0.5

        ax2.add_patch(FancyBboxPatch(
            (0, y - 0.19), 1, 0.38,
            boxstyle="round,pad=0,rounding_size=0.02",
            fc="#f7f7f7", ec="#e0e0e0"
        ))

        ax2.text(0.015, y, name, va="center", fontsize=9.5, fontweight="bold")
        ax2.text(0.25, y, formula, va="center", fontsize=9.5,
                 family="DejaVu Sans Mono")
        ax2.text(0.985, y, note, va="center", ha="right", fontsize=9,
                 color=colour, fontweight="bold")

    return save_chart(fig, charts_dir, "08_laplace_smoothing.png")


# ==========================================
# 7. NEXT-WORD PREDICTION CHARTS
# ==========================================

def chart_next_word(models, question, charts_dir, file_name, top_k=5):
    """
    Top next-word predictions of every model for one
    partial question, using the explorer's logic.
    """

    context_words = [
        word for word in tokenize(question)
        if word not in PUNCTUATION
    ]

    orders = sorted(models)
    panels = []

    for n in orders:

        required = n - 1

        if len(context_words) < required:
            panels.append((n, None, None))
            continue

        context = [] if n == 1 else context_words[-required:]

        predictions = models[n].predict_next(
            context=context,
            top_k=top_k,
            exclude_tokens=PUNCTUATION
        )

        panels.append((n, context, predictions))

    largest = max(
        (p for _, _, preds in panels if preds for _, p in preds),
        default=1
    )

    fig, axes = plt.subplots(1, len(panels), figsize=(7.4, 2.5))

    for ax, (n, context, predictions) in zip(axes, panels):

        title = MODEL_NAMES[n]

        if context is not None:
            title += f"  ·  context {context}"

        ax.set_title(title, loc="left", fontsize=9.5)

        if predictions is None:
            ax.axis("off")
            ax.text(0.5, 0.5,
                    f"Not enough context\n(needs at least {n - 1} words)",
                    ha="center", va="center", color=TEXT_LIGHT,
                    transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.6",
                              fc="#f5f5f5", ec="#d0d0d0"))
            continue

        words = [word for word, _ in predictions][::-1]
        probs = [prob for _, prob in predictions][::-1]

        bars = ax.barh(words, probs, color=MODEL_COLOURS[n], height=0.62,
                       edgecolor="white", linewidth=2)

        for bar, prob in zip(bars, probs):
            ax.text(prob + largest * 0.03,
                    bar.get_y() + bar.get_height() / 2,
                    f"{prob:.4f}", va="center", fontsize=8.5)

        ax.set_xlim(0, largest * 1.45)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9.5)

    fig.suptitle(
        f"Input: \"{question}\"  -  top {top_k} next words and their probabilities",
        x=0.01, ha="left", fontsize=10.5, fontweight="bold", y=1.04
    )

    fig.tight_layout(w_pad=1.5)

    return save_chart(fig, charts_dir, file_name)


# ==========================================
# 8. GENERATE ALL CHARTS
# ==========================================

def generate_all_charts(
    models,
    results,
    train_sentences,
    dataset_counts,
    results_dir
):
    """
    Create every chart used in the report and save
    them to results/charts.
    """

    charts_dir = os.path.join(results_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    chart_dataset_sizes(dataset_counts, charts_dir)

    chart_sample_tokens(train_sentences[0], charts_dir)

    chart_model_sizes(models, charts_dir)

    chart_question_openings(train_sentences, 2, charts_dir,
                            "04_two_word_openings.png")

    chart_question_openings(train_sentences, 3, charts_dir,
                            "05_three_word_openings.png")

    chart_model_metric(
        results, "perplexity", 1, "{:,.2f}", "Perplexity",
        f"Lower is better  ·  {dataset_counts['validation_selected']:,} "
        f"held-out questions, Laplace smoothing",
        charts_dir, "06_perplexity.png"
    )

    chart_model_metric(
        results, "accuracy", 100, "{:.2f}%", "Top-1 accuracy (%)",
        "Higher is better  ·  next-word prediction on held-out questions",
        charts_dir, "07_next_word_accuracy.png"
    )

    chart_laplace_smoothing(models, charts_dir)

    for i, question in enumerate(EXAMPLE_INPUTS, start=9):

        file_name = f"{i:02d}_next_word_" + question.replace(" ", "_") + ".png"

        chart_next_word(models, question, charts_dir, file_name)

    print("\nAll charts saved to:")
    print(charts_dir)

    return charts_dir


# ==========================================
# 9. TEST MODULE
# ==========================================

if __name__ == "__main__":

    print("Visualization module loaded successfully.")
    print("Run main.py to generate all charts.")
