
import os
import csv

from collections import Counter
from preprocessing import tokenize


# Punctuation is retained in language-model training,
# but excluded from next-word display.
PUNCTUATION = {".", ",", "?", "!", ";"}

SPECIAL_TOKENS = {"<s>", "</s>", "<unk>"}


# ==========================================
# 1. CLEAN QUESTION OPENINGS
# ==========================================

def get_opening_words(sentence):
    """
    Remove punctuation appearing before the first word.
    Return the remaining sequence.
    """

    words = list(sentence)

    while words and words[0] in PUNCTUATION:
        words.pop(0)

    return words


# ==========================================
# 2. FIND FREQUENT QUESTION PATTERNS
# ==========================================

def show_frequent_question_patterns(
    sentences,
    results_dir,
    top_k=10
):
    """
    Find the most frequent two-word and
    three-word question openings.

    Save the results to question_patterns.csv.
    """

    two_word_patterns = Counter()
    three_word_patterns = Counter()

    for sentence in sentences:

        words = get_opening_words(sentence)

        if len(words) >= 2:
            two_word_patterns[tuple(words[:2])] += 1

        if len(words) >= 3:
            three_word_patterns[tuple(words[:3])] += 1

    print("\nMOST FREQUENT TWO-WORD QUESTION OPENINGS")
    print("-" * 50)

    for pattern, count in sorted(
        two_word_patterns.items(),
        key=lambda item: (-item[1], item[0])
    )[:top_k]:

        print(f"{' '.join(pattern):30} {count:,}")

    print("\nMOST FREQUENT THREE-WORD QUESTION OPENINGS")
    print("-" * 50)

    for pattern, count in sorted(
        three_word_patterns.items(),
        key=lambda item: (-item[1], item[0])
    )[:top_k]:

        print(f"{' '.join(pattern):30} {count:,}")

    # Save frequent patterns to CSV
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(
        results_dir,
        "question_patterns.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Pattern Length",
            "Question Opening",
            "Frequency"
        ])

        for pattern_size, counter in [
            (2, two_word_patterns),
            (3, three_word_patterns)
        ]:

            for pattern, count in sorted(
                counter.items(),
                key=lambda item: (-item[1], item[0])
            )[:top_k]:

                writer.writerow([
                    pattern_size,
                    " ".join(pattern),
                    count
                ])

    print("\nFrequent question patterns saved:")
    print(csv_path)


# ==========================================
# 3. DEMONSTRATE LAPLACE SMOOTHING
# ==========================================

def show_laplace_smoothing_demo(models, results_dir):
    """
    Find an unseen bigram and demonstrate
    that Laplace smoothing gives it a
    non-zero probability.
    """

    bigram_model = models.get(2)

    if bigram_model is None or not bigram_model.trained:
        print("\nBigram model is unavailable.")
        return

    # Find normal one-word contexts
    valid_contexts = [

        (context, count)

        for context, count in
        bigram_model.context_counts.items()

        if (
            len(context) == 1
            and context[0] not in SPECIAL_TOKENS
            and context[0] not in PUNCTUATION
        )
    ]

    if not valid_contexts:
        print("\nCould not find a suitable context.")
        return

    # Select the most frequent context
    best_context, context_count = max(
        valid_contexts,
        key=lambda item: (item[1], item[0])
    )

    # Find a vocabulary word that never follows this context
    unseen_word = None

    for word in sorted(bigram_model.vocabulary):

        if word in SPECIAL_TOKENS or word in PUNCTUATION:
            continue

        observed_count = bigram_model.ngram_counts[
            best_context + (word,)
        ]

        if observed_count == 0:
            unseen_word = word
            break

    if unseen_word is None:
        print("\nCould not find an unseen bigram.")
        return

    observed_count = bigram_model.ngram_counts[
        best_context + (unseen_word,)
    ]

    vocabulary_size = len(bigram_model.vocabulary)

    probability = bigram_model.probability(
        unseen_word,
        best_context
    )

    expected_probability = (
        (observed_count + 1)
        / (context_count + vocabulary_size)
    )

    print("\nLAPLACE SMOOTHING DEMONSTRATION")
    print("=" * 50)

    print("Context:", best_context[0])
    print("Unseen next word:", unseen_word)
    print("Observed bigram count:", observed_count)
    print("Context count:", context_count)
    print("Vocabulary size:", vocabulary_size)

    print("\nLaplace smoothing formula:")
    print("P(word | context) = (C(context, word) + 1)")
    print("                    / (C(context) + V)")

    print("\nCalculation:")
    print(
        f"P({unseen_word} | {best_context[0]}) "
        f"= (0 + 1) / ({context_count} + {vocabulary_size})"
    )

    print(
        "\nSmoothed probability:",
        f"{probability:.10f}"
    )

    print(
        "Probability is greater than zero:",
        probability > 0
    )

    # Save the demonstration for the report
    os.makedirs(results_dir, exist_ok=True)

    txt_path = os.path.join(
        results_dir,
        "smoothing_demo.txt"
    )

    with open(
        txt_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("LAPLACE SMOOTHING DEMONSTRATION\n")
        file.write("=" * 45 + "\n\n")

        file.write(f"Context: {best_context[0]}\n")
        file.write(f"Unseen next word: {unseen_word}\n")
        file.write(f"Observed bigram count: {observed_count}\n")
        file.write(f"Context count: {context_count}\n")
        file.write(f"Vocabulary size: {vocabulary_size}\n\n")

        file.write(
            "Formula: P(word | context) = "
            "(C(context, word) + 1) / (C(context) + V)\n\n"
        )

        file.write(
            f"Calculation: (0 + 1) / "
            f"({context_count} + {vocabulary_size})\n"
        )

        file.write(
            f"Smoothed probability: {probability:.10f}\n"
        )

        file.write(
            f"Probability is greater than zero: "
            f"{probability > 0}\n"
        )

    print("\nSmoothing demonstration saved:")
    print(txt_path)


# ==========================================
# 4. PREDICT THE NEXT WORD
# ==========================================

def predict_question_completion(
    models,
    question,
    top_k=5
):
    """
    Predict the next word using unigram,
    bigram and trigram models.
    """

    tokens = tokenize(question)

    # Remove punctuation from the input context
    context_words = [
        word for word in tokens
        if word not in PUNCTUATION
    ]

    if not context_words:
        print("Please enter at least one word.")
        return

    print("\nQUESTION:", question)
    print("=" * 55)

    for n in sorted(models):

        model = models[n]

        required_context = n - 1

        if len(context_words) < required_context:

            print(
                f"\n{n}-GRAM MODEL: "
                f"Not enough context. "
                f"Enter at least {required_context} word(s)."
            )

            continue

        if n == 1:
            context = []
        else:
            context = context_words[-required_context:]

        predictions = model.predict_next(
            context=context,
            top_k=top_k,
            exclude_tokens=PUNCTUATION
        )

        print(f"\n{n}-GRAM MODEL")
        print("Context:", context)
        print("-" * 35)

        if not predictions:
            print("No predictions available.")
            continue

        for word, probability in predictions:

            print(
                f"{word:<18} "
                f"Probability: {probability:.6f}"
            )


# ==========================================
# 5. RUN THE QUESTION PATTERN EXPLORER
# ==========================================

def run_question_pattern_explorer(
    models,
    training_sentences,
    results_dir
):
    """
    Run the question pattern exploration feature.
    """

    print("\n" + "=" * 55)
    print("QUESTION PATTERN EXPLORER")
    print("=" * 55)

    # Display actual frequent question patterns
    show_frequent_question_patterns(
        training_sentences,
        results_dir,
        top_k=10
    )

    # Demonstrate Laplace smoothing
    show_laplace_smoothing_demo(
        models,
        results_dir
    )

    print("\nNEXT-WORD PREDICTION")
    print("-" * 45)

    print(
        "Enter a partial question to predict "
        "its possible next words."
    )

    print("Type 'quit' to exit the explorer.")

    while True:

        try:
            question = input(
                "\nEnter a partial question: "
            ).strip()

        except EOFError:
            print("\nInput ended. Exiting explorer.")
            break

        if question.lower() in {"quit", "exit", "q"}:

            print("\nExiting Question Pattern Explorer.")
            break

        if not question:
            print("Please enter a question.")
            continue

        predict_question_completion(
            models,
            question,
            top_k=5
        )
