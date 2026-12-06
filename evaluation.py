
import math


# ==================================
# 1. CALCULATE PERPLEXITY
# ==================================

def evaluate_perplexity(model, sentences):
    """
    Calculate perplexity on validation sentences.
    Includes the end-of-sentence token.
    """

    if not model.trained:
        raise RuntimeError("Train the model before evaluation.")

    total_log_probability = 0.0
    total_words = 0
    total_sentences = len(sentences)

    print("Calculating perplexity...")

    for sentence_index, sentence in enumerate(sentences):

        mapped_sentence = [
            model._map_token(word)
            for word in sentence
        ]

        padded_sentence = (
            [model.start_token] * (model.n - 1)
            + mapped_sentence
            + [model.end_token]
        )

        for i in range(model.n - 1, len(padded_sentence)):

            context = tuple(
                padded_sentence[i - model.n + 1:i]
            )

            word = padded_sentence[i]

            probability = model.probability(word, context)

            total_log_probability += math.log(probability)
            total_words += 1

        if (sentence_index + 1) % 1000 == 0:
            print(
                f"Perplexity progress: "
                f"{sentence_index + 1}/{total_sentences} questions"
            )

    if total_words == 0:
        return float("inf")

    return math.exp(
        -total_log_probability / total_words
    )


# ==================================
# 2. CALCULATE NEXT-WORD ACCURACY
# ==================================

def next_word_accuracy(model, sentences):
    """
    Calculate top-1 next-word accuracy.

    Selects the word with the highest n-gram probability.
    For a fixed context, Laplace-smoothed probability is
    highest for the continuation with the highest count.

    Validation words mapped to <unk> are excluded.
    """

    if not model.trained:
        raise RuntimeError("Train the model before evaluation.")

    print("Preparing next-word prediction lookup...")

    # Build the most probable continuation for each context.
    best_predictions = {}

    for ngram, count in model.ngram_counts.items():

        context = ngram[:-1]
        next_word = ngram[-1]

        # Exclude special tokens
        if next_word in (
            model.start_token,
            model.end_token,
            model.unknown_token
        ):
            continue

        if context not in best_predictions:
            best_predictions[context] = (next_word, count)

        else:
            current_word, current_count = best_predictions[context]

            if count > current_count:
                best_predictions[context] = (next_word, count)

            elif count == current_count and next_word < current_word:
                best_predictions[context] = (next_word, count)

    # Deterministic fallback for contexts with no observed continuation.
    valid_words = sorted(
        word for word in model.vocabulary
        if word not in (
            model.start_token,
            model.end_token,
            model.unknown_token
        )
    )

    fallback_word = valid_words[0] if valid_words else None

    print("Prediction lookup ready.")
    print("Evaluating next-word accuracy...")

    correct = 0
    total = 0
    skipped_unknown = 0

    total_sentences = len(sentences)

    for sentence_index, sentence in enumerate(sentences):

        mapped_sentence = [
            model._map_token(word)
            for word in sentence
        ]

        for i, actual_word in enumerate(mapped_sentence):

            # Unknown words cannot be predicted as normal vocabulary words.
            if actual_word == model.unknown_token:
                skipped_unknown += 1
                continue

            if model.n == 1:
                context = ()

            else:

                previous_words = mapped_sentence[
                    max(0, i - model.n + 1):i
                ]

                missing_tokens = (
                    model.n - 1 - len(previous_words)
                )

                context = (
                    (model.start_token,) * missing_tokens
                    + tuple(previous_words)
                )

            prediction = best_predictions.get(context)

            if prediction is not None:
                predicted_word = prediction[0]
            else:
                predicted_word = fallback_word

            if predicted_word is not None:

                if predicted_word == actual_word:
                    correct += 1

                total += 1

        if (sentence_index + 1) % 1000 == 0:
            print(
                f"Accuracy progress: "
                f"{sentence_index + 1}/{total_sentences} questions"
            )

    if total == 0:
        return 0.0

    accuracy = correct / total

    print("Evaluated known validation words:", total)
    print("Skipped unknown validation words:", skipped_unknown)

    return accuracy


# ==================================
# 3. EVALUATE ALL THREE MODELS
# ==================================

def evaluate_models(models, validation_sentences):
    """
    Evaluate unigram, bigram and trigram models.
    """

    results = {}

    print("\n" + "=" * 50)
    print("N-GRAM LANGUAGE MODEL EVALUATION")
    print("=" * 50)

    for n in [1, 2, 3]:

        if n not in models:
            continue

        model = models[n]

        print("\n" + "-" * 50)
        print(f"EVALUATING {n}-GRAM MODEL")
        print("-" * 50)

        perplexity = evaluate_perplexity(
            model,
            validation_sentences
        )

        print("Perplexity:", round(perplexity, 4))

        accuracy = next_word_accuracy(
            model,
            validation_sentences
        )

        print(
            "Next-word accuracy:",
            round(accuracy * 100, 2),
            "%"
        )

        results[f"{n}-gram"] = {
            "perplexity": perplexity,
            "accuracy": accuracy
        }

    # Display comparison table
    print("\n" + "=" * 50)
    print("FINAL MODEL COMPARISON")
    print("=" * 50)

    print(
        f"{'Model':<15}"
        f"{'Perplexity':<17}"
        f"{'Accuracy':<15}"
    )

    print("-" * 47)

    for model_name, values in results.items():

        print(
            f"{model_name:<15}"
            f"{values['perplexity']:<17.4f}"
            f"{values['accuracy'] * 100:.2f}%"
        )

    print("\nEvaluation completed successfully.")

    return results


# ==================================
# 4. TEST MODULE
# ==================================

if __name__ == "__main__":

    print("Evaluation module loaded successfully.")
    print("N-gram evaluation functions are ready.")
