
from collections import Counter
import math


class NGramLanguageModel:

    def __init__(self, n):

        if n not in [1, 2, 3]:
            raise ValueError("N must be 1, 2, or 3.")

        self.n = n

        self.ngram_counts = Counter()
        self.context_counts = Counter()
        self.vocabulary = set()

        self.start_token = "<s>"
        self.end_token = "</s>"
        self.unknown_token = "<unk>"

        # Words appearing fewer than twice become <unk>
        self.min_frequency = 2

        self.trained = False

    # ==================================
    # 1. TRAIN THE LANGUAGE MODEL
    # ==================================

    def train(self, sentences):

        print(f"\nTraining {self.n}-gram model...")

        self.ngram_counts.clear()
        self.context_counts.clear()
        self.vocabulary.clear()

        # Count word frequencies in training data
        word_counts = Counter(
            word
            for sentence in sentences
            for word in sentence
        )

        # Build vocabulary using minimum frequency
        self.vocabulary = {
            word
            for word, count in word_counts.items()
            if count >= self.min_frequency
        }

        self.vocabulary.add(self.unknown_token)
        self.vocabulary.add(self.end_token)

        # Replace rare words with <unk>
        for sentence in sentences:

            mapped_sentence = [
                word if word in self.vocabulary
                else self.unknown_token
                for word in sentence
            ]

            # Add sentence boundary tokens
            padded_sentence = (
                [self.start_token] * (self.n - 1)
                + mapped_sentence
                + [self.end_token]
            )

            # Generate and count n-grams
            for i in range(
                len(padded_sentence) - self.n + 1
            ):

                ngram = tuple(
                    padded_sentence[i:i + self.n]
                )

                context = ngram[:-1]

                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1

        self.trained = True

        print(f"{self.n}-gram model trained successfully.")
        print("Vocabulary size:", len(self.vocabulary))
        print("Unique n-grams:", len(self.ngram_counts))

    # ==================================
    # 2. HANDLE UNKNOWN WORDS
    # ==================================

    def _map_token(self, token):

        if token in (
            self.start_token,
            self.end_token
        ):
            return token

        if token not in self.vocabulary:
            return self.unknown_token

        return token

    # ==================================
    # 3. CALCULATE N-GRAM PROBABILITY
    # ==================================

    def probability(self, word, context=()):

        if not self.trained:
            raise RuntimeError("Train the model first.")

        word = self._map_token(word)

        context = tuple(
            self._map_token(token)
            for token in context
        )

        # Keep the required context length
        if self.n == 1:
            context = ()
        else:
            context = context[-(self.n - 1):]

        ngram = context + (word,)

        ngram_count = self.ngram_counts[ngram]
        context_count = self.context_counts[context]

        vocab_size = len(self.vocabulary)

        # Add-One (Laplace) smoothing:
        # P(word | context) = (count + 1) / (context count + V)
        probability = (
            (ngram_count + 1)
            / (context_count + vocab_size)
        )

        return probability

    # ==================================
    # 4. CALCULATE PERPLEXITY
    # ==================================

    def perplexity(self, sentences):

        if not self.trained:
            raise RuntimeError("Train the model first.")

        total_log_probability = 0.0
        total_words = 0

        for sentence in sentences:

            mapped_sentence = [
                self._map_token(word)
                for word in sentence
            ]

            padded_sentence = (
                [self.start_token] * (self.n - 1)
                + mapped_sentence
                + [self.end_token]
            )

            for i in range(
                self.n - 1,
                len(padded_sentence)
            ):

                context = tuple(
                    padded_sentence[
                        i - self.n + 1:i
                    ]
                )

                word = padded_sentence[i]

                prob = self.probability(
                    word,
                    context
                )

                total_log_probability += math.log(prob)
                total_words += 1

        if total_words == 0:
            return float("inf")

        return math.exp(
            -total_log_probability / total_words
        )

    # ==================================
    # 5. PREDICT THE NEXT WORD
    # ==================================

    def predict_next(
        self,
        context=(),
        top_k=5,
        exclude_tokens=None
    ):

        if not self.trained:
            raise RuntimeError("Train the model first.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if exclude_tokens is None:
            exclude_tokens = set()
        else:
            exclude_tokens = set(exclude_tokens)

        if self.n == 1:
            context = ()
        else:
            context = tuple(
                self._map_token(word)
                for word in context[-(self.n - 1):]
            )

        candidates = []

        for word in self.vocabulary:

            # Exclude special tokens and requested tokens
            if word in (
                self.start_token,
                self.end_token,
                self.unknown_token
            ):
                continue

            if word in exclude_tokens:
                continue

            prob = self.probability(word, context)

            candidates.append((word, prob))

        # Highest probability first.
        # Alphabetical order resolves equal probabilities.
        candidates.sort(
            key=lambda item: (-item[1], item[0])
        )

        return candidates[:top_k]


# ==================================
# 6. TEST THE THREE LANGUAGE MODELS
# ==================================

if __name__ == "__main__":

    sample_sentences = [

        ["how", "are", "you"],
        ["how", "is", "life"],
        ["how", "are", "things"],
        ["what", "is", "life"],
        ["what", "are", "you", "doing"]

    ]

    print("N-GRAM LANGUAGE MODEL TEST")
    print("==========================")

    models = {}

    for n in [1, 2, 3]:

        model = NGramLanguageModel(n)
        model.train(sample_sentences)

        models[n] = model

        print(f"\n{'=' * 35}")
        print(f"MODEL: {n}-GRAM")
        print(f"{'=' * 35}")

        pp = model.perplexity(sample_sentences)

        print("Perplexity:", round(pp, 4))

        if n == 1:
            context = []
        elif n == 2:
            context = ["how"]
        else:
            context = ["how", "are"]

        predictions = model.predict_next(
            context=context,
            top_k=5
        )

        print("Context:", context)
        print("Next-word predictions:")

        for word, probability in predictions:
            print(f"{word}: {probability:.6f}")

    print("\nAll three models tested successfully!")
