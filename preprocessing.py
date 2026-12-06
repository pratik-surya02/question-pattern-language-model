
import re


def clean_text(text):
    """
    Convert text to lowercase and remove
    URLs, unnecessary characters and whitespace.
    """

    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Keep letters, numbers and selected punctuation
    text = re.sub(r"[^a-z0-9\s'?.!,;]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize(text):
    """
    Split questions into words and punctuation tokens.
    """

    text = clean_text(text)

    tokens = re.findall(
        r"[a-z0-9]+(?:'[a-z]+)?|[?.!,;]",
        text
    )

    return tokens


def prepare_questions(questions):
    """
    Tokenise all questions and remove empty sequences.
    """

    prepared = []

    for question in questions:
        tokens = tokenize(question)

        if tokens:
            prepared.append(tokens)

    return prepared


if __name__ == "__main__":

    sample = "How is the life of a Math student?"

    print("Original question:")
    print(sample)

    print("\nCleaned question:")
    print(clean_text(sample))

    print("\nTokenized question:")
    print(tokenize(sample))
