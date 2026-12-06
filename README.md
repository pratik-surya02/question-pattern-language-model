# Question Pattern Language Model

**N-gram language models built from scratch to learn how people phrase questions, as the language-modelling part of a duplicate-question detection system.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20loading-150458?logo=pandas&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-N--gram%20LMs-2563eb)
![No NLP libraries](https://img.shields.io/badge/NLP%20libraries-none%20(hand--written)-16a34a)

Before two questions can be compared for meaning, it helps to know how questions are normally written: which openings are common (*"what is the best…"*, *"how do I…"*) and which words tend to follow each other. This project trains **unigram, bigram and trigram language models** on the **Quora Question Pairs (QQP)** dataset and evaluates them on held-out questions.

Every part of the model (counting, smoothing, perplexity, prediction) is implemented by hand with the Python standard library. pandas is used only to read the dataset.

---

## Results

Trained on **100,000** questions and evaluated on **10,000** held-out questions (random seed 42).

![Model results](docs/model_results.svg)

| Model   | Held-out perplexity ↓ | Next-word accuracy ↑ |
|---------|----------------------:|---------------------:|
| Unigram | 444.99                | 8.71%                |
| Bigram  | **361.65**            | 25.77%               |
| Trigram | 1,559.85              | **30.60%**           |

- **Bigram** gives the lowest perplexity, **18.7% lower** than the unigram model.
- **Trigram** gives the best next-word accuracy, **3.5×** the unigram baseline.
- **Why the trigram's perplexity is so high:** add-one (Laplace) smoothing adds the full vocabulary (V = 19,949) to every denominator. Most trigram contexts are seen only a few times, so nearly all probability is spread over words that never followed them. This is the known weakness of add-one smoothing on sparse, higher-order models.

### How questions are phrased

![Top question openings](docs/question_openings.svg)

Quora questions follow a small set of templates: the **top 10 two-word openings start 49.5%** of all questions, and *"what is the"* alone starts 8.64%.

### Next-word suggestions

| Input               | Bigram top 3                       | Trigram top 3                        |
|---------------------|------------------------------------|--------------------------------------|
| `what is the`       | best, most, difference             | best, difference, most               |
| `how do i`          | get, do, am                        | get, make, find                      |
| `which is the best` | way, ways, book                    | way, ways, book                      |

The trigram model uses two words of context, so for *"how do i"* it suggests real action verbs (*get, make, find*) where the bigram only sees *"i"*.

---

## How it works

```mermaid
flowchart LR
    A[QQP Parquet files] --> B[Load question1 + question2]
    B --> C[Sample 100K train / 10K held-out<br/>seed 42]
    C --> D[Clean + tokenise<br/>keep '?' as a token]
    D --> E[Build vocabulary<br/>min freq 2 → &lt;unk&gt;]
    E --> F[Count n-grams with<br/>&lt;s&gt; padding + &lt;/s&gt;]
    F --> G[Laplace smoothing]
    G --> H[Evaluate: perplexity +<br/>next-word accuracy]
    G --> I[Question Pattern Explorer:<br/>openings + next-word suggestions]
```

1. **Preprocessing:** lowercase, remove URLs, tokenise with a regex that keeps contractions (*what's*) and keeps `?` as its own token, because it usually ends a question.
2. **Vocabulary:** words seen fewer than 2 times become `<unk>`, so unseen words in the test set can still be scored.
3. **Padding:** each question gets `n-1` start tokens `<s>` and one end token `</s>`, so the model learns how questions *begin* and *end*.
4. **Laplace smoothing:** `P(w | context) = (C(context, w) + 1) / (C(context) + V)`, so no sequence gets zero probability.
5. **Evaluation:**
   - **Perplexity:** `exp(-(1/N) Σ log P(w | history))` over held-out questions.
   - **Next-word accuracy:** whether the most likely next word matches the real one.
6. **Question Pattern Explorer:** an interactive console tool. Type a partial question and see the top 5 next words from each model.

---

## Project structure

| File                   | Role |
|------------------------|------|
| `main.py`              | Runs the full pipeline end to end |
| `data_loader.py`       | Reads the QQP Parquet files |
| `preprocessing.py`     | Cleans and tokenises questions |
| `ngram_model.py`       | `NGramLanguageModel`: training, `<unk>` handling, Laplace probability, perplexity, prediction |
| `evaluation.py`        | Perplexity and next-word accuracy on held-out questions |
| `question_explorer.py` | Frequent openings, smoothing demo, interactive next-word prediction |
| `visualization.py`     | Generates the result charts into `results/charts/` |
| `results/`             | Saved results from the run reported above |

---

## Run it

```bash
git clone https://github.com/pratik-surya02/question-pattern-language-model.git
cd question-pattern-language-model
pip install -r requirements.txt
```

Download the QQP files from [Hugging Face (nyu-mll/glue, qqp)](https://huggingface.co/datasets/nyu-mll/glue/tree/main/qqp) into `data/`:

```
data/train-00000-of-00001.parquet
data/validation-00000-of-00001.parquet
```

Then run:

```bash
python main.py
```

Results are written to `results/`, with charts in `results/charts/`.

---

## Limitations and next steps

- **Smoothing:** replace add-one with add-k, interpolation or Kneser-Ney to fix the trigram's perplexity.
- **Scale:** train on all 727K training questions instead of a 100K sample.
- **Meaning:** n-grams can't tell that *"How do I lose weight?"* and *"What is the best way to reduce weight?"* are duplicates. In the full system this model is paired with semantic-similarity models.

## Dataset

Quora Question Pairs, as distributed in the [GLUE benchmark](https://gluebenchmark.com/) (Iyer, Dandekar & Csernai, 2017; Wang et al., 2019). Used for non-commercial, educational purposes.

---

**Author:** Pratik Surya · [LinkedIn](https://linkedin.com/in/pratik-surya02) · [GitHub](https://github.com/pratik-surya02)
