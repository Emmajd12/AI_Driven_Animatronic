# Lightweight Chatbot Response Classifier

This project trains a lightweight Python chatbot model that:
1. classifies user input into a conversational category
2. selects the best predefined response
3. returns a confidence score
4. avoids repeating the same response too often in live chat

## Final architecture

The final selected architecture is a **hybrid pipeline**:

- **Category model:** TF-IDF + LinearSVC
- **Response model:** TF-IDF + cosine-similarity retrieval over top-k nearest examples, with:
  - category guidance
  - repetition penalty
  - engagement bonus

This was selected because it is lightweight, fast on CPU, and easier to extend than a single fixed response classifier.

## Folder structure

```text
chatbot_classifier_project/
├── main.py
├── config.py
├── requirements.txt
├── README.md
├── data/
│   ├── dataset2.csv
│   └── dataset2_key.csv
├── saved_models/
├── outputs/
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── preprocessing.py
    ├── models.py
    ├── evaluation.py
    └── utils.py
```

## Setup

Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
```

## Commands

### 1. Train and evaluate
```bash
python main.py train
```

### 2. Print saved metrics
```bash
python main.py evaluate
```

### 3. Predict one input
```bash
python main.py predict --text "hello there"
```

### 4. Start interactive chat
```bash
python main.py chat
```

### 5. Run animatronic cat mode
```bash
python main.py animatronic-predict --text "hello there"
python main.py animatronic-chat
python main.py serial-ports
```

For the easiest hardware chat, run `python main.py animatronic-chat` once. Then type what you want to say at the `You:` prompt and press Enter. Type `quit` to stop.

The animatronic integration keeps `main.py` as a thin script runner. Hardware setup, mock mode, live mouth sync, Arduino serial protocol, and calibration notes are documented in `docs/animatronic_cat.md`.

## Why this architecture was chosen

### Baseline approach
The baseline model directly predicts `response_id` using:
- TF-IDF
- LinearSVC

This is simple and fast, but it has a weakness: adding a new response later means adding a new class and retraining the whole classifier.

### Final selected approach
The final model still learns from your labeled dataset, but the response step is based on **retrieving similar examples** instead of only using one fixed multiclass classifier.

That helps because adding new examples later is easy:
- add more rows to `dataset2.csv`
- rerun training
- the model re-indexes the example memory quickly

This is much easier than building a heavier neural model.

## Preprocessing steps

The program applies the following preprocessing:

1. **Lowercasing**  
   Reduces duplicate vocabulary such as `Hello`, `hello`, and `HELLO`.

2. **Punctuation signal capture**  
   Before punctuation is removed, the model records whether the input had:
   - a question mark
   - an exclamation point

   These matter because they often signal:
   - a question
   - excitement or emphasis

3. **Punctuation removal**  
   Simplifies the vocabulary by removing commas, apostrophes, and other punctuation that usually do not need their own features in a small classical NLP model.

4. **Tokenization**  
   Splits the cleaned text into words so the vectorizer can count word and phrase patterns.

5. **Bigram features**  
   The TF-IDF vectorizer uses 1-grams and 2-grams, which lets the model learn phrases such as:
   - `how are`
   - `good job`
   - `tell me`

## Evaluation

The dataset is split 90/10 into:
- training set
- testing set

The split is stratified by `response_id` so every response class is represented in both sets.

The project reports:
- accuracy
- macro precision
- macro recall
- macro F1
- weighted precision
- weighted recall
- weighted F1

The hybrid model also reports:
- top-3 accuracy for response selection

## Recommendation for adding new responses

Best practice:
1. add the new `response_id` and response text to `dataset2_key.csv`
2. add several example user inputs mapped to that new `response_id` in `dataset2.csv`
3. rerun `python main.py train`

Because the final model is retrieval-based, this update is fast and practical on a normal laptop.

## Important dataset note

The `other` category has very few examples, so it will likely be less reliable than the larger categories.  
If you want better performance, expand the smallest categories first.
