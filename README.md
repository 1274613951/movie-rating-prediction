# Movie Rating Prediction

This project explores movie rating prediction using both traditional probabilistic methods and large language models (LLMs).  
Developed as part of **CS165A: Artificial Intelligence (Fall 2025)** at UCSB.

---

## Overview

The goal of this project is to predict movie ratings (1–5 stars) from user demographic information and movie features.  
Two approaches were implemented and compared:

1. **Naive Bayes Classifier** — a classic probabilistic model trained on categorical features such as user age, gender, and occupation.  
2. **GPT-4o LLM Predictor** — an exploratory approach using OpenAI’s GPT-4o model to predict ratings via structured prompts and few-shot reasoning.

---

## Models

### Naive Bayes Classifier
- Trains on feature frequencies from the training dataset.
- Estimates priors and conditional probabilities for each feature–rating pair.
- Implements Laplace smoothing to handle unseen values.
- Outputs predicted ratings for the validation dataset.

### GPT-4o LLM Predictor
- Uses the OpenAI API and prompt engineering techniques (zero-shot and few-shot) to generate predictions.
- Converts each validation sample into a structured natural-language prompt.
- Returns a numeric rating (1–5) for each example.

---

## Results

| Model | Validation Accuracy |
|--------|----------------------|
| Naive Bayes | 0.595 |
| GPT-4o LLM | 0.502 |

Performance differences were within approximately 10%, depending on prompt design and available feature context.  
While the LLM did not outperform the Naive Bayes baseline, it demonstrated interesting behavior and variability under different prompting strategies.

---

## Usage

### 1. Environment Setup
```bash
pip install openai
export OPENAI_API_KEY="your_openai_key_here"
