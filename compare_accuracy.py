import json

# load validation data
with open("validation.json") as f:
    val = json.load(f)
true_labels = [d["rating"] for d in val]

# load NB predictions
with open("nb_predictions.json") as f:
    nb_preds = json.load(f)

# load LLM predictions
with open("llm_predictions.json") as f:
    llm_preds = json.load(f)

# sanity check
assert len(true_labels) == len(nb_preds) == len(llm_preds)

# compute accuracies
def accuracy(preds, labels):
    correct = sum(p == t for p, t in zip(preds, labels))
    return correct / len(labels)

nb_acc = accuracy(nb_preds, true_labels)
llm_acc = accuracy(llm_preds, true_labels)

print(f"Naive Bayes Accuracy: {nb_acc:.4f}")
print(f"LLM Accuracy: {llm_acc:.4f}")
print(f"Improvement: {(llm_acc - nb_acc) * 100:.2f}%")