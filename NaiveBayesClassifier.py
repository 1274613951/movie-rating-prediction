import json
import sys
import math

def load_data(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def process_age(data):
    for d in data:
        age = d["user_age"]
        if age <= 17:
            d["user_age"] = "<=17"
        elif age <= 24:
            d["user_age"] = "18-24"
        elif age <= 34:
            d["user_age"] = "25-34"
        elif age <= 44:
            d["user_age"] = "35-44"
        else:
            d["user_age"] = "45+"
    return data


def train(data, features):
    p = {}
    c = {}

    total = len(data)
    r_count = {}
    for d in data:
        r = d['rating']
        if r not in r_count:
            r_count[r] = 0
        r_count[r] += 1

    for r in r_count:
        p[r] = r_count[r] / total

    for f in features:
        c[f] = {}

    for d in data:
        r = d['rating']
        for f in features:
            v = d[f]
            if r not in c[f]:
                c[f][r] = {}
            if v not in c[f][r]:
                c[f][r][v] = 0
            c[f][r][v] += 1

    for f in features:
        for r in c[f]:
            total_r = sum(c[f][r].values())
            k = len(c[f][r]) 
            for v in c[f][r]:
                c[f][r][v] = (c[f][r][v] + 1) / (total_r + k)

    return p, c


def predict(d, priors, conds, features):
    best_r = None
    best_prob = -1
    for r in priors:
        prob = priors[r]
        for f in features:
            v = d[f]
            if r in conds[f] and v in conds[f][r]:
                prob *= conds[f][r][v]
            else:
                prob *= 1e-6
        if prob > best_prob:
            best_prob = prob
            best_r = r
    return best_r

def evaluate(val_data, priors, conds, features):
    correct = 0
    for d in val_data:
        pred = predict(d, priors, conds, features)
        if pred == d["rating"]:
            correct += 1
    acc = correct / len(val_data)
    print("Accuracy:", acc)


if __name__ == "__main__":
    train_path = sys.argv[1]
    val_path = sys.argv[2]

    data_t = load_data(train_path)
    data_v = load_data(val_path)

    data_t = process_age(data_t)
    data_v = process_age(data_v)

    features = ["user_id", "item_id", "user_gender", "user_occupation", "user_age"]

    priors, conds = train(data_t, features)

    for d in data_v:
        pred = predict(d, priors, conds, features)
        print(pred)
    
    predictions = []
    for d in data_v:
        pred = predict(d, priors, conds, features)
        predictions.append(pred)

    with open("nb_predictions.json", "w") as f:
        json.dump(predictions, f)