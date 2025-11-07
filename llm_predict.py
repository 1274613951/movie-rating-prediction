import json
import sys
import time
from openai import OpenAI

# run with: python llm_predict.py train.json val.json
# need: export OPENAI_API_KEY="your_api_key"
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def build_prompt(d):
    title = d.get("movie_title", f"Movie {d['item_id']}")
    description = d.get("movie_description", "")
    genres_dict = d.get("movie_genres", {})
    genres = ", ".join([g for g, v in genres_dict.items() if v == 1]) or "Unknown"
    user_review = d.get("user_review", "")

    return f"""
Predict the rating (1-5) this user would give to the movie.

User:
- age group: {d['user_age']}
- gender: {d['user_gender']}
- occupation: {d['user_occupation']}

Movie:
- title: {title}
- genres: {genres}
- description: {description}

User's past review (if available):
{user_review}

Output only one number between 1 and 5.
""".strip()

def get_prediction(prompt, model="gpt-4o"):
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
            )
            text = r.choices[0].message.content.strip()
            for ch in text:
                if ch in "12345":
                    return int(ch)
            return 3
        except Exception as e:
            print("error:", e)
            time.sleep(2)
    return 3

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python llm_predict.py train.json val.json")
        sys.exit(1)

    train_path = sys.argv[1]
    val_path = sys.argv[2]

    with open(val_path) as f:
        data_v = json.load(f)

    preds = []
    for i, d in enumerate(data_v):
        p = build_prompt(d)
        rating = get_prediction(p)
        preds.append(rating)
        print(f"{i+1}/{len(data_v)} -> {rating}")
        time.sleep(0.3)  # avoid rate limit

    with open("llm_predictions.json", "w") as f:
        json.dump(preds, f)
    print("done. saved to llm_predictions.json")