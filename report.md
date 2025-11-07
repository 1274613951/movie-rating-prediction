Yiheng Feng
A0U9F88
yihengfeng@ucsb.edu


For this project, I experimented with several feature combinations to understand how different attributes influence the performance of the Naive Bayes classifier.

**Selected features:**
- `user_id`
- `item_id`
- `user_gender`
- `user_occupation`
- `user_age` (converted into categorical bins)

The `user_age` field was originally numeric, so I discretized it into five bins: `<=17`, `18–24`, `25–34`, `35–44`, and `45+`.  
After adding this feature, the accuracy increased from **0.591 → 0.595**, showing that user age provides useful information about rating preferences.

I also tested adding **movie_genres** features (19 binary indicators such as Action, Comedy, Drama, Romance, Sci-Fi).  
However, the accuracy dropped from **0.595 → 0.576**, likely because:
1. Naive Bayes assumes feature independence, but genres are often correlated.
2. Adding many sparse binary features increased noise.

After keeping only several main genres (Action, Comedy, Drama, Romance, Sci-Fi), accuracy slightly improved to **0.578**, but it was still lower than without genres.  
Therefore, I decided to remove genre features entirely and keep only the user- and item-related features, which gave the most stable and interpretable results.

### Naive Bayes Implementation and Results

I implemented the Naive Bayes classifier from scratch in Python, without using scikit-learn.  
For each rating \( r \in \{1,2,3,4,5\} \), the model computes:

\[
P(r \mid x) \propto P(r) \prod_i P(f_i = v_i \mid r)
\]

where \( P(r) \) is the prior probability of each rating, and  
\( P(f_i = v_i \mid r) \) is the conditional probability of each feature value given the rating.  
Laplace smoothing (+1) was applied to avoid zero probabilities.

During prediction, the model multiplies these probabilities for each possible rating and selects the one with the highest result.  

**Accuracy results:**
| Feature set | Accuracy |
|--------------|-----------|
| Baseline (no age, no genres) | 0.591 |
| + user_age | 0.595 |
| + all genres | 0.576 |
| + main genres only | 0.578 |
| Final (remove genres) | **0.595** |

The final model balances simplicity and predictive performance.  
It demonstrates that demographic features such as gender, occupation, and age are informative, while adding many sparse or correlated features like genres can reduce accuracy.