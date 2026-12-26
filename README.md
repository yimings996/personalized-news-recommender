# Personalized News Recommender

This recommender turns a reader’s click history into a ranked feed of five news stories. It learns which articles fit the reader’s interests and lets you set how many different topics the feed should cover.

[Explore the notebook](recommender.ipynb) · [Run locally](#run-locally) · [View ranking tests](test_ranking.py)

## How the system builds a feed

1. **Represent each story.** MiniLM encodes the title and abstract as a 384-dimensional vector. This lets the system score new articles even before anyone clicks them.
2. **Build a reader profile.** The system averages the vectors of up to 20 recently clicked stories. Each new visit can use an updated history.
3. **Rank candidates.** A feature-based matrix factorization model trained on Microsoft’s MIND-small click logs maps the reader and each candidate article into a shared 32-dimensional space. Their dot product gives the relevance score.
4. **Select five stories.** An integer linear program selects the five articles with the highest combined score that meet the topic requirement. The system then orders those stories by relevance.

The topic setting works independently of the trained ranker. Set the minimum to one for the five highest-scoring stories, or five for a different topic in every slot. You can change this setting without retraining.

## Personalize a feed with your own ratings

Readers can also build a profile by marking articles they would read with a 1 and articles they would skip with a 0. The notebook uses ridge regression to learn a separate preference vector for each reader while keeping the trained article encoder fixed. It then scores a fresh set of stories for that reader.

The demo used 112 articles across 13 categories. One reader’s top five covered three topics. With a five-topic minimum, an NBA Cup guide and a winter travel story replaced two recipes. The other three stories stayed in the feed.

## Run locally

Use Python 3.11 or 3.12. The first run downloads [MIND-small](https://huggingface.co/datasets/Recommenders/MIND) and [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). A GPU helps with embedding.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
jupyter lab recommender.ipynb
```

Run the notebook in order. The default uses 4,000 training impressions, 500 evaluation impressions and up to 300 candidate pools. Set `LONG_RUN = True` for the full MIND run.

### Add your own ratings

Steps 7–9 fit a ridge regression vector per reader and evaluate it by leaving out one rating at a time. Step 12 compares personalized feeds. These steps skip automatically without local files.

| Local file | Required columns |
|---|---|
| data/ratings.csv | rater, title, abstract, category, label |
| data/fresh.csv | title, abstract, category |

Use anonymous reader IDs and binary labels with both classes represented. Provide at least five distinct categories for the five-topic demo. Keep notebook outputs clear before committing.

## Evaluation

On 20,000 held-out MIND impressions, the ranker achieved **0.326 NDCG@5**, compared with 0.245 for popularity and 0.223 for random ranking.

Across 3,000 candidate pools that supported all four settings, raising the topic minimum from one to four increased average coverage from 3.57 to 4.17 topics. NDCG@5 moved from 0.275 to 0.264. [View the diversity results](diversity.png).

The personal profiles scored 0.668 pooled AUC in leave-one-out evaluation, compared with 0.585 for text similarity. Of the 159 labels, 50 were AI estimates. The repository excludes private data. The evaluation did not directly measure which feeds readers preferred.
