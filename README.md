# ads-tech: ETL + GNN-based Ad Revenue Recommender

This repo contains:

1. A **dbt + BigQuery** ELT pipeline that creates:
   - `stg_raw_events` – cleaned event stream  
   - `dim_users` – user dimension  
   - `f_sessions` – session-level fact table  
   - `f_events_agg` – daily event aggregates  

2. A prototype **GNN-based recommendation model** that learns which ads
   (creatives) are likely to generate higher ad performance (CTR / revenue proxy)
   for a player, given their historical behaviour and context.

The goal is to simulate a realistic **ads-tech stack**:

- ETL with dbt → BigQuery warehouse  
- Graph-based ML model to recommend creatives that maximize expected revenue  

---

## 1. Data model (BigQuery)

All dbt models live in:

- Project: `able-balm-454718-n8`  
- Dataset: `ryoji_wh_demos`

Key tables:

- **`stg_raw_events`**  
  Simplified columns:  
  ```
  unique_id,
  event_date,
  event_ts,
  event_name,
  user_id,
  platform,
  country,
  continent,
  sub_continent,
  key,
  string_value,
  int_value,
  double_value
  ```
f_sessions
Simplified columns:
```
session_id,
user_id,
session_start_ts,
session_end_ts,
session_duration_seconds,
event_count,
ad_show_attempts,
ad_impressions,
level_start_count,
level_end_count
dim_users
```
Columns:

```
user_id,
platform,
country,
continent,
sub_continent
```
## 2. Graph design: nodes and edges
All the raw information lives in the same tables (stg_raw_events, f_sessions) —
but we reorganize it into a graph:

Nodes = entities that exist over time

Edges = interactions/events between those entities

 ### 2.1. Node types (v1 implementation)
For the initial version, we use two node types.

(a) Player nodes (player)
One node per user_id.

A player node is not a single event. It represents “this player across all time”
and carries aggregated behaviour + static profile.

From f_sessions (aggregated per user_id):

mean_session_duration

mean_event_count

mean_ad_impressions

mean_ad_show_attempts

n_sessions

From dim_users (one-hot encoded):

platform

continent

So a player node feature vector looks roughly like:

[mean_session_duration, mean_event_count, ..., one_hot(platform), one_hot(continent)]

Platform and location are therefore features on the player node,
not separate nodes in this version.

(b) Creative nodes (creative)
One node per creative_id, derived from the string_value of ad_impression events:
```
creative_id = cleaned string_value (or UNKNOWN_CREATIVE)
```
Each creative node aggregates its overall performance:

- total_impressions

- mean_session_ctr (average session CTR for sessions where it appeared)

- mean_session_duration (sessions where it was shown)

So a creative node feature vector might look like:
```
[total_impressions, mean_session_ctr, mean_session_duration]
You can think of this as “how strong is this creative globally?”.
```

### 2.2. Edge type (events between nodes)
We use one main edge type.

(c) Player → Creative edges (("player", "viewed", "creative"))
Each row of edge_df corresponds to one ad_impression event:

- player_id → maps to a player node

- creative_id → maps to a creative node

- label → supervision signal (proxy for revenue)

- edge features → short-term context of that impression

In this v1, the label is a session-level CTR, attached to each impression in the session:
```
session_ctr = ad_impressions / max(1, ad_show_attempts)
```
Example edge features:

- feat_edge_session_duration – how long the session was

- feat_edge_ad_show_attempts – how many times we tried to show an ad in that session

So:

- An ad_impression event is an edge, not a node.

- Nodes = longer-lived entities: “this player overall”, “this creative overall”.

- Edges = specific showings of that creative to that player, with context.

### 2.3. Where do game levels fit?
Right now, game levels are not explicit nodes. Instead, their influence is (in v1):

Indirectly encoded in session aggregates:
Sessions with more level_start / level_end events tend to be longer,
with different ad patterns.

Those differences show up in:

- Player node features (average behaviour)

- Edge features (session duration, attempts, impressions)

For a v2 extension, you could:

- Parse a level_id from stg_raw_events.key / string_value.

Create a level node type:

- Features: average session duration, difficulty bucket, average ad_impressions at that level, etc.

Add edges:

- ("player", "played", "level")

- ("level", "shows", "creative") (or similar)

The graph becomes richer, but v1 keeps it minimal
so it’s easy to run on a Mac M3 with 8 GB RAM.

## 3. How GNN relates to MAB and RL

Rough mental model:

- MAB / RL = decision-making logic
They decide which ad to show next, trading off exploration vs exploitation,
or optimizing long-term reward.

- GNN = representation / scoring function
It produces a score or expected reward for each (player, creative, context) triple,
using graph structure and features.

You can use them together:

GNN gives a function:
```
f(s, a) ≈ E[r | state = s, action = a]
MAB / RL use f inside their policy to choose ads.
```
### 3.1. “Direct MAB/RL” without GNN
If you apply a plain bandit directly:

Each creative becomes an arm.

You keep:

- Counts of impressions per creative.

- Sum of rewards per creative.

- You pick creatives using:

- ε-greedy

- UCB

- Thompson Sampling

…

This can work, but:

- No differentiation between players

- The same creative is treated the same whether the player is:

- On Android vs iOS

- In Japan vs Brazil

- A heavy player vs a new player

- No generalization across creatives

Each creative learns its reward curve independently.
If a new creative launches, you start from zero again.

You can move to contextual bandits or deep RL, where you use features
(player, time of day, etc.) — but you still need a good way to represent
players & creatives.

### 3.2. What the GNN adds on top
The GNN is a feature learner that:

Takes raw features + graph structure (who saw what).

Learns embeddings for players and creatives:

Players close in embedding space behave similarly.

Creatives close in embedding space perform similarly.

Benefits vs “direct” MAB/RL with naive features:

Better use of structure / similarity

A creative that no one has seen before but is similar (metadata, campaign, early interactions) to an existing creative:

Will get a similar embedding → similar predicted reward.

So the model can generalize to new creatives and new players faster.

Differentiation between players

Two players with different histories (platform, continent, level of engagement)
will end up with different embeddings.

The GNN score f(s, a) is player-specific, not just “global CTR per creative”.

Plug-and-play with bandits/RL

You can plug the GNN score into:

A contextual bandit, where context includes player embedding + creative embedding.

An RL policy that uses those embeddings as state/action features.

The decision logic (MAB/RL) focuses on exploration strategy and long-term planning,
while the GNN focuses on modelling reward.

### 3.3. When GNN is better than direct MAB/RL
GNN tends to help when:

Data is sparse and heterogeneous:
Many creatives, many players, but each pair (player, creative) has few observations.

Cold-start is important:
New creatives or new players need reasonable recommendations quickly.

You have meaningful structure:

“Players who watch these creatives also tend to like those creatives”.

Geography / platform / level patterns.

In these cases, GNN learns shared structure rather than treating every arm/player
as completely independent.

### 3.4. When GNN is similar to direct MAB/RL
If:

The environment is simple.

Each creative behaves roughly the same for everyone.

Or you only care about global CTR of each creative.

Then:

A simple non-contextual bandit (one arm per creative) can perform similarly.

The GNN doesn’t have much extra structure to exploit; it mostly learns
“global CTR per creative”, which the bandit can estimate directly from counts.

In interviews, you can say:

“In the limit where all users look identical and creatives are independent,
a bandit with per-creative rewards is enough; a GNN doesn’t add much.”

### 3.5. When GNN can be worse
There are also cases where the GNN is overkill or even harmful:

Very small data:
The GNN has many parameters and can overfit.
A simple bandit or logistic regression can outperform.

Heavy operational constraints:
GNN training and inference are more expensive.
On-device or ultra-low-latency settings might prefer lightweight models.

Mis-specified graph / bad features:
If your graph is noisy or features are wrong, the GNN can learn the wrong inductive bias.
A simple MAB with unbiased reward estimates might be more robust.

Honest takeaway:

GNN is not “better than MAB/RL” in general.

GNN is a representation model that can significantly improve the reward prediction
part when you have graph-structured data.

MAB/RL are policy/decision frameworks.

The best system often uses both: GNN for scoring and MAB/RL for exploration and control.

### 3.6. Example: using GNN inside a contextual bandit
Conceptually, for each request:

Use the GNN to compute:
```
player_emb = embedding(player)
creative_emb = embedding(creative)
score = f(player_emb, creative_emb)  # for each candidate creative
```
Treat score as the predicted reward in a contextual bandit:

Context = concatenation of player_emb + creative_emb.

Arm = creative.

Use UCB / Thompson Sampling on top of these scores to decide which ad to show.

Pseudo-code:

1) Get embeddings and scores from GNN
python
Copiar código
scores = model.predict_player_creative_edges(player_emb, creative_embs)
2) Combine GNN scores with bandit uncertainty (e.g. UCB)
python
Copiar código
ucb_values = scores + alpha * bandit_uncertainty(creative_id)
3) Choose ad
python
Copiar código
chosen_creative = argmax(ucb_values)
This lets you combine:

GNN’s ability to generalize / personalize, with

Bandit’s ability to explore and avoid over-committing too early.

## 4. Hidden features (embeddings) learned by the GNN
All the features above (platform, continent, CTR, durations, etc.) are explicit input features.

The GNN then builds hidden (latent) features by:

Initializing node representations with these explicit feature vectors.

Doing message passing:

Each player updates its embedding by aggregating messages from the creatives it has seen.

Each creative updates its embedding by aggregating messages from players that saw it.

After a few layers, each node’s embedding encodes
“where it lives in the global player–creative interaction space”.

These embeddings capture hidden structure that’s not obvious from raw columns, e.g.:

“Players who binge levels quickly and tolerate many ads”

“Creatives that work mid-session but not late”

“Regions with specific sensitivity to ad load”

## 5. Training / evaluation summary
Train/val split:

80% of edges = training

20% of edges = validation

Loss function:

MSE (Mean Squared Error) on the edge labels (session_ctr).

Metrics:

MSE

RMSE (square root of MSE)

R² (coefficient of determination)

Later you can add ranking metrics for recommender-style evaluation:

HitRate@K

NDCG@K

## 6. How to run (local, Mac M3, 8 GB)
### 6.1. Install dependencies
```
python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements-ml.txt
```

### 6.2. Authenticate to BigQuery
```
export GOOGLE_APPLICATION_CREDENTIALS="include/gcp-dbt-sa.json"
export GCP_PROJECT="able-balm-454718-n8"
```
### 6.3. Ensure dbt models are built
```
dbt run --profiles-dir include
```
### 6.4. Train the GNN
```
python -m include.gnn_ads.train_gnn
```
This will:

Load data from BigQuery.

Build the graph (with up to MAX_EDGES edges).

Train for epochs epochs.

Print train/val RMSE and R².

Save the model and metadata to:

./gnn_models/ads_gnn.pt

./gnn_models/metadata.pkl

./gnn_models/hparams.json

(Optionally, you can also train the MAB baseline and GNN+MAB hybrid using
train_mab.py and train_hybrid.py, but the core flow above is GNN-only.)

## 7. Get recommendations for a player
After training the GNN:
```
python -m include.gnn_ads.recommend_ads \
  --player_id SOME_USER_ID \
  --top_k 10
```
You’ll get a list of creative_id + score, which you can interpret as:

Higher score → higher predicted CTR / revenue proxy.

There are also modes for:

--mode mab – MAB-only baseline (global CTR per creative).

--mode hybrid – hybrid GNN + MAB score.

## 8. Model artefacts: local vs GCS
By default, train_gnn.py:

Saves checkpoints locally to:

./gnn_models/ads_gnn.pt
There is a commented-out example showing how to upload the model to
Google Cloud Storage using google-cloud-storage.
You can enable that later when you have a bucket and permissions set up.