# Semantic Cache for LLM Applications

A lightweight semantic caching system that reduces redundant LLM API calls by identifying semantically similar user queries and reusing previously generated responses.

## Overview

LLM applications often receive repeated or semantically similar questions. Sending every request to an LLM increases response latency and API usage.

This project implements a semantic caching layer that uses sentence embeddings and cosine similarity to determine whether an incoming query can be answered using an existing cached response.

If a sufficiently similar query exists, the cached answer is returned. Otherwise, the query is sent to the Groq LLM API, and the generated response is stored for future reuse.

## Real-World Use Cases

Semantic caching can be useful in commercial applications that rely on LLM-powered chatbots and AI assistants.

For example, consider an e-commerce platform where customers frequently ask questions such as:

- "What is your return policy?"
- "Can I return a product after purchasing it?"
- "How many days do I have to return an order?"

Although phrased differently, these questions may require the same underlying information.

Without semantic caching, each request may trigger a separate LLM API call. With semantic caching, the system can recognize semantically similar queries and reuse a previously generated response, provided the cached answer adequately addresses the new question.

Other potential use cases include:

- **Customer Support Chatbots:** Reusing responses to frequently asked questions about refunds, delivery, account management and support policies.
- **Banking and Fintech Assistants:** Handling repeated general queries about transaction processes, account features and service information.
- **Educational Platforms:** Answering recurring questions about concepts, courses and learning resources.
- **Travel and Booking Applications:** Reusing responses to common questions about booking procedures, cancellation policies and service details.
- **SaaS Applications:** Reducing repeated LLM requests in AI-powered product support and documentation assistants.

**Important consideration:** Semantic similarity alone does not guarantee that two questions have the same intent. Commercial applications should account for context, user-specific information, policy changes and answer validity before reusing cached responses.

## How It Works

1. The user submits a question.
2. Sentence Transformers converts the question into an embedding.
3. The system retrieves existing cache entries from SQLite.
4. Cosine similarity is calculated between the incoming query and stored question embeddings.
5. The highest similarity score is compared against a configurable threshold.
6. If the score exceeds the threshold, the system returns the cached answer (**Cache Hit**).
7. Otherwise, it calls the Groq API, returns the generated answer and stores the new question, answer and embedding (**Cache Miss**).

## Architecture

```text
             User Query
                 |
                 v
         Generate Embedding
                 |
                 v
        Retrieve Cache Entries
                 |
                 v
       Calculate Cosine Similarity
                 |
                 v
       Find Highest Similarity
                 |
                 v
        Compare with Threshold
                 |
          +------+------+
          |             |
       HIT             MISS
          |             |
          v             v
    Return Cached    Call Groq LLM
       Answer             |
                          v
                    Generate Answer
                          |
                          v
                    Store in SQLite
                          |
                          v
                    Return Answer
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Sentence Transformers | Generating semantic embeddings |
| all-MiniLM-L6-v2 | Sentence embedding model |
| sentence_transformers.util.cos_sim | Cosine similarity calculation |
| NumPy | Embedding processing and storage |
| SQLite | Persistent cache storage |
| Groq API | LLM response generation |

## Key Features

- **Semantic matching:** Identifies similar queries rather than relying only on exact text matching.
- **Configurable threshold:** Controls how similar two queries must be to qualify for a cache hit.
- **Persistent storage:** Stores questions, answers and embeddings in SQLite.
- **Dynamic cache population:** New entries are added when the system encounters a cache miss.
- **Latency tracking:** Measures individual query response times and average hit/miss latency.
- **Benchmark evaluation:** Uses a separate, fixed dataset to evaluate cache classification quality.

## Cache Configuration

The initial similarity threshold was set to `0.60`.

After testing different thresholds against the benchmark dataset, `0.65` was selected for the initial evaluation.

The threshold determines the cache decision:

- Similarity > 0.65: Cache Hit
- Similarity ≤ 0.65: Cache Miss

A higher threshold makes matching more selective, while a lower threshold allows more queries to reuse cached responses.

The selected threshold is specific to the current benchmark dataset and may need further tuning for different applications.

## Evaluation Methodology

A separate evaluation setup was created to test the cache without modifying the production cache or making additional LLM API calls.

### Dataset

The evaluation dataset consists of:

- 11 unique seed cache entries.
- 25 benchmark queries.
- Manually assigned expected HIT/MISS labels.

The benchmark includes:
- Exact repeated questions.
- Semantic paraphrases.
- Related but different concepts.
- Unrelated questions.
- Queries designed to test false-positive matching.

Every benchmark query is compared against the same fixed set of 11 seed cache entries.

The evaluator does not call Groq or insert new cache entries during testing.

### Classification Metrics

At a similarity threshold of 0.65:

| Metric | Result |
|---|---:|
| True Positives (TP) | 12 |
| True Negatives (TN) | 9 |
| False Positives (FP) | 4 |
| False Negatives (FN) | 0 |

### Evaluation Results

| Metric | Result |
|---|---:|
| Precision | 75% |
| Recall | 100% |
| Accuracy | 84% |
| F1 Score | 85.71% |

**Interpretation:**

- Precision of 75% indicates that 75% of predicted cache hits were expected hits in this benchmark.
- Recall of 100% indicates that all expected hits were identified.
- Accuracy of 84% indicates that 84% of all benchmark classifications were correct.
- F1 Score of 85.71% represents the balance between precision and recall.

These results measure HIT/MISS classification against manually assigned labels. They do not independently establish that every returned cached answer fully satisfies the incoming query.

## Performance Evaluation

The production application was tested with 21 queries, including 11 cache hits and 10 cache misses.

| Performance Metric | Result |
|---|---:|
| Total Queries | 21 |
| Cache Hits | 11 |
| Cache Misses | 10 |
| Cache Hit Rate | 52.38% |
| Average Hit Latency | 0.0337 seconds |
| Average Miss Latency | 0.7959 seconds |
| Latency Improvement | 95.76% |

### Performance Observations

- Cache hits returned responses in approximately 33.7 milliseconds on average.
- Cache misses took approximately 795.9 milliseconds on average.
- Cache hits were approximately 23.6 times faster than cache misses.
- 11 out of 21 requests avoided an LLM API call.

Latency improvement is calculated by comparing average cache-hit latency against average cache-miss latency:

\[
\text{Improvement} =
\frac{\text{Miss Latency}-\text{Hit Latency}}
{\text{Miss Latency}}\times 100
\]

The observed improvement was 95.76%.

These are measurements from the tested environment and query set, not guaranteed performance figures for every deployment.

## Project Structure

```text
semantic-cache/
│
├── semantic_cache.py
│   └── Main semantic caching application
│
├── evaluate_cache.py
│   └── Benchmark evaluation and similarity matching
│
├── evaluation.db
│   └── Seed cache and benchmark query dataset
│
├── semantic_cache.db
│   └── Persistent production cache
│
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone <https://github.com/riddhimacodes17/semantic-cache.git>
cd semantic-cache
```

### 2. Install dependencies

```bash
pip install sentence-transformers numpy groq
```


### 3. Configure the Groq API key

Obtain a Groq API key and configure it using the environment variable or configuration method expected by your application.


### 4. Run the application

```bash
python semantic_cache.py
```

### 5. Run the benchmark evaluator

```bash
python evaluate_cache.py
```

The evaluation database must be initialized with the benchmark dataset before running the evaluator.

## Limitations and Future Improvements

Current limitations:

- Similarity-based matching can produce false positives when two questions are related but require different answers.
- The benchmark contains only 25 manually labelled queries, so results may not generalize to larger or more diverse datasets.
- The selected similarity threshold is specific to the current dataset.
- The current implementation compares queries against stored cache entries, which may become less efficient as the cache grows.
- Cached answers are reused without a separate answer-quality verification stage.

Potential improvements:

- Expose the caching functionality as a reusable FastAPI service.
- Add larger and more diverse benchmark datasets.
- Explore scalable vector search for larger cache collections.
- Introduce cache expiration and invalidation strategies.
- Evaluate different embedding models and similarity thresholds.
- Improve answer relevance validation to reduce incorrect cache hits.

## Learning Outcomes

Through this project, I explored:

- Semantic embeddings and vector representations.
- Cosine similarity and semantic matching.
- Persistent storage of embeddings using SQLite and NumPy.
- Integration of an external LLM API.
- Cache-hit and cache-miss handling.
- Performance measurement and latency analysis.
- Benchmark design, confusion matrices and classification metrics.
- Threshold selection and evaluation trade-offs.

## Screenshots
![performance metrics](<PerformanceMetrics.png>)
![performance metrics](<PerformanceSummary.png>)
![semantic cache](<semantic_cache.png>)

---

**Built as a hands-on exploration of semantic caching, embedding-based retrieval and performance optimization in LLM-powered applications.**
