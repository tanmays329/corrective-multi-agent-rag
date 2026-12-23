# Ablation Benchmark Results (15-Query Technical Corpus)

| Pipeline | Faithfulness | Answer Relevancy | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| 1. Naive Dense RAG | 0.9667 | 0.9316 | 3740.8 |
| 2. Hybrid + Reranker | 0.9778 | 0.8794 | 5258.8 |
| 3. Full Self-Correcting CRAG | 1.0 | 0.979 | 38817.9 |
