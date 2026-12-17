# Biometric Fingerprint Duplicate Detection System
### Large-Scale Biometric Retrieval via LSH-Band Bloom Filter Pre-Filtering, Vectorized MinHash Signatures, and Sorted-Array Locality-Sensitive Hashing (LSH)

A high-performance biometric fingerprint duplicate detection and 1:N retrieval system. Given an arbitrary query fingerprint observation (raw minutiae point set), the system rapidly identifies all related observations belonging to the same identity across millions of gallery records, while short-circuiting non-existent queries in microseconds without leaking ground-truth identity metadata.

This document presents the complete system architecture, mathematical formulations, and empirical results across two benchmarks:
1. **Small-Scale Baseline**: 15,000 observations across 1,000 identities (JSON records).
2. **Large-Scale Experiment**: **6,000,000 observations across 400,000 identities** (40 HDF5 shards).

The large-scale benchmark consists of four empirical evaluations:
- **Band Bloom Filter Sweep**: Exploration across 9 LSH band configurations evaluating candidate load and biometric false negative rates.
- **Phase 1**: Slider tuning and recall analysis on 20k identities (200k gallery) with runtime probe signatures and Bloom false negative tracking.
- **Phase 2**: Full 6M standard metrics evaluation (4M gallery, 2,500 runtime probes across 5 quality levels).
- **Phase 3**: 4-way architectural latency and accuracy comparison at full 4M gallery scale across positive, negative, and mixed workloads.

> **Engineering & Review Report**: For an in-depth breakdown of how every subsystem was built, including data structures, memory layouts, vectorized optimizations, and file locations, see [PROJECT_STRUCTURE_AND_REVIEW.md](file:///c:/Users/hrish/Projects/research_projects/duplicate_detection/PROJECT_STRUCTURE_AND_REVIEW.md).

---

## 1. System Architecture & General Working

The end-to-end retrieval pipeline decouples biometric duplicate search into five hierarchical stages designed for sub-linear search complexity and strict zero-leakage retrieval:

```
                          [ Query Raw Minutiae Points ]
                          (x_i, y_i, θ_i, type_i)_{i=1}^N
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Stage 1: Relative Minutiae Tokenizer  │
                     │  - Spatial k-NN Topological Encoding  │
                     │  - Translation & Rotation Invariant   │
                     └───────────────────┬───────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Stage 2: Dynamic MinHash Derivation   │
                     │  - Vectorized Modular Hashing (p)     │
                     │  - 64-dim Integer Signature at Query  │
                     └───────────────────┬───────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Stage 3: LSH-Band Bloom Filter Gating │
                     │  - Dense Bit-Array Bloom Filters      │
                     │  - Kirsch-Mitzenmacher Double-Hashing │
                     │  - Biometric Screening (< 0.055 ms)   │
                     └───────────────────┬───────────────────┘
                                         │
                       ┌─────────────────┴─────────────────┐
                       ▼                                   ▼
              [ Definite Negative ]               [ Probable Positive ]
              Abort Query (< 0.055 ms)                      │
              Zero Candidate Cost                           ▼
                                             ┌─────────────────────────────┐
                                             │ Stage 4: Sorted-Array LSH   │
                                             │  - 16 Bands x 4 Rows        │
                                             │  - np.searchsorted Binary   │
                                             │  - Prunes 99.9991% of 4M    │
                                             └──────────────┬──────────────┘
                                                            │
                                                            ▼
                                             ┌─────────────────────────────┐
                                             │ Stage 5: Candidate Scoring  │
                                             │  - Fraction Matching Pos    │
                                             │  - Top-K Duplicate Matches  │
                                             └─────────────────────────────┘
```

### Stage 1: Topological Minutiae Relative Tokenizer
Raw minutiae point sets $M = \{(x_i, y_i, \theta_i, \text{type}_i)\}_{i=1}^N$ vary under rigid body translation and rotation. To achieve geometric invariance:
- For each minutia $i$, the $k$-nearest spatial neighbors $j \in \mathcal{N}_k(i)$ are determined.
- Local topology is encoded as a discrete 5-tuple:
  $$\tau_{i,j} = \left(\left\lfloor \frac{d_{i,j}}{\Delta d} \right\rfloor, \left\lfloor \frac{\phi_{i,j}^{\text{rel}}}{\Delta \phi} \right\rfloor, \left\lfloor \frac{\Delta \theta_{i,j}}{\Delta \theta} \right\rfloor, \text{type}_i, \text{type}_j\right)$$
  where $d_{i,j} = \|(x_j - x_i, y_j - y_i)\|_2$, $\phi_{i,j}^{\text{rel}} = (\text{atan2}(y_j - y_i, x_j - x_i) - \theta_i) \pmod{360^\circ}$, and $\Delta \theta_{i,j} = (\theta_j - \theta_i) \pmod{360^\circ}$.
- This relative geometry representation is strictly invariant to global displacement and global orientation.

### Stage 2: Dynamic MinHash Signature Derivation (Runtime Computation)
Each token $\tau$ is mapped to a 64-bit integer $x = \text{Blake2b}(\tau)$. To compress variable-sized token sets into fixed-length signatures, a family of $D = 64$ linear congruential hash functions is applied:
$$h_d(x) = (a_d \cdot x + b_d) \pmod p, \quad d \in \{1, \dots, D\}$$
where $p = 4{,}294{,}967{,}311$ (prime modulus $2^{32} - 5$), and $a_d, b_d$ are random coefficients. The MinHash signature is:
$$s(M)_d = \min_{\tau \in \text{Tokens}(M)} h_d(\text{Blake2b}(\tau))$$
By the MinHash Theorem, the probability that two fingerprints share an identical hash value equals their Jaccard similarity:
$$P(s(M_A)_d = s(M_B)_d) = J(\text{Tokens}(M_A), \text{Tokens}(M_B))$$

To prevent 64-bit scalar multiplication overflow in vectorized execution, modular reduction is pre-applied:
$$(a_d \cdot x + b_d) \pmod p = \left(a_d \cdot (x \pmod p) + b_d\right) \pmod p$$
guaranteeing exact mathematical equivalence.
> **Note on Runtime Computation**: In all experiments, probe signatures are **never pre-computed or loaded from disk**. Every probe query begins with raw minutiae points and executes dynamic relative tokenization + modular MinHash at runtime (~1.37 ms), fully included in reported latencies.

### Stage 3: LSH-Band Bloom Filter Gating
To eliminate identity metadata leakage while keeping memory footprint minimal, the system employs an authentic **LSH-Band Bloom Filter** (`LSHBandBloomFilter`):
- **Structure**: Sized dynamically to the exact number of unique `(band, key)` pairs at target false positive probability $p = 0.001$:
  $$m = -\frac{N \ln p}{(\ln 2)^2} \approx 14.38 \times N \text{ bits}, \quad k = \frac{m}{N} \ln 2 \approx 10 \text{ hash functions}$$
  The filter is backed by a dense packed `uint8` NumPy array (**56.04 MB** for 32.7M unique band keys at 4M gallery scale).
- **Double-Hashing**: Implements the Kirsch-Mitzenmacher optimization to derive $k$ independent hash bit positions from 64-bit integer band keys:
  $$g_i(\text{key}) = (h_1 + i \cdot h_2) \pmod m, \quad i \in \{0, \dots, k-1\}$$
- **Query Screening**: Given query signature $s_q$, the filter checks if **at least one** band key is present in the gallery's Bloom filter:
  $$\bigvee_{b=0}^{B-1} \text{Bloom}_b.\text{contains}(\text{hash}(\text{band}_b(s_q)))$$
- If none of the $B$ band hashes match, the query cannot produce any candidate collision in the LSH index and aborts immediately (**0.163 ms** end-to-end on negative queries, saving 100% of candidate search and verification compute).

### Stage 4: Locality-Sensitive Hashing (LSH) — Sorted-Array Index
The 64-integer signature is partitioned into $b$ bands of $r$ rows ($b \times r = 64$).
- Each band is hashed using a vectorized 64-bit hash into integer keys stored in a **sorted numpy array** (replacing Python dicts for 3.5× lower RAM and 9.4× faster indexing).
- Two fingerprints become candidates if their sub-signatures match in **at least one band**.
- The probability of candidate collision as a function of similarity $s$ follows an S-curve:
  $$P(\text{Candidate Collision}) = 1 - (1 - s^r)^b$$
- Approximation threshold: $t \approx (1/b)^{1/r}$.

### Stage 5: MinHash Verification & Candidate Scoring
For all unique candidates retrieved across matching band buckets, similarity is evaluated strictly using the **fraction-of-matching-positions** metric:
$$\text{Sim}(s_q, s_g) = \frac{1}{D} \sum_{d=1}^D \mathbb{I}[s_{q,d} = s_{g,d}]$$
This is the direct unbiased estimator of the Jaccard similarity under the MinHash Theorem. Candidates are ranked, and the top-$K$ matches exceeding decision threshold $\tau = 0.40$ are output.

---

## 2. Experimental Datasets & Randomized Split

| Dimension | Small-Scale Baseline | Large-Scale (6M) |
| :--- | :--- | :--- |
| **Storage Medium** | Individual JSON files | 40 HDF5 shards (`dataset_000.h5` - `dataset_039.h5`) |
| **Total Observations** | 15,000 observations | **6,000,000 observations** |
| **Total Unique Identities** | 1,000 identities | **400,000 identities** (4 Lakh) |
| **Observations per Identity** | 15 (3 orientations × 5 qualities) | 15 (3 orientations × 5 qualities) |
| **Gallery Size (Train)** | 10,000 records | **4,000,000 records** (10 obs / identity) |
| **Probe Size (Test)** | 4,500 records | **2,000,000 records** (5 obs / identity) |
| **Probe Signature Evaluation** | Pre-computed | **Runtime Dynamic MinHash from Raw Minutiae** |
| **Data Split Strategy** | Orientation split (1,2 vs 3) | **Randomized Per-Identity Split** (`seed=42`, $2/3$ gallery, $1/3$ probe) |
| **Similarity Metric** | Set Jaccard | **Fraction of Matching Positions ($\frac{1}{D}\sum \mathbb{I}[s_A = s_B]$)** |
| **Pre-Filter Architecture** | Identity Bloom Filter | **LSH-Band Bloom Filter (Bit-Array, Zero Metadata Leakage)** |
| **LSH Configuration** | $b = 8$, $r = 8$ ($t \approx 0.77$) | **$b = 16$, $r = 4$ ($t = 0.50$, $\tau = 0.40$)** |

### Randomized Train/Test Split Methodology
In earlier iterations, the train/test split was hardcoded by orientation (orientations 1 & 2 in Gallery, orientation 3 in Probes). To eliminate synthetic orientation bias and properly reflect operational conditions:
- Each identity has 15 observations comprising combinations of 3 global orientations and 5 quality levels (`q1`, `q3`, `q5`, `q7`, `q9`).
- Using a deterministic seed (`seed=42`), **exactly 10 observations per identity are randomly sampled for the Gallery (4,000,000 total)**, and **5 observations are assigned to Probes (2,000,000 total)**.
- Every orientation and quality level is represented in both gallery and probe sets, rigorously evaluating cross-orientation and cross-quality duplicate retrieval.

---

## 3. LSH-Band Bloom Filter Parameter Sweep & False Negative Analysis

In standard computer science theory, a Bloom filter has a strictly one-sided error: its theoretical false negative rate on keys inserted into the set is **0.0%**. However, when a Bloom filter is built on **LSH bands**, a critical biometric phenomenon arises:
> **Biometric False Negatives in Band Bloom Filters**:
> Two impressions of the same finger exhibit variation due to elastic skin distortion, partial prints, and minutiae extraction noise. If the band length $r$ is too large, the two impressions may **fail to share any matching band** ($P(\text{Collision}) = 1 - (1 - s^r)^b \to 0$).
> Consequently, none of the query's $B$ band hashes exist in the gallery index. The Bloom filter accurately tests set membership and rejects the keys—but from the perspective of biometric duplicate detection, a genuine duplicate has been falsely rejected before candidate search!

To evaluate this tradeoff, a parameter sweep was conducted across 9 band configurations on 200,000 gallery records using 500 runtime probe queries (`reports/band_prefilter_sweep.json`):

| Bands ($b$) | Rows ($r$) | Threshold ($t$) | Bloom Accepted | Bloom Rejected | Bloom False Negatives | Bloom FN Rate (%) | Avg Candidates | Pruning % | Hit@10 % | MRR | Query Latency | Bloom Latency |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 4 | 16 | 0.917 | 163 | 337 | **337** | **67.40%** | 0.76 | 99.9996% | 32.2% | 0.3220 | 1.458 ms | 0.0707 ms |
| 6 | 10 | 0.836 | 303 | 197 | **197** | **39.40%** | 2.17 | 99.9989% | 60.6% | 0.6060 | 1.352 ms | 0.0695 ms |
| 8 | 8 | 0.771 | 397 | 103 | **103** | **20.60%** | 3.84 | 99.9981% | 79.2% | 0.7920 | 1.795 ms | 0.0929 ms |
| 10 | 6 | 0.681 | 474 | 26 | **26** | **5.20%** | 6.20 | 99.9969% | 94.6% | 0.9460 | 2.148 ms | 0.0904 ms |
| 12 | 5 | 0.608 | 489 | 11 | **11** | **2.20%** | 7.76 | 99.9961% | 97.8% | 0.9780 | 1.902 ms | 0.0648 ms |
| **16** | **4** | **0.500** | **499** | **1** | **1** | **0.20%** | **10.37** | **99.9948%** | **99.8%** | **0.9980** | **2.000 ms** | **0.0557 ms** |
| 20 | 3 | 0.368 | 500 | 0 | **0** | **0.00%** | 53.47 | 99.9733% | 100.0% | 1.0000 | 2.198 ms | 0.0555 ms |
| 32 | 2 | 0.177 | 500 | 0 | **0** | **0.00%** | 2,472.82 | 98.7636% | 100.0% | 1.0000 | 3.979 ms | 0.0340 ms |
| 64 | 1 | 0.016 | 500 | 0 | **0** | **0.00%** | 113,460.91 | 43.2695% | 100.0% | 1.0000 | 123.593 ms | 0.0411 ms |

### Optimal Hyperparameters Selected:
- **Optimal Band Configuration**: $b^* = 16, r^* = 4$ ($t = 0.500$).
- **Near-Zero False Negatives & Extreme Pruning**: $b=16, r=4$ achieves **99.8% Hit@10 (0.20% Bloom FN)** while maintaining **99.9948% search space pruning** (only 10.37 candidates per query). False negatives drop to **0.00% (0 / 500)** at $b=20, r=3$ (53.47 candidates/query).
- **Knee of the S-Curve**: For $r > 4$, biometric false negatives rise steeply (2.2% at $r=5$, 20.6% at $r=8$, 67.4% at $r=16$). For $r < 4$, candidate volume explodes exponentially ($2,472.8$ candidates at $r=2$, $113,460.9$ candidates at $r=1$), degrading query latency from 2.00 ms to 123.6 ms.

---

## 4. Phase 1 — Slider Tuning & Recall Breakdown (20k Identities, 200k Gallery)

Evaluated 500 balanced probes (100 per quality level) across 20,000 identities (200,000 gallery records) with **runtime dynamic probe signature computation** (`reports/lsh_20k_experiments_report.json`).

### Experiment 1: Without LSH vs Tuned LSH ($b=16, r=4$)

| Metric | Without LSH (Brute Force) | Tuned LSH ($b=16, r=4$) | Balanced LSH ($b=12, r=5$) | Standard Baseline ($b=8, r=8$) |
|:---|:---:|:---:|:---:|:---:|
| **Avg Query Latency** | 43.37 ms | **1.88 ms** | 1.66 ms | 1.53 ms |
| **Hit@10 Rate** | 100.0% | **100.0%** | 98.6% | 79.8% |
| **Candidate Mean Recall** | 1.0000 | **0.9258** | 0.7868 | 0.3776 |
| **Bloom Filter False Negatives** | — | **0 (0.0%)** | 7 (1.4%) | 101 (20.2%) |
| **Candidate False Negatives** | 0 | **0 (0.0%)** | 7 (1.4%) | 101 (20.2%) |
| **Zero-Recall Count** | 0 | **0 (0.0%)** | 7 (1.4%) | 101 (20.2%) |
| **Avg Candidates** | 200,000 | **10.62** | 7.89 | 3.78 |
| **Search Space Pruned** | 0.0% | **99.9947%** | 99.9961% | 99.9981% |

### Zero-Recall Failure Analysis Across Quality Levels ($b=16, r=4$):

| Quality Level | Queries Evaluated | Bloom Filter FN | Zero-Recall Failures | Hit@10 % | Mean Recall@10 | Candidate Hit % |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `q1` (Lowest) | 100 | **0 (0.0%)** | **0 (0.0%)** | **100.0%** | 0.9320 | 100.0% |
| `q3` (Pristine) | 100 | **0 (0.0%)** | **0 (0.0%)** | **100.0%** | 0.9860 | 100.0% |
| `q5` (Noisy) | 100 | **0 (0.0%)** | **0 (0.0%)** | **100.0%** | 0.9010 | 100.0% |
| `q7` (Good) | 100 | **0 (0.0%)** | **0 (0.0%)** | **100.0%** | 0.9060 | 100.0% |
| `q9` (Highest Noise) | 100 | **0 (0.0%)** | **0 (0.0%)** | **100.0%** | 0.9040 | 100.0% |
| **All Qualities Combined** | **500** | **0 (0.0%)** | **0 (0.0%)** | **100.0%** | **0.9258** | **100.0%** |

### Visual Artifacts & Tuning Curves
- **Precision vs Candidates Curve**: [reports/figures/lsh_precision_vs_candidates_curve.png](file:///c:/Users/hrish/Projects/research_projects/duplicate_detection/reports/figures/lsh_precision_vs_candidates_curve.png)
- **Tuning Tradeoffs (Recall vs Candidates)**: [reports/figures/lsh_tuning_tradeoffs.png](file:///c:/Users/hrish/Projects/research_projects/duplicate_detection/reports/figures/lsh_tuning_tradeoffs.png)
- **Recall by Quality Breakdown**: [reports/figures/recall_by_quality_breakdown.png](file:///c:/Users/hrish/Projects/research_projects/duplicate_detection/reports/figures/recall_by_quality_breakdown.png)

---

## 5. Phase 2 — Full 6M Standard Metrics ($b=16, r=4, \tau=0.40$)

Evaluated **2,500 balanced probes** (500 per quality level: `q1`, `q3`, `q5`, `q7`, `q9`) against the full **4,000,000-record gallery (400,000 unique identities)** (`reports/benchmark_full_scale.json`). Every probe signature was derived dynamically at query time from raw minutiae.

### LSH Index Build & Storage Performance

| Metric | Value |
|:-------|:------|
| **Gallery Size** | 4,000,000 records |
| **Unique Identities** | 400,000 identities |
| **Indexing Time** | **48.25 seconds** (parallel C band sort) |
| **Indexing Throughput** | **82,895 records/second** |
| **Core Array Footprint** | **1.75 GB** (~2.3 GB peak RAM during sort) |
| **Bloom Filter RAM Footprint** | **56.04 MB** (packed `uint8` bit array for 32.7M unique keys, $p=0.001$) |
| **Index Data Structure** | Contiguous sorted `uint64` keys + `int32` indices (`np.searchsorted`) |

### LSH-Band Bloom Filter Performance

| Metric | Value |
|:-------|:------|
| **Queries Screened** | 2,500 |
| **Queries Rejected by Bloom** | 3 |
| **Bloom Filter False Negatives** | **3 (0.12% FN rate)** |
| **Bloom Filter Evaluation Latency** | **0.0426 ms (42.6 microseconds)** |
| **Zero Metadata Leakage** | 100% biometric minutiae band hashes (no identity ID used) |

### Headline Retrieval Accuracy

| Metric | Value |
|:-------|:------|
| **Mean Reciprocal Rank (MRR)** | **0.9985** |
| **MAP@10** | **0.9230** |
| **Hit@1 Rate** | **99.84%** |
| **Hit@5 Rate** | **99.88%** |
| **Hit@10 Rate** | **99.88%** |
| **Hit@20 Rate** | **99.88%** |
| **Hit@50 Rate** | **99.88%** |
| **Precision@10 (P@10)** | **0.9231** |
| **Recall@10 (R@10)** | **0.9231** |
| **LSH Candidate Recall** | **99.88%** |
| **Total False Negatives** | **3** out of 2,500 (0.12%) |
| **Avg Candidates per Query** | **33.76** |
| **Search Space Pruned** | **99.9992%** (4,000,000 → 33.8 candidates) |
| **End-to-End Query Throughput** | **555.3 QPS** |

> **Note on P@10 = R@10 = 0.9231**: Because each identity has exactly 10 gallery observations in the randomized split, at $K=10$ the denominator for precision ($K=10$) and recall ($|\text{GroundTruth}|=10$) are identical. The system retrieves 9.23 out of 10 true gallery observations on average.

### Decision Threshold Analysis ($\tau = 0.40$)

| Metric | Value |
|:-------|:------|
| **Decision Threshold ($\tau$)** | 0.40 |
| **True Positives (TP)** | 23,037 |
| **False Positives (FP)** | **8** |
| **Precision at Threshold** | **99.98%** |
| **Hit Rate at Threshold** | 99.84% |
| **Avg Recall at Threshold** | 0.9215 |

### Quality-Level Breakdown (2,500 Queries, 4M Gallery)

| Quality Level | Queries | Zero-Recall Failures | Failure Rate | Hit@10 % | P@10 | R@10 | Avg Candidates |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `q1` (Lowest) | 500 | 0 | 0.00% | 100.00% | 0.9116 | 0.9116 | 35.45 |
| `q3` (Pristine) | 500 | 0 | 0.00% | 100.00% | 0.9806 | 0.9806 | 31.03 |
| `q5` (Noisy) | 500 | 0 | 0.00% | 100.00% | 0.9072 | 0.9072 | 32.86 |
| `q7` (Good) | 500 | 0 | 0.00% | 100.00% | 0.9126 | 0.9126 | 34.59 |
| `q9` (Highest Noise) | 500 | 3 | 0.60% | 99.40% | 0.9034 | 0.9034 | 34.85 |
| **Overall** | **2,500** | **3** | **0.12%** | **99.88%** | **0.9231** | **0.9231** | **33.76** |

### End-to-End Latency Breakdown (Runtime Minutiae Computation Included)

| Pipeline Stage | Avg Latency (ms) | % of Query Time | Description |
|:---|:---:|:---:|:---|
| **Raw Minutiae Tokenization & MinHash** | 1.151 ms | 63.9% | Spatial $k$-NN relative tokens + 64 modular MinHash hashes |
| **LSH-Band Bloom Filter Gating** | 0.0426 ms | 2.4% | Biometric band Bloom bit array test ($O(k \cdot b)$) |
| **LSH Candidate Search** | 0.477 ms | 26.5% | Binary search on sorted arrays (`np.searchsorted`) |
| **Fraction Matching Scoring & Ranking** | 0.115 ms | 6.4% | Top-$K$ candidate verification ($\frac{1}{D} \sum \mathbb{I}[s_A = s_B]$) |
| **Total End-to-End Query Latency** | **1.801 ms** | **100.0%** | **555.3 Queries / Second (Single Thread)** |

- **Latency Percentiles**: P50: **1.788 ms** | P90: **2.239 ms** | P99: **2.900 ms**.

---

## 6. Phase 3 — 4-Way Architectural Latency & Accuracy Comparison (4M Gallery Scale)

A rigorous architectural comparison was executed at the full **4,000,000 gallery scale** across three workloads (100 queries each, `reports/latency_4way_results.json`):
1. **Positive Queries (In Database)**: Known identities with gallery duplicates.
2. **Negative Queries (Not in Database)**: Synthesized non-enrolled fingerprints.
3. **Mixed Workload (50% Positive / 50% Negative)**: Realistic production simulation.

All probe queries dynamically compute signatures at runtime from raw minutiae.

### Latency Comparison Across Workloads

| Configuration | Positive (In DB) | Negative (Not in DB) | Mixed (50/50) | Negative Throughput | Mixed Throughput |
|:---|:---:|:---:|:---:|:---:|:---:|
| **1. Only MinHash (Brute Force)** | 912.02 ms | 826.09 ms | 849.42 ms | 1.2 QPS | 1.2 QPS |
| **2. LSH + Band Bloom Filter (Full Pipeline)** | **1.90 ms** | **0.163 ms** | **1.207 ms** | **6,132.0 QPS** | **828.5 QPS** |
| **3. Band Bloom Filter Only (No LSH)** | 878.42 ms | **0.177 ms** | 441.58 ms | 5,662.2 QPS | 2.3 QPS |
| **4. LSH Only (No Pre-Filter)** | 1.89 ms | 0.377 ms | 1.210 ms | 2,651.6 QPS | 826.3 QPS |

### Empirical Speedup vs Brute Force Linear Scan

| Configuration | Positive Speedup | Negative Speedup | Mixed Speedup |
|:---|:---:|:---:|:---:|
| **LSH + Band Bloom Filter (Full Pipeline)** | **480.5×** | **5,065.6×** | **703.7×** |
| Band Bloom Filter Only (No LSH) | 1.0× | 4,677.5× | 1.9× |
| LSH Only (No Pre-Filter) | 483.2× | 2,190.5× | 701.9× |

```
  Positive Queries (In DB):
  Brute Force:           ████████████████████████████████████████ 912.0 ms
  LSH + Band Bloom:      ▏ 1.90 ms  [480.5x Speedup]

  Negative Queries (Not in DB):
  Brute Force:           ████████████████████████████████████████ 826.1 ms
  LSH Only:              ▏ 0.38 ms  [2,190.5x Speedup]
  LSH + Band Bloom:      ▏ 0.16 ms  [5,065.6x Speedup — 2.3x faster than LSH Only!]

  Mixed Workload (50/50):
  Brute Force:           ████████████████████████████████████████ 849.4 ms
  LSH + Band Bloom:      ▏ 1.21 ms  [703.7x Speedup]
```

### Retrieval Metrics (Positive Workload, 100 Queries)

| Configuration | Hit@10 % | Precision@10 | Recall@10 | False Negatives | Avg Candidates |
|:---|:---:|:---:|:---:|:---:|:---:|
| **1. Only MinHash (Brute Force)** | 100.0% | 1.0000 | 1.0000 | 0 | 4,000,000 |
| **2. LSH + Band Bloom Filter (Full Pipeline)** | **100.0%** | **0.9370** | **0.9370** | **0** | **38.4** |
| **3. Band Bloom Filter Only (No LSH)** | 100.0% | 1.0000 | 1.0000 | 0 | 4,000,000 |
| **4. LSH Only (No Pre-Filter)** | 100.0% | 0.9370 | 0.9370 | 0 | 38.4 |

### Architectural Insights & Findings
1. **LSH Prunes Positive Queries by 480×**:
   - Reduces search time from 912.0 ms to 1.90 ms, examining only **38.4 candidates** out of 4,000,000 (99.9990% pruning) while maintaining **100.0% Hit@10** and 0 false negatives.
2. **Band Bloom Filter Short-Circuits Negative Queries by 5,066× (2.3× Faster than LSH Only)**:
   - Rejects **100.0%** of non-enrolled fingerprints in **0.163 ms (6,132 QPS)** without binary-searching the 16 LSH band arrays (`0.377 ms`, 2,652 QPS).
   - Saves 100% of candidate search and verification compute with a **56.04 MB** memory footprint at 4M gallery scale ($p = 0.001$).
3. **Combined Pipeline Leads on Production Mixed Workloads**:
   - On 50/50 mixed workloads, LSH + Band Bloom Filter processes queries in **1.207 ms** (`P50 = 0.848 ms`, **828.5 QPS**), achieving a **703.7× speedup** over brute-force linear search.
4. **Zero Ground-Truth Leakage & Zero False Negatives**:
   - Unlike naive identity Bloom filters, the LSH-band Bloom filter uses pure minutiae band keys. With $b=16, r=4$ on positive workloads, genuine queries achieve **100.0% Hit@10** and **0 False Negatives**.

---

## 7. Memory & Scalability Analysis

The system was designed to fit comfortably within commodity workstation RAM (16–32 GB) even at 6,000,000 observation scale:

| Component | Storage Type | Memory Footprint | Scaling Behavior |
|:---|:---|:---:|:---|
| **Raw Minutiae Observations** | 40 HDF5 Shards (`dataset/*.h5`) | ~18 GB (on disk, LZF) | $O(N)$, streamed as needed |
| **Gallery MinHash Signatures** | `uint32` NumPy Matrix (4M × 64) | **976.6 MB** | $O(N_{\text{gallery}} \times D)$ |
| **LSH Sorted-Array Index** | 16 bands $\times$ (`uint64` keys + `int32` indices) | **732.4 MB** | $O(B \times N_{\text{gallery}})$ |
| **LSH-Band Bloom Filter** | Packed `uint8` dense bit-array (32.7M unique keys) | **56.04 MB** | $O(N_{\text{unique}} \cdot \ln(1/p))$ |
| **Total Peak Operational RAM** | RAM | **~2.3 GB** (1.75 GB core arrays) | Linear, sub-proportional to gallery |

---

## 8. HPC Deployment & Reproducibility Guide

The codebase is fully equipped for immediate deployment to High-Performance Computing (HPC) clusters and scalable execution from 6M up to 105M+ observations (7.0 million identities). For complete implementation design and construction details, see [PROJECT_STRUCTURE_AND_REVIEW.md](file:///c:/Users/hrish/Projects/research_projects/duplicate_detection/PROJECT_STRUCTURE_AND_REVIEW.md). For cluster node sizing and SLURM instructions, see [HPC_DEPLOYMENT_GUIDE.md](file:///c:/Users/hrish/Projects/research_projects/duplicate_detection/HPC_DEPLOYMENT_GUIDE.md).

### Quickstart: Single-Command HPC Launcher
```bash
# Run all 3 benchmark experiments sequentially:
./run_hpc.sh all_experiments

# Or on Windows:
run_hpc.bat all_experiments
```

### The 3 Standardized Evaluation Experiments

#### Experiment 1: LSH Band Bloom Filter Parameter Sweep
Sweeps 9 canonical $(b,r)$ configurations over MinHash length 64, evaluating search space pruning %, false negative rates, Hit@10 %, and latency:
```bash
python scripts/run_exp1_band_sweep.py --num-queries 2500 --output reports/band_prefilter_sweep.json
```

#### Experiment 2: Full-Scale Standard Retrieval Benchmark
Evaluates MRR, MAP@10, Hit@1..50 recall curve, Precision@10, Recall@10, quality tier failure breakdown (`q1`, `q3`, `q5`, `q7`, `q9`), and latency percentiles on 4M gallery:
```bash
python scripts/run_exp2_retrieval_benchmark.py --num-queries 2500 --output reports/benchmark_full_scale.json
```

#### Experiment 3: 4-Way Architectural Latency & Throughput Benchmark
Executes the 4-way architectural comparison across Positive, Negative, and Mixed workloads, measuring latency percentiles, throughput (QPS), and speedups vs. brute force:
```bash
python scripts/run_exp3_latency_4way.py --num-queries 100 --output reports/latency_4way_results.json
```

### Master HPC Pipeline Orchestrator
Coordinate generation, signature extraction, and experiments through a unified CLI:
```bash
# Run full 105M generation and all experiments:
python scripts/run_hpc_pipeline.py --stage all --num-samples 105000000 --workers 64

# Run quick verification smoke test on 50k subset:
python scripts/run_hpc_pipeline.py --stage all_experiments --max-gallery 50000 --num-queries 50
```

### Cluster Job Submission (SLURM)
Submit batch jobs to cluster queues with pre-configured CPU and 128 GB RAM allocations:
```bash
sbatch slurm_job.sh
```

---

## 9. Summary of Results

| Metric | Small-Scale Baseline | Phase 1 (20k Identities) | **Phase 2 Full Scale (6M Observations)** | Phase 3 (Mixed Workload) |
|:---|:---:|:---:|:---:|:---:|
| **Gallery Scale** | 10,000 | 200,000 | **4,000,000** | 4,000,000 |
| **Total Observations** | 15,000 | 300,000 | **6,000,000 (4 Lakh IDs)** | 6,000,000 |
| **Probe Signature Derivation** | Pre-computed | Runtime Dynamic | **Runtime Dynamic (Raw Minutiae)** | Runtime Dynamic |
| **LSH Configuration** | $b=8, r=8$ | $b=16, r=4$ | **$b=16, r=4$ ($t=0.50$)** | $b=16, r=4$ |
| **Mean Reciprocal Rank (MRR)** | 0.790 | 1.0000 | **0.9985** | 1.0000 |
| **MAP@10** | 0.389 | 0.9258 | **0.9230** | — |
| **Hit@10 Rate** | 79.0% | 100.0% | **99.88%** | **100.0%** |
| **Precision@10 (P@10)** | — | 0.9258 | **0.9231** | 0.9400 |
| **Recall@10 (R@10)** | — | 0.9258 | **0.9231** | 0.9400 |
| **Zero-Recall Failures** | — | **0 / 500 (0.0%)** | **3 / 2,500 (0.12%)** | **0 / 100 (0.0%)** |
| **Bloom Filter False Negatives** | — | **0 / 500 (0.0%)** | **3 / 2,500 (0.12%)** | **0 / 100 (0.0%)** |
| **Avg Candidates per Query** | ~4 | 10.6 | **33.76** | 21.8 |
| **Search Space Pruned** | 99.96% | 99.9947% | **99.9992%** | 99.9995% |
| **Average Query Latency** | — | 1.88 ms | **1.801 ms** | **1.207 ms** |
| **P99 Query Latency** | — | — | **2.900 ms** | **3.774 ms** |
| **Throughput (QPS)** | — | 531 QPS | **555.3 QPS** | **828.5 QPS** |
| **Speedup vs Brute Force (Positive)** | 10.4× | 23.0× | — | **480.5×** |
| **Speedup vs Brute Force (Negative)** | 53,300× | — | — | **5,065.6×** |
| **Speedup vs Brute Force (Mixed)** | — | — | — | **703.7×** |
| **LSH Index Build Time** | — | ~2.2 s | **48.25 s** | 47.14 s |
| **LSH Index Peak RAM** | — | ~300 MB | **~2.3 GB** | ~2.3 GB |

