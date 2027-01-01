# How Good Are LLMs Really at Time Series Anomaly Detection?
### A Large-Scale Comparison versus the State of the Art

## Abstract

We investigate whether Large Language Models are good at time series anomaly detection and how their performance compares with traditional anomaly detectors.

To do this, we introduce **ASTRA**, a unified protocol that decomposes Time Series Anomaly Detection (TSAD) into four queries, and **ASPERA**, a heterogeneous benchmark built from real-world time series.

We evaluate 4 LLMs across 12 representation modes against 20 traditional detectors, considering predictive performance, inference time, monetary cost, and environmental impact.

Our findings show that:
- LLMs achieve competitive performance on most TSAD queries.
- Traditional detectors retain an advantage in temporal localization.
- Image-based representations generally outperform text-based representations.
- Providing additional information alongside the time series often improves LLM performance.
- Traditional detectors are substantially cheaper and more energy-efficient.
- Newer LLMs are narrowing the performance gap with specialized detectors.

## Table of Contents

## Table of Contents
- [ASTRA: A Unified Protocol](#astra-a-unified-protocol)
- [Evaluation Metrics](#evaluation-metrics)
- [ASPERA: A TSAD Benchmark](#aspera-a-tsad-benchmark)
- [Experimental Setup](#experimental-setup)
- [Results and Findings](#results-and-findings)
- [Reasoning and Newer Models](#reasoning-and-newer-models)
- [Repository Structure](#repository-structure)
- [Experiments](#experiments)
  - [LLM Experiments](#llm-experiments)
  - [SOTA Experiments](#sota-experiments)

## ASTRA: A Unified Protocol

ASTRA (Assessment Suite for Time-series Reasoning and Anomaly Detection) formalizes TSAD as four distinct queries:

### Presence (Q1)

Is there an anomaly in the time series?

### Cardinality Inter (Q2)

How many distinct anomalies are present in the time series?

### Localization (Q3)

Where are the anomalies located in time?

### Cardinality Intra (Q4)

Which dimensions or sensors are affected by a given anomaly?

## Evaluation Metrics

Each query is evaluated through a raw score $`s`$, measuring the agreement between the prediction and the ground truth. Since the four queries have different chance levels, each raw score is corrected with respect to its random baseline $`\mathbb{E}[s \mid \mathrm{random}]`$, i.e., the expected score of a random predictor, to obtain an adjusted score $`\tilde{s}`$:

```math
\tilde{s} = \frac{s - \mathbb{E}[s \mid \mathrm{random}]}{1 - \mathbb{E}[s \mid \mathrm{random}]}
```

The adjusted score is 1 for a perfect answer, 0 for an answer matching the expected random performance, and negative for an answer worse than random.

Throughout this section, $`Y \in \{0,1\}^n`$ denotes the ground-truth label sequence of a series of length $`n`$.

### Q1: Presence

Let $`d = \mathbf{1}\left[\sum_{i=0}^{n-1} Y_i > 0\right]`$ be the ground-truth label and $`\hat{d} \in \{0,1\}`$ the prediction. The raw score is the binary accuracy:

```math
s_{\mathrm{presence}} = \mathbf{1}[\hat{d} = d]
```

**Random baseline.** A random predictor selects either class with equal probability, hence:

```math
\mathbb{E}[s_{\mathrm{presence}} \mid \mathrm{random}] = \frac{1}{2}
```

The adjusted score therefore reduces to $`\tilde{s}_{\mathrm{presence}} = 2\,s_{\mathrm{presence}} - 1`$.

### Q2: Cardinality Inter

Let $`c_{\mathrm{inter}}`$ be the ground-truth number of distinct anomalous segments, $`\hat{c}_{\mathrm{inter}}`$ the predicted one, and $`c_{\max} = 5`$ the maximum number of anomalies per series. The raw score is based on the normalized absolute error:

```math
s_{\mathrm{inter}} = 1 - \frac{|c_{\mathrm{inter}} - \hat{c}_{\mathrm{inter}}|}{c_{\max} - 1}
```

**Random baseline.** A random predictor uniformly samples an integer in $`\{1, \dots, c_{\max}\}`$, hence:

```math
\mathbb{E}[s_{\mathrm{inter}} \mid \mathrm{random}] = \frac{1}{c_{\max}} \sum_{r=1}^{c_{\max}} \left(1 - \frac{|c_{\mathrm{inter}} - r|}{c_{\max} - 1}\right)
```

### Q3: Localization

Let $`\hat{i}`$ be the predicted index, $`a`$ and $`b`$ the first and last anomalous indices, and $`l = b - a + 1`$ the anomaly length. The distance of the prediction from the anomalous interval is:

```math
\delta = \max(a - \hat{i},\; 0,\; \hat{i} - b)
```

Rather than a strict binary evaluation, we assign partial credit to predictions close to the anomaly, using two tolerance parameters $`\alpha = 0.3`$ and $`\beta = 0.7`$, and $`\sigma = (\beta - \alpha)\,l/2 = 0.2\,l`$:

```math
s_{\mathrm{loc}} =
\begin{cases}
1 & \delta \leq \alpha l \\
\exp\left(-\dfrac{(\delta - \alpha l)^2}{2\sigma^2}\right) & \alpha l < \delta \leq \beta l \\
0 & \delta > \beta l
\end{cases}
```

Predictions within $`0.3\,l`$ of the anomalous interval receive full credit, the score then decays and drops to zero beyond $`0.7\,l`$.

**Random baseline.** A random predictor samples an index uniformly from the series. The expected score is approximated by integrating the scoring function over all positions. The full-credit region has width $`l + 2\alpha l = 1.6\,l`$, while the two Gaussian tails contribute approximately $`0.48\,l`$:

```math
\mathbb{E}[s_{\mathrm{loc}} \mid \mathrm{random}] \approx \frac{1.6\,l + 2\sigma\sqrt{2\pi}\left[\Phi(2) - \frac{1}{2}\right]}{n} \approx \frac{2.08\,l}{n}
```

where $`\Phi`$ is the cumulative distribution function of the standard normal distribution. 

### Q4: Cardinality Intra

Let $`\mathcal{D}`$ be the ground-truth set of anomalous dimensions, $`\hat{\mathcal{D}}`$ the predicted one, $`m = 10`$ the number of dimensions, and $`q = |\mathcal{D}|`$. The raw score is the Jaccard similarity:

```math
s_{\mathrm{intra}} = \frac{|\mathcal{D} \cap \hat{\mathcal{D}}|}{|\mathcal{D} \cup \hat{\mathcal{D}}|}
```

**Random baseline.** A random predictor independently selects each dimension with probability 0.5. Let $`x`$ be the number of correctly selected anomalous dimensions and $`y`$ the number of wrongly selected normal dimensions. Then:

```math
\mathbb{E}[s_{\mathrm{intra}} \mid \mathrm{random}] = \sum_{x=0}^{q} \sum_{y=0}^{m-q} \frac{x}{q+y} \binom{q}{x} \binom{m-q}{y} \left(\frac{1}{2}\right)^{m}
```

## ASPERA: A TSAD Benchmark

ASPERA is a heterogeneous, real-world testing ground designed to evaluate the four ASTRA queries.

Two benchmark versions are provided:

- **ASPERA-10K**: 10,000 questionnaires and 40,000 queries.
- **ASPERA-500**: 500 questionnaires and 2,000 queries.

Each questionnaire contains four queries, one for each ASTRA task.

### Data Sources

- [TSB-AD](https://github.com/TheDatumOrg/TSB-AD)
- SHAD

## Experimental Setup

### Traditional Anomaly Detectors

20 state-of-the-art anomaly detectors.

### Large Language Models

4 LLMs from different providers.

### Time Series Representations

- Image
- LLM Text
- ChatTS Text

### Additional Representations

- Statistical features (Catch22)
- Spectrograms
- Pan Matrix Profile

### Prompting Strategy

5 alternative prompt phrasings.

### Evaluation Scale

- 143,840 queries across the experiments.
- Main evaluation based on ASPERA-500.
- Additional experiments on reasoning capabilities and newer models.

## Results and Findings

### RQ1: LLMs vs. State-of-the-Art Detectors

LLMs are competitive across the four TSAD queries, but their relative performance depends on the task.

- **Presence:** LLMs generally outperform traditional detectors. 18 of the top 20 configurations are LLM-based. MMPAD remains the best overall approach, with a score of 0.34.
- **Cardinality Inter:** LLMs show a clear advantage, occupying the first 35 positions. The best configuration is Llama with Images and Spectrograms, scoring 0.37. The best detector, MMPAD, trails by 0.27.
- **Localization:** Traditional detectors perform better, with 8 detectors in the top 10. CNN achieves the best score (0.45), followed by Time-RCD (0.44) and TS Pulse (FT) (0.41). Gemini is the best LLM, with a gap of 0.06 from CNN.
- **Cardinality Intra:** Both LLMs and traditional detectors struggle. Gemini with Images is the best approach, scoring 0.08 and outperforming AnomalyTransformer by 0.07.

### RQ2: Impact of Time Series Representations

The representation provided to an LLM has a substantial impact on its performance.

- Image-based representations achieve the best results across all four queries.
- LLM Text generally achieves competitive but lower scores than Images.
- ChatTS Text performs poorly, potentially due to the complexity of concatenated segment descriptions and the loss of broader temporal patterns.
- Additional representations generally improve performance.
- Configurations with extra representations outperform their TS-only equivalents in 75% of Presence cases, 64% of Cardinality Inter cases, and 61% of Localization cases.
- Spectrograms provide particularly large improvements for Presence when combined with Images.
- Pan Matrix Profile is particularly useful for Localization.

### RQ3: Domain Impact and Model Agreement

- Traditional detectors exhibit more heterogeneous performance across domains.
- LLMs show more consistent performance across domains.
- Both approaches perform slightly better on Medical time series.
- Both struggle more on HumanActivity time series.
- Different LLM providers exhibit distinct performance profiles:
  - Llama performs best on Presence.
  - Mistral performs best on Cardinality Inter.
  - Gemini performs best on Localization.
- All evaluated models struggle with Cardinality Intra.

### RQ4: Costs and Environmental Impact

LLMs can achieve competitive performance, but their inference comes with substantially higher costs.

- LLM inference times fall between those of the fastest and slowest traditional detectors.
- Mistral achieves the best inference time among the evaluated LLMs.
- LLMs are consistently more expensive than traditional detectors.
- Total monetary cost of the main LLM experiments:
  - Claude: $176
  - Gemini: $98
  - Mistral: $66
  - Llama: $47
  - **Total: $387**
- LLMs generally produce higher CO₂ emissions than traditional detectors, in some cases by several orders of magnitude.
- Image representations generally offer the best and most cost-effective LLM configurations.

## Reasoning and Newer Models

### Does Reasoning Improve Performance?

The additional reasoning experiments do not show consistent improvements.

- Reasoning produces both gains and losses.
- The most noticeable benefits occur with Claude on Presence.
- Cardinality Inter shows mixed results.
- Localization and Cardinality Intra show no clear advantage.
- Overall, enabling reasoning does not provide substantial performance benefits.

### Do Newer Models Improve?

Experiments with newer models show substantial improvements, particularly for Localization.

- The newer detector Syntropic improves by 0.08 over the previous best detector, CNN.
- Newer LLMs show performance gains between 0.25 and 0.42.
- Some newer Gemini configurations outperform the best traditional detector.
- These preliminary results suggest that LLMs are rapidly closing the performance gap with specialized methods.


## Repository Structure

The repository is organized as follows:

  - The ASTRA folder contains the evaluation functions needed to compute the adjusted scores.
  - The ASPERA folder contains the questionnaires in JSON format.
    - ASPERA-10K.json: full-size benchmark (10.000 questionnaires, 40.000 queries)
    - ASPERA-500.json: benchmark used in the paper (500 questionnaires, 2.000 queries)
    - metadata.json: contains all configurations with their characteristics (domain, dataset, etc.)
    - eligibility.json: for each query, this file maps all configurations in metadata.json that can be used for that specific query. this file can be used to generate new benchmarks if needed.
  - Data contains the raw datasets from the primary data sources (TSB-AD and SHAD)
  - detectors-questionnaire contains the script to run the experiment for traditional detectors. All the associated outputs will be saved in this folder
  - llm-questionnaire contains the script to run the experiment for llms. this folder also contains the pre-computed chatts_descriptions. All the associated outputs will be saved in this folder.
  - utils/detectors contains all necessary files to run the traditional detectors, including all implementations from TSB-AD
  - utils/llms contains all necessary files to run the llms

Please note that, in order to run the llm, a keys.env file with the API keys is required. 

## LLM Experiments

The experiment script runs the LLM-based evaluation on the selected questionnaires. It queries the selected model using the specified time-series representation and evaluates its responses across the four tasks.

### Configuration

The following parameters can be modified at the beginning of the script:

| Parameter | Description | Available values |
|---|---|---|
| `INPUT_FILE` | JSON file containing the questionnaires. | Path to JSON file |
| `CONFIG_FILE` | JSON file containing the experiment configurations. | Path to JSON file |
| `MODEL` | LLM used for the experiments. | `mistral`, `claude`, `gemini`, `grok`, `llama`, `mistral_thinking`, `claude_thinking`, `mistral4` |
| `TS_REPRESENTATION` | Primary representation of the time series. | `image`, `llm_text`, `chatts_text` |
| `EXTRA` | Additional modality provided to the model. | `ts_only`, `features`, `spectral_image`, `pamap_image` |
| `SEED` | Random seed for reproducibility. | Integer |

**TS_REPRESENTATION:**
- `image`: the time series is provided as a plot.
- `llm_text`: the time series is described in natural language by an LLM.
- `chatts_text`: a pre-generated ChatTS description is used.

**EXTRA:**
- `ts_only`: no additional information.
- `features`: statistical and time-series features.
- `spectral_image`: spectral representation.
- `pamap_image`: matrix profile representation.

### Outputs

All outputs are saved in the `outputs/` directory, located next to the experiment script.

The directory structure is:

```text
outputs/
├── results/
│   └── results_<MODEL>_<TS_REPRESENTATION>_<EXTRA>.csv
├── description_costs/
│   └── description_costs_<MODEL>_<TS_REPRESENTATION>_<EXTRA>.csv
└── rendered/
    └── <MODEL>_<TS_REPRESENTATION>_<EXTRA>/
        └── <questionnaire_id>/
            ├── <task>_raw.png
            ├── <task>_<extra>.png
            ├── <task>_raw_response.txt
            └── <task>_thinking.txt
```

## Anomaly Detector Experiments

The experiment script runs anomaly detection models on the selected questionnaires. For each questionnaire, it applies the selected detector to the corresponding time series, derives predictions for the four evaluation tasks, and evaluates the results against the ground truth.

### Configuration

The following parameters can be modified at the beginning of the script:

| Parameter | Description | Available values |
|---|---|---|
| `MODEL_POOL` | List of anomaly detection models to evaluate. | List of supported model names |
| `TRAIN_RATIO` | Fraction of the time series used for training by semi-supervised models. | Float between 0 and 1 |
| `INPUT_FILE` | JSON file containing the questionnaires. | Path to JSON file |
| `CONFIG_FILE` | JSON file containing the experiment configurations. | Path to JSON file |

**MODEL_POOL:**

The `MODEL_POOL` parameter specifies which anomaly detectors are evaluated. Multiple models can be included in the list to run experiments with different detectors.

Models listed in `SEMISUPERVISE_MODELS` are treated as semi-supervised: they are trained on the first `TRAIN_RATIO` fraction of the time series and then used to score the entire series. All other models are treated as unsupervised.

The `MODEL_NAME_ALIASES` dictionary handles differences between the model names used in the experiments and those expected by the underlying library.

### Outputs

All outputs are saved in the `outputs/` directory, located next to the experiment script.

The directory structure is:

```text
outputs/
├── results/
│   └── results_sota_<MODEL>.csv
└── anomaly_scores/
    └── <MODEL>/
        ├── <questionnaire_id>_<task>.npy
        └── ...
