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

- [ASTRA: A Unified Protocol](#astra-a-unified-protocol)
- [ASPERA: A TSAD Benchmark](#aspera-a-tsad-benchmark)
- [Experimental Setup](#experimental-setup)
- [Results and Findings](#results-and-findings)
- [Reasoning and Newer Models](#reasoning-and-newer-models)
- [Limitations](#limitations)
- [Research Directions](#research-directions)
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

## Limitations

### Evaluation Scale

The main experiments use ASPERA-500 rather than the full ASPERA-10K benchmark, primarily due to the monetary cost of proprietary LLM APIs.

### Direct Inference Only

The study focuses on single-call inference and does not evaluate more complex agentic solutions.

### LLM Coverage

The main evaluation considers four LLMs. A broader evaluation involving additional models and providers remains a future opportunity.

## Research Directions

### Rethinking Hybrid and Agentic Solutions

Combining LLMs and traditional detectors rather than treating them as competing approaches.

### Efficient LLM Usage

Reducing inference costs through smaller models and more compact input representations.

### TSAD on High-Dimensional Series

Developing better explainability techniques and multidimensional representations to identify anomalous dimensions.

### Time Series Representations for LLMs

Designing representations specifically tailored to TSAD and incorporating additional context.

### Dynamic Threshold Selection

Developing methods that automatically adapt anomaly thresholds to individual time series.

## Repository Structure

## Experiments

### LLM Experiments

#### `llm-questionnaire`

### SOTA Experiments

#### `sota-questionnaire`