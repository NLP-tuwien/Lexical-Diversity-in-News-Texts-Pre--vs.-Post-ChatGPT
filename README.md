# Lexical-Diversity-in-News-Texts-Pre--vs.-Post-ChatGPT

**Course:** Seminar – *Topic 5: Lexical Diversity in News Texts*
**Instructor:** Varvara Arzt
**Institution:** TU Wien
**Author:** Adriana González, Adriana Zambrano, Laura Somolinos, Joseph Heckel
**Semester:** Winter 2025

---

## Overview

This project investigates how **lexical diversity** in news texts has evolved over time, focusing on the potential influence of large language models such as ChatGPT. Specifically, we compare news articles written **before November 2022 (pre-ChatGPT)** and **after (post-ChatGPT)** to determine whether measurable changes in vocabulary richness, stylistic variety, or word usage have occurred since the emergence of AI-assisted text generation

The goal is to identify whether there is a **quantifiable linguistic shift** in modern journalism that could be associated with AI-influenced writing patterns.

---

## Background

**Lexical diversity** reflects how varied the vocabulary is within a text.

* High lexical diversity → greater variety of unique words.
* Low lexical diversity → more repetition and reliance on frequent terms.

Several metrics can capture this diversity, including:

* **TTR (Type-Token Ratio):** proportion of unique words to total words.
* **HD-D (Hypergeometric Distribution Diversity):** length-robust estimate of vocabulary variety.
* **MTLD (Measure of Textual Lexical Diversity)** and **entropy-based measures**, which offer more nuanced insights into stylistic variation.

---

## Data

The datasets are drawn from the **Leipzig Corpora Collection**, using **monolingual news datasets** in at least **two languages** (e.g., English and Spanish).
For each language, two temporal subsets are considered:

* **Pre-ChatGPT period:** before November 2022
* **Post-ChatGPT period:** after November 2022

These datasets enable cross-linguistic and temporal comparisons.

---

## Methodology

1. **Preprocessing**

   * Tokenization, lemmatization, and normalization of text.
   * Removal of punctuation, stopwords, and non-alphabetic tokens.
   you can find the pre-processed data in this link: [`preprocessed data`](https://drive.google.com/drive/folders/1Y-8c4F9tnPVpbZrz471i7BANlOOlY4cy?usp=sharing) 

2. **Lexical Diversity Analysis**

   * Compute multiple measures (TTR, HD-D, MTLD, entropy).
   * Compare robustness and sensitivity across time periods and languages.
   * Use the [`lexicalrichness`](https://pypi.org/project/lexicalrichness/) Python library for implementation.

3. **Classification Tasks**

   * Binary classification: *pre-ChatGPT* vs. *post-ChatGPT*.
   * Optional multi-class classification: yearly or grouped intervals.
   * Models: Logistic Regression, Random Forest, or Deep Learning (optional).
   * Evaluation: compare performance with raw diversity metrics.

4. **Qualitative Analysis**

   * Manual inspection of **misclassified texts** to explore stylistic or lexical anomalies.
   * Discussion of potential AI-influenced writing patterns.

---

## Research Questions

In addition to the baseline and quantitative/qualitative analyses, this project explicitly addresses the following question from the assignment list:

> **Q2. Can lexical diversity and related features reliably predict whether a text was written pre- or post-ChatGPT (binary classification)?**

---

## Expected Outcomes

* Identification of measurable changes in lexical richness and word choice in news writing.
* Evaluation of which metrics (TTR, HD-D, MTLD, entropy) best capture these shifts.
* Assessment of the reliability of lexical diversity as an indicator of AI-influenced text.
* Insights into how these trends differ across languages and morphological complexity.

---

## Tools & Libraries

* **Python** (≥ 3.10)
* `lexicalrichness` – for lexical diversity computation
* `pandas`, `numpy` – for data handling
* `matplotlib`, `seaborn` – for visualization
* `scikit-learn` or `PyTorch` – for classification tasks
  
---

## Preprocessing Decisions

During preprocessing, several important decisions were made that could affect the analysis:

* Stopwords selection: Removing stopwords of the sentence can vary its meaning, particularly in short sentences, altering the structure and lexical diversity. Therefore, our data was preprocessed considering this idea, with both cases of includign stop words in the process and not, in order to ensure good analysis. 

* Sentence filtering: Sentences shorter than 4 words were discarded to avoid noise from fragments or incomplete news headlines.

* Normalization choices: URLs, emails, numbers, punctuation, and non-alphabetic characters were removed; text was lowercased.

* Lemmatization: Performed using Stanza to reduce inflectional variation and better capture unique vocabulary.

* Chunked processing: For very large datasets, preprocessing was done in chunks to avoid GPU memory overflow and allow resumption after interruptions.

These preprocessing choices were documented because they directly influence the measures of lexical diversity, and slight changes in stopword selection or sentence filtering can change results on analysis.

---

## Timeline

* **Milestone 1:** Data selection and preprocessing
* **Milestone 2:** Computation of diversity metrics and baseline analysis
* **Milestone 3:** Classification modeling and error inspection
* **Milestone 4:** Final presentation and discussion of findings

---

## References

* McCarthy, P. M., & Jarvis, S. (2010). *MTLD, vocd-D, and HD-D: A validation study of sophisticated approaches to lexical diversity assessment.*
* Covington, M. A., & McFall, J. D. (2010). *Cutting the Gordian knot: The moving-average type-token ratio (MATTR).*
* Leipzig Corpora Collection: [https://corpora.uni-leipzig.de/](https://corpora.uni-leipzig.de/)
* *lexicalrichness* Python package: [https://pypi.org/project/lexicalrichness/](https://pypi.org/project/lexicalrichness/)




