# RVL-CDIP Model Comparison Report

Test set: 2000 held-out documents across 16 classes.

## Metrics

| model                       |   accuracy |   precision_weighted |   recall_weighted |   f1_weighted |   f1_macro |   train_seconds |   infer_ms_per_doc |
|:----------------------------|-----------:|---------------------:|------------------:|--------------:|-----------:|----------------:|-------------------:|
| DistilBERT (fine-tuned)     |     0.7180 |               0.7285 |            0.7180 |        0.7190 |     0.7190 |        176.6266 |             1.7314 |
| TF-IDF + SVM                |     0.7020 |               0.7110 |            0.7020 |        0.7012 |     0.7012 |          6.0325 |             0.2329 |
| MiniLM + LogisticRegression |     0.6195 |               0.6177 |            0.6195 |        0.6134 |     0.6134 |         11.3544 |             1.2370 |

**Best F1 (weighted): DistilBERT (fine-tuned)**

## TF-IDF + SVM

![confusion matrix](confusion_tfidf_svm.png)

596 misclassified / 2000 test samples (29.8% error rate). Full list: `errors_tfidf_svm.csv`

Most-confused class pairs:

| true_label             | pred_label        |   count |
|:-----------------------|:------------------|--------:|
| budget                 | handwritten       |      27 |
| letter                 | handwritten       |      17 |
| resume                 | questionnaire     |      14 |
| specification          | file_folder       |      14 |
| scientific_publication | form              |      14 |
| scientific_report      | handwritten       |      11 |
| letter                 | budget            |      10 |
| resume                 | scientific_report |      10 |
| budget                 | resume            |       9 |
| file_folder            | specification     |       9 |

## DistilBERT (fine-tuned)

![confusion matrix](confusion_distilbert.png)

564 misclassified / 2000 test samples (28.2% error rate). Full list: `errors_distilbert.csv`

Most-confused class pairs:

| true_label             | pred_label             |   count |
|:-----------------------|:-----------------------|--------:|
| scientific_publication | form                   |      31 |
| specification          | file_folder            |      27 |
| budget                 | handwritten            |      19 |
| letter                 | handwritten            |      15 |
| news_article           | budget                 |      14 |
| resume                 | questionnaire          |      14 |
| advertisement          | resume                 |      13 |
| letter                 | budget                 |      13 |
| form                   | scientific_publication |      12 |
| letter                 | news_article           |      10 |

## MiniLM + LogisticRegression

![confusion matrix](confusion_minilm.png)

761 misclassified / 2000 test samples (38.0% error rate). Full list: `errors_minilm.csv`

Most-confused class pairs:

| true_label             | pred_label             |   count |
|:-----------------------|:-----------------------|--------:|
| specification          | file_folder            |      25 |
| scientific_publication | form                   |      21 |
| resume                 | questionnaire          |      20 |
| budget                 | handwritten            |      18 |
| form                   | scientific_publication |      16 |
| letter                 | handwritten            |      15 |
| budget                 | news_article           |      14 |
| advertisement          | scientific_publication |      13 |
| file_folder            | specification          |      12 |
| advertisement          | resume                 |      11 |

## Recommendation

Based on weighted F1, **DistilBERT (fine-tuned)** performed best on this benchmark. Consider training time and per-document inference latency (above) when choosing which approach to promote into the live classifier service.