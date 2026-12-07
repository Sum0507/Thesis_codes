# Final RQ results on the cleaned 14,133-text dataset (leave-one-generator-out)
Kaggle runs: notebookf689ce17c4 v2 (RQ1-RQ3, Gemini cost $2.06), notebook0c39414b83 (RQ4 completion), notebookd66828feb5 (seeds 43/44).

## RQ1/RQ2 - Gemini rewrite + edit distance (200 texts per fold; thresholds from 300 validation texts)
Validation AUC (AI edited LESS): char 0.753, word 0.817, grapheme 0.761
| Test fold | AUC char | AUC word | AUC grapheme | MCC word | mean char dist human / AI |
|---|---|---|---|---|---|
| Gemini | 0.730 | 0.745 | 0.725 | 0.321 | 0.129 / 0.063 |
| ChatGPT | 0.531 | 0.568 | 0.537 | 0.252 | 0.156 / 0.163 |
| DeepSeek | 0.485 | 0.528 | 0.474 | -0.011 | 0.137 / 0.132 |
| Grok-4 Fast | 0.404 | 0.412 | 0.403 | -0.143 | 0.132 / 0.153 |
| Others | 0.473 | 0.507 | 0.472 | 0.071 | 0.140 / 0.152 |
| ALL (1,000) | 0.523 | 0.553 | 0.521 | 0.106 | 0.139 / 0.133 |

## RQ3 - same 1,000 texts, macro-F1 per fold and mean
| Model | ChatGPT | DeepSeek | Gemini | Grok | Others | mean F1 | mean MCC | mean AUC |
|---|---|---|---|---|---|---|---|---|
| Gemini zero-shot | 0.905 | 0.945 | 0.980 | 0.965 | 0.960 | 0.951 | 0.903 | 0.969 |
| XLM-R LoRA | 0.792 | 0.992 | 0.937 | 0.980 | 0.982 | 0.937 | 0.883 | 0.974 |
| XLM-R full | 0.794 | 0.980 | 0.935 | 0.990 | 0.962 | 0.932 | 0.876 | 0.974 |
| BanglaBERT full | 0.777 | 0.980 | 0.915 | 0.980 | 0.992 | 0.929 | 0.875 | 0.987 |
| BanglaBERT LoRA | 0.769 | 0.995 | 0.894 | 0.990 | 0.985 | 0.927 | 0.873 | 0.958 |
| TF-IDF + LR | 0.786 | 0.960 | 0.905 | 0.950 | 0.970 | 0.914 | 0.836 | 0.958 |
| DistilBERT full | 0.777 | 0.935 | 0.915 | 0.965 | 0.945 | 0.907 | 0.828 | 0.967 |
| DistilBERT LoRA | 0.764 | 0.952 | 0.870 | 0.960 | 0.937 | 0.897 | 0.806 | 0.964 |

## RQ4 - MCC, efficiency, ensemble (5 generator folds; seeds 43/44)
| Model | macro-F1 | MCC | AUC | trainable params | efficiency (F1/M) |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.906 | 0.820 | 0.959 | 42,453 | 21.34 |
| BanglaBERT full | 0.920 | 0.861 | 0.986 | 110.62M | 0.008 |
| BanglaBERT LoRA | 0.916 | 0.858 | 0.948 | 1.18M | 0.775 |
| XLM-R full | 0.921 | 0.860 | 0.971 | 278.05M | 0.003 |
| XLM-R LoRA | 0.922 | 0.860 | 0.962 | 1.18M | 0.780 |
| DistilBERT full | 0.894 | 0.808 | 0.967 | 135.33M | 0.007 |
| DistilBERT LoRA | 0.892 | 0.803 | 0.966 | 0.89M | 1.006 |
| Majority-vote ensemble | 0.926 | 0.872 | 0.969 | - | - |
Ensemble macro-F1 per fold: ChatGPT 0.744, DeepSeek 0.987, Gemini 0.917, Grok 0.996, Others 0.987.

## RQ4 - leave-one-domain-out (seed 42), macro-F1 (MCC)
| Model | Politics & news | Opinion/culture/religion | Lifestyle & health | Education & tech | mean |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.594 (0.37) | 0.682 (0.38) | 0.732 (0.47) | 0.716 (0.44) | 0.681 |
| BanglaBERT full | 0.917 (0.84) | 0.929 (0.86) | 0.945 (0.89) | 0.870 (0.76) | 0.915 |
| BanglaBERT LoRA | 0.927 (0.86) | 0.908 (0.82) | 0.936 (0.87) | 0.879 (0.77) | 0.913 |
| XLM-R full | 0.894 (0.79) | 0.899 (0.80) | 0.908 (0.82) | 0.894 (0.80) | 0.899 |
| DistilBERT full | 0.875 (0.76) | 0.859 (0.72) | 0.871 (0.75) | 0.841 (0.70) | 0.862 |
