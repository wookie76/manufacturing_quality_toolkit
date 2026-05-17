# NCMR Pattern Discovery Report

**Selected k:** 6
**Grouped rows clustered:** 135

> KMeans clusters are exploratory pattern groups only. They do not prove root cause, containment need, or process ownership.

|   cluster |   groups |   events |   total_qty |   avg_qty |   scrap_rate |   repeat_rate |   rma_rate |   tolerance_text_rate |   inch_mark_rate |   unique_parts | eda_label                      | warning                                                                                                                    |
|----------:|---------:|---------:|------------:|----------:|-------------:|--------------:|-----------:|----------------------:|-----------------:|---------------:|:-------------------------------|:---------------------------------------------------------------------------------------------------------------------------|
|         2 |        3 |      235 |        2831 |  12.2046  |     0.662391 |      0.164447 | 0.0497538  |             0.647186  |       0.18844    |            235 | high scrap, higher quantity    | KMeans clusters are exploratory pattern groups only. They do not prove root cause, containment need, or process ownership. |
|         1 |       65 |      166 |        1147 |   7.00274 |     0.651371 |      0.164274 | 0.00649573 |             0.794196  |       0.104714   |            166 | high scrap, higher quantity    | KMeans clusters are exploratory pattern groups only. They do not prove root cause, containment need, or process ownership. |
|         0 |       48 |       77 |         691 |   8.38681 |     0.835417 |      0.177083 | 0.0104167  |             0.0434028 |       0.00347222 |             77 | high scrap, higher quantity    | KMeans clusters are exploratory pattern groups only. They do not prove root cause, containment need, or process ownership. |
|         3 |       17 |       20 |         192 |  10.3627  |     0.705882 |      0.22549  | 0          |             1         |       0.95098    |             20 | high scrap                     | KMeans clusters are exploratory pattern groups only. They do not prove root cause, containment need, or process ownership. |
|         5 |        1 |        1 |         154 | 154       |     0        |      0        | 0          |             0         |       0          |              1 | mixed pattern                  | KMeans clusters are exploratory pattern groups only. They do not prove root cause, containment need, or process ownership. |
|         4 |        1 |        1 |           1 |   1       |     1        |      0        | 1          |             1         |       0          |              1 | high scrap, customer/RMA-heavy | KMeans clusters are exploratory pattern groups only. They do not prove root cause, containment need, or process ownership. |

## Guardrails
- Grouped features only, not raw row clustering.
- Similarity is not causality.
- Verify with process evidence.