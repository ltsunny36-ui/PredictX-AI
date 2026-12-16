# PredictX-AI: Data Analysis Report

## Dataset Overview

- Total records: 10000
- Total columns: 14
- Missing values: 0
- Duplicate records: 0

## Machine Failure Distribution

- Normal machines: 9661
- Failed machines: 339
- Failure percentage: 3.39%

## Machine Type Distribution

| Type   |   count |
|:-------|--------:|
| L      |    6000 |
| M      |    2997 |
| H      |    1003 |

## Failure Rate by Type

| Type   |   Machine failure |
|:-------|------------------:|
| H      |              2.09 |
| L      |              3.92 |
| M      |              2.77 |

## Numeric Feature Statistics

|       |   Air temperature [K] |   Process temperature [K] |   Rotational speed [rpm] |   Torque [Nm] |   Tool wear [min] |
|:------|----------------------:|--------------------------:|-------------------------:|--------------:|------------------:|
| count |               10000   |                  10000    |                 10000    |      10000    |          10000    |
| mean  |                 300   |                    310.01 |                  1538.78 |         39.99 |            107.95 |
| std   |                   2   |                      1.48 |                   179.28 |          9.97 |             63.65 |
| min   |                 295.3 |                    305.7  |                  1168    |          3.8  |              0    |
| 25%   |                 298.3 |                    308.8  |                  1423    |         33.2  |             53    |
| 50%   |                 300.1 |                    310.1  |                  1503    |         40.1  |            108    |
| 75%   |                 301.5 |                    311.1  |                  1612    |         46.8  |            162    |
| max   |                 304.5 |                    313.8  |                  2886    |         76.6  |            253    |

## Failure Mode Counts

|     |   Count |
|:----|--------:|
| TWF |      46 |
| HDF |     115 |
| PWF |      95 |
| OSF |      98 |
| RNF |      19 |

## Charts

![Chart 1](charts/01_failure_distribution.png)

![Chart 2](charts/02_failure_rate_by_type.png)

![Chart 3](charts/03_feature_histograms.png)

![Chart 4](charts/04_healthy_vs_failed_boxplots.png)

![Chart 5](charts/05_correlation_heatmap.png)

