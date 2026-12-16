# Understanding the Visual Analytics in PredictX-AI

PredictX-AI uses interactive and static visualizations to help users understand machine operating conditions, identify unusual patterns, and interpret machine failure predictions.

## 1. Current Failure Probability

**Graph Type:** Horizontal Bar Chart

This chart displays the model's predicted probabilities for two possible outcomes:

- No Failure (0)
- Machine Failure (1)

**How to interpret it:**
- A longer bar indicates a higher predicted probability.
- The two probabilities sum to 100% when the model returns normalized probabilities for both classes.
- A higher machine failure probability indicates greater predicted risk according to the trained model.

## 2. Current Inputs vs. Normal Reference

**Graph Type:** Diverging Bar Chart

This chart compares the user's current machine operating parameters with the average values of non-failing machines in the training dataset.

**How to interpret it:**
- The 0% reference line represents the average value for non-failing machines.
- Positive values indicate measurements above the reference average.
- Negative values indicate measurements below the reference average.
- Larger differences indicate greater deviation from the reference.

A deviation does not automatically indicate machine failure.

## 3. Failure Distribution and Failure Rate by Type

**Graph Type:** Vertical Bar Charts

These visualizations summarize failure patterns across the dataset.

**How to interpret them:**
- Taller bars represent higher counts or percentages.
- Failure distribution compares healthy and failed machine records.
- Failure rate by type compares failure patterns among machine types L, M, and H.

These charts provide an overview of historical dataset patterns.

## 4. Feature Histograms

**Graph Type:** Histograms

Histograms show the distribution of numerical machine operating parameters, such as temperature, rotational speed, torque, and tool wear.

**How to interpret them:**
- Taller bars represent ranges containing more observations.
- Shorter bars represent less frequent ranges.
- The red dashed line indicates the user's current input.
- Inputs in less populated regions may be unusual compared with historical observations.

## 5. Healthy vs. Failed Boxplots

**Graph Type:** Boxplots

These charts compare numerical operating parameters between healthy and failed machine records.

**How to interpret them:**
- The box represents the middle 50% of observations.
- The central line represents the median.
- Whiskers represent the range defined by the plotting configuration.
- Individual points may represent outliers.
- The user's input can be compared with the distributions of both groups.

## 6. Correlation Heatmap

**Graph Type:** Correlation Heatmap

The heatmap displays relationships between numerical variables in the dataset.

**How to interpret it:**
- Positive correlation means two variables tend to increase together.
- Negative correlation means one variable tends to decrease as the other increases.
- Correlation near zero indicates a weak linear relationship.
- The failure variable can be examined to understand which numerical features are associated with failure records.

Correlation does not establish causation.

## Conclusion

The visual analytics module makes PredictX-AI easier to understand by combining historical dataset analysis with dynamic machine learning predictions.

Together, these visualizations help users examine operating conditions, understand predicted failure probabilities, and interpret potential maintenance risks.

The system is designed as a predictive maintenance support tool, helping users make more informed maintenance decisions.
