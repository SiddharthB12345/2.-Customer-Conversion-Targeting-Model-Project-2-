Customer Conversion Prediction



Overview



This project explores how machine learning can be used to improve marketing campaign targeting by predicting which customers are most likely to convert. The goal was not simply to build a classifier, but to develop a ranking-based system that aligns directly with business constraints — specifically, selecting a limited number of high-probability customers under a fixed campaign budget.



The dataset contains structured customer-level data including demographic attributes, campaign characteristics, engagement behavior, and historical purchase signals. After removing identifiers and non-informative fields, the final modeling dataset included 14 usable features and a binary target variable (Conversion). The overall conversion rate was approximately 87.6%, creating a high-baseline environment where improvements must be evaluated carefully.



Understanding the Data



Before modeling, I examined how converters and non-converters differed across numeric and categorical features. Clear behavioral patterns emerged. Customers who spent more time on the site, opened and clicked emails more frequently, visited more pages per session, and had prior purchase history were substantially more likely to convert.



Campaign-related variables also showed variation, particularly campaign type. Conversion-oriented campaigns displayed higher observed conversion rates, though this required careful interpretation since campaign intent can influence outcomes.



Notably, demographic variables such as age, gender, and income showed comparatively weaker separation. This suggested that behavioral engagement signals would likely carry more predictive value than static demographic attributes.



Modeling Process



To ensure fair evaluation, I used a stratified 80/20 train-test split so both sets preserved the original conversion distribution. Numeric features were standardized, skewed monetary variables were log-transformed, and categorical features were one-hot encoded using a ColumnTransformer inside a scikit-learn Pipeline. This ensured preprocessing was consistent and leakage-free.



I began with a baseline Logistic Regression model. Rather than focusing on accuracy alone, I evaluated performance using metrics aligned with the business objective:



* ROC-AUC for overall ranking quality
* Precision@K to measure how well the model performs when selecting a fixed number of customers
* Lift@K to compare targeting performance against random selection



The Logistic Regression model achieved a ROC-AUC of approximately 0.76, indicating solid ranking capability. When selecting the top 200 customers ranked by predicted probability, the model achieved a Precision@200 of 0.965 and a Lift@200 of 1.10 — representing a 10% improvement over random targeting.



To test whether non-linear relationships could improve results, I trained a Random Forest model. While it improved global ranking performance (ROC-AUC ≈ 0.79), it did not outperform Logistic Regression on top-K targeting metrics. Since business decisions depend on selecting the highest-probability customers rather than global ranking, the simpler Logistic Regression model was retained.



What I Learned



This project reinforced an important lesson: improved global metrics do not necessarily translate into better decision performance.



Although Random Forest improved ROC-AUC, it did not improve Precision@K or Lift@K. This demonstrates that model selection should be aligned with the actual business objective, not just aggregate statistical metrics.



Feature interpretation from the final Logistic Regression model showed that engagement-related signals — such as time on site, email interaction, browsing depth, previous purchases, and loyalty indicators — were the strongest drivers of conversion. Demographic variables played a relatively minor role.



This highlights a broader insight: behavioral engagement tends to outperform demographic profiling when predicting near-term conversion behavior.



Business Perspective



From an operational standpoint, the final model provides a ranked list of customers ordered by predicted conversion probability. By targeting only the top 200 customers, marketing performance improves by approximately 10% relative to random selection.



The output of this project is not just a model, but an actionable targeting list that can be integrated into campaign workflows. The emphasis throughout was on aligning evaluation with resource constraints and providing a real-world decision-making operational workflow rather than just optimizing a single abstract metric.



How to Run

pip install -r requirements.txt  

python project\_2\_final.py

