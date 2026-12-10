Customer Segmentation and Product Recommendations

Which customers actually matter to a shop, and what should we show them next?

This is a college ML project (AI and Machine Learning course) built on the UCI Online Retail dataset: about a year of transactions from a UK-based online gift retailer. The goal was simple. Group customers into meaningful segments using only their purchase history, then check whether those segments are real or just a pretty clustering.

What I found
Out of 541,909 raw rows, 397,884 were usable after cleaning. They cover 4,338 identified customers.
About 1 in 6 customers (16.5%, the "VIP Champions") bring in roughly two thirds of the revenue (64.9%).
The segments hold up over time. I rebuilt them using only data before 9 September 2011 and looked at the next three months. Customers in the top segment came back 93.5% of the time and spent 3,493 on average. The lowest segment came back 37.7% of the time and spent 312.
K-Means with 4 clusters is fairly stable. Re-running it with different seeds and on random 80% subsamples gave an Adjusted Rand Index of about 0.93 to 0.94.
Segment-specific product rules beat a plain "most popular items" list in a held-out test: 18.5% hit-rate at 5 recommendations versus 12.5% for global popularity (2,609 customers, last invoice hidden).
A small group of 64 customers (1.5%) accounts for 30.8% of revenue. These look like wholesale buyers and DBSCAN flags them as outliers.

Customer share vs revenue share Temporal validation Recommender evaluation

How it works
Clean the data. Remove rows with no CustomerID, cancellations and zero or negative prices.
Look around. Monthly revenue, top countries and top products.
Build RFM features. Recency (days since last order), Frequency (number of orders) and Monetary (total spend). These are very skewed, so they are log-transformed and scaled first. Monetary skew drops from 19.3 to 0.39.
Pick K and cluster. Elbow, silhouette and Davies-Bouldin scores, plus what makes business sense. K-Means with K = 4 gives four segments: VIP Champions, Regular Customers, New / Promising and At-Risk / Lost.
Cross-check. Hierarchical clustering, PCA, DBSCAN and a simple rule-based RFM quartile scoring.
Mine product rules per segment. Apriori, compared with FP-Growth. Only 2.8% of the rules are shared by all four segments, so what people buy together really does differ by segment.
Predict segments for new customers. Decision Tree, Random Forest and KNN classifiers.
Recommend. The recommender uses the customer's segment and past purchases, and falls back to the segment's best-sellers when there are no matching rules.
Evaluate. Temporal validation, stability checks and the held-out recommender test.
Check	Result
K-Means silhouette / Davies-Bouldin (K=4, log-scaled)	0.337 / 1.01
Random Forest, 5-fold CV macro-F1	0.972
KNN (k=7), 5-fold CV macro-F1	0.977
K-Means vs Hierarchical agreement (ARI)	0.248
K-Means vs rule-based RFM quartiles (ARI)	0.426
Things to keep in mind
This is one UK retailer over one year, and many of its customers are wholesalers. The segments may not carry over to other businesses.
About a quarter of the raw rows had no CustomerID and were left out, so the segments describe identified customers only.
Only three features are used. Product categories, returns and customer tenure are ignored.
The classifiers are trained on the K-Means labels, so their high accuracy shows the clusters are reproducible, not that they match some ground truth. The temporal validation is the real external check.
In the recommender test, segment labels were computed on the full data, including the hidden invoices, which may slightly favour the segment-based methods. It is one offline split and the gains are modest.
The future window covers the pre-Christmas peak, so the absolute return rates are higher than normal. Compare segments with each other, not with other datasets.
Run it yourself
Download online_retail.csv (UCI Online Retail dataset) and put it next to the notebook.
Install the libraries:
pip install pandas numpy scikit-learn mlxtend matplotlib scipy
Open CustomerSegmentation_analysis.ipynb in Jupyter or Google Colab and run all cells. Figures and metrics are saved in results/.
What is in this repo
CustomerSegmentation_analysis.ipynb   the full analysis
results/                              figures, metrics (numbers.json), rules, cluster assignments
report/                               project report

Built with Python, pandas, NumPy, scikit-learn, mlxtend, SciPy and Matplotlib.
