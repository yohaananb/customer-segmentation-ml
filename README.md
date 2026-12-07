# Customer Segmentation: Comparing Machine Learning Approaches

**Which customer groups behave differently, and which segmentation method finds the most useful groups?**

This project segments the customers of a UK online retailer from 392,692 transaction lines. The plan is to apply several clustering approaches to the same customer features and compare them on both statistical quality and business usefulness.

> 🚧 **Work in progress.** Data preparation and the first model (Autoencoder + K-Means) are complete. The other models are being added one at a time; see the [Roadmap](#roadmap).

---

## Results so far

### Customer segments (Autoencoder + K-Means, K = 3)

| Segment | Customers | Share | Recency (days) | Orders | Spend (median) | Distinct products | Active months |
|---|---|---|---|---|---|---|---|
| **Loyal High-Value** | 623 | 14.4% | 27 | 13.1 | £3,717 | 107 | 7.0 |
| **Regular Mid-Value** | 2,072 | 47.8% | 63 | 4.0 | £926 | 82 | 3.3 |
| **One-Time Lapsed** | 1,638 | 37.8% | 155 | 1.1 | £266 | 18 | 1.1 |

*Values are segment means, except Spend, which is the median.*

**Key takeaways**
- **14% of customers are the core of the business.** They buy about every month, order 13 times on average and spend roughly four times more than a regular customer.
- **Almost 4 in 10 customers bought once and never came back.** Their last purchase was about 5 months before the end of the data. They are the obvious target for a win-back campaign.
- **The "One-Time Lapsed" group hides a small group of bulk buyers.** Its average line value (£57.6) and quantity per line (35) are far above its medians (£17.7 and 10). With K = 4, these customers split into their own cluster of 283. It is a small but distinct group worth studying separately.

![Segment profile heatmap](results/ae_kmeans_k3_profile_heatmap.png)

### Model metrics

| Model | Space clustered | K | Silhouette ↑ | Davies-Bouldin ↓ | Smallest cluster |
|---|---|---|---|---|---|
| Autoencoder + K-Means | 3-D latent space | 3 | 0.441 | 0.898 | 14.4% |
| K-Means (baseline) | Scaled features | – | *pending* | *pending* | – |
| PCA + K-Means | Principal components | – | *pending* | *pending* | – |
| Gaussian Mixture Model | Scaled features | – | *pending* | *pending* | – |
| Hierarchical (Ward) | Scaled features | – | *pending* | *pending* | – |

**Why K = 3:** K = 2 has the best silhouette score (0.520), but it only separates active customers from inactive ones. K = 3 adds a clearly interpretable high-value group, still has a good silhouette score, and no cluster is too small to act on.

![Choosing K](results/ae_kmeans_k_selection.png)

---

## Approach

### 1. Data preparation (`notebooks/01_eda_rfm.ipynb`)

- **Exploratory analysis:** missing values, duplicates, distributions, outliers, and sales patterns by month, weekday and country.
- **Data quality fix:** the original `DayOfWeek` and `InvoiceMonth` columns contained timestamps mixed in with day and month names, so both were rebuilt from `InvoiceDate`.
- **Cleaning:** removed 1,539 non-product lines (postage, manual adjustments, bank charges) and 2 extreme orders of 50,000 units or more. This removed 0.4% of rows and 4.45% of revenue.
- **Feature engineering:** built 8 features per customer for 4,333 customers:

| Feature | Meaning |
|---|---|
| `Recency` | Days since last purchase |
| `Frequency` | Number of distinct orders |
| `Monetary` | Total spend |
| `AvgLineValue` | Average value per order line |
| `AvgQtyPerLine` | Average quantity per order line |
| `ProductDiversity` | Number of distinct products bought |
| `PurchaseSpan` | Days between first and last purchase |
| `ActiveMonths` | Number of months with at least one purchase |

### 2. Autoencoder + K-Means (`notebooks/02_autoencoder_kmeans.ipynb`)

- **Preprocessing:** `log1p` transform to reduce heavy right skew, then standardization.
- **Autoencoder:** 8 → 16 → 8 → **3** → 8 → 16 → 8 (ReLU, MSE loss, Adam, 100 epochs). The validation loss was 0.079 and the overall reconstruction MSE was 0.075.
- **Latent space:** the 3 latent dimensions are interpretable. Dimensions 1 and 2 capture engagement (purchase span, product diversity, frequency), and dimension 3 captures basket size (line value, quantity per line).
- **Clustering:** K-Means on the latent space for K = 2 to 6, evaluated with silhouette, Davies-Bouldin, cluster sizes, per-cluster diagnostics, and stability against clustering on the standardized latent space.

---

## Roadmap

- [x] EDA, cleaning and feature engineering
- [x] Autoencoder + K-Means
- [ ] K-Means on the scaled features (baseline)
- [ ] PCA + K-Means
- [ ] Gaussian Mixture Model and hierarchical clustering
- [ ] Fair comparison of all models (see the methodology note)
- [ ] Classifier to assign new customers to an existing segment
- [ ] Business recommendations for each segment

**Methodology note:** silhouette scores computed in different spaces (latent space, PCA space, original features) are not directly comparable. For the final comparison, every model's labels will be evaluated in the same space, the scaled 8-feature matrix. The comparison will also include stability across random seeds and how interpretable the resulting segments are.

---

## Repository structure

```
├── data/
│   └── RFM_customer_data.csv        # Customer-level features (output of notebook 01)
├── notebooks/
│   ├── 01_eda_rfm.ipynb             # EDA, cleaning, feature engineering
│   └── 02_autoencoder_kmeans.ipynb  # Autoencoder, latent space, K-Means
└── results/                         # Figures, segment tables, trained models
```

## Data

Preprocessed version of the Online Retail dataset, obtained from Hugging Face. It is derived from the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (CC BY 4.0) and contains transactions from a UK online retailer between December 2010 and December 2011: 392,692 lines with valid sales and a customer ID, plus `InvoiceMonth`, `DayOfWeek` and `TotalPrice` columns.

The raw transaction file (45 MB) is not included in this repo. Download it and place it at `data/OnlineRetail.csv` to rerun notebook 01. Notebook 02 runs directly from the included `data/RFM_customer_data.csv`.

> Chen, D., Sain, S. L., & Guo, K. (2012). Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining. *Journal of Database Marketing & Customer Strategy Management*, 19(3), 197–208.

## Tools

Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · TensorFlow / Keras

---

**Yohana Núñez Benitez** · Data Science & Engineering student
[LinkedIn](https://www.linkedin.com/in/yohana-nunez33) · [GitHub](https://github.com/yohaananb)
