# AI Development Course Assignment: KMeans & Random Forest Models

This repository contains the solutions for a university assignment focusing on machine learning models. The assignment includes three main parts:

1.  **KMeans Clustering**: Customer segmentation based on spending habits.
2.  **Random Forest for Housing Prices**: Predicting house prices using a Random Forest Regressor.
3.  **Random Forest for Heart Attack Prediction**: Predicting the risk of heart attack using a Random Forest Classifier.

---

## Repository Structure

The repository is organized as follows:

```
.├── ProjectHeartattackdata.csv
├── Projecthousingdata.csv
├── README.md
├── heart_attack_feature_importance.png
├── heart_attack_model_evaluation.png
├── heart_attack_random_forest.py
├── housing_feature_importance.png
├── housing_model_evaluation.png
├── housing_random_forest.py
├── kmeans_clusters.png
├── kmeans_data.csv
├── kmeans_clustering_solution.ipynb
├── elbow_method.png
└── run_kmeans.py
```

-   **`ProjectHeartattackdata.csv`**: Dataset for the heart attack prediction task.
-   **`Projecthousingdata.csv`**: Dataset for the housing price prediction task.
-   **`kmeans_data.csv`**: Dataset for the KMeans clustering task.
-   **`*.py`**: Python scripts containing the model implementation.
-   **`*.ipynb`**: Jupyter Notebook with the KMeans solution.
-   **`*.png`**: Output images (visualizations, feature importance, etc.).

---

## Part 1: KMeans Clustering for Customer Segmentation

This part focuses on segmenting customers into distinct groups based on their annual income and spending score.

### Dataset

-   `kmeans_data.csv`

### Results

The optimal number of clusters was found to be **5** using the Elbow Method.

![Elbow Method](elbow_method.png)

The resulting clusters are visualized below:

![KMeans Clusters](kmeans_clusters.png)

### How to Run

To run the KMeans clustering analysis, you can either execute the Jupyter Notebook or the Python script:

```bash
# Option 1: Run the Jupyter Notebook
jupyter notebook kmeans_clustering_solution.ipynb

# Option 2: Run the Python script
python3.11 run_kmeans.py
```

---

## Part 2: Random Forest for Housing Price Prediction

This part involves building a Random Forest model to predict housing prices.

### Dataset

-   `Projecthousingdata.csv`

### Model & Results

A Random Forest Regressor was trained on the dataset. The model achieved an **R² score of 0.58** on the test set. The model showed signs of overfitting, as the training R² was significantly higher (0.95).

The most important features for predicting house prices are:

1.  **`sqft_living`** (Square footage of the living space)
2.  **`yr_built`** (Year the house was built)
3.  **`sqft_lot`** (Square footage of the lot)

![Housing Feature Importance](housing_feature_importance.png)
![Housing Model Evaluation](housing_model_evaluation.png)

### How to Run

To run the housing price prediction model:

```bash
python3.11 housing_random_forest.py
```

---

## Part 3: Random Forest for Heart Attack Prediction

This part focuses on building a Random Forest model to predict the risk of a heart attack.

### Dataset

-   `ProjectHeartattackdata.csv`

### Model & Results

A Random Forest Classifier was trained. In this medical context, **Recall** is the most important metric, as it's crucial to identify as many high-risk patients as possible, even at the cost of some false positives.

The model achieved a **Recall of 0.81** on the test set.

The most important features for predicting heart attack risk are:

1.  **`ca`** (Number of major vessels)
2.  **`thalachh`** (Maximum heart rate achieved)
3.  **`cp`** (Chest pain type)

![Heart Attack Feature Importance](heart_attack_feature_importance.png)
![Heart Attack Model Evaluation](heart_attack_model_evaluation.png)

### How to Run

To run the heart attack prediction model:

```bash
python3.11 heart_attack_random_forest.py
```
