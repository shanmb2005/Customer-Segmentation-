# Customer Segmentation Analysis

## Project Objective
This project groups customers based on their spending behavior using unsupervised machine learning. The goal is to identify meaningful customer segments so a business can better understand its audience and target marketing efforts more effectively.

## Technologies Used
- Python
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## Dataset Columns
The project uses the following columns from the dataset:
- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

## Steps Followed
1. Load the dataset from the data folder.
2. Check for missing values, duplicate rows, and data types.
3. Clean the dataset where necessary.
4. Perform exploratory data analysis (EDA).
5. Select important features for clustering.
6. Standardize the selected features using StandardScaler.
7. Apply the Elbow Method to choose the number of clusters.
8. Train a KMeans model with 5 clusters.
9. Save the final clustered dataset and generate visualizations.

## How to Run the Project
1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the main script:
   ```bash
   python main.py
   ```
3. The outputs will be saved in the outputs folder.

## Final Insights
The clustering model helps reveal customer groups based on income and spending habits. These insights can support better marketing strategies, product recommendations, and customer retention planning.
