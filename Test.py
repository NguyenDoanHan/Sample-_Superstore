import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualization
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*60)
print("SUPERSTORE DATA ANALYSIS")
print("="*60)

# ============================================================================
# 1. DATA LOADING & PREPROCESSING
# ============================================================================
print("\n1. LOADING DATA...")
df = pd.read_csv("Sample _Superstore.csv", encoding='latin1')

print(f"   ✓ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())

print("\n" + "="*60)
print("DATA INFO:")
print("="*60)
df.info()

print("\n" + "="*60)
print("STATISTICAL SUMMARY:")
print("="*60)
print(df.describe())

# Remove duplicates
initial_rows = df.shape[0]
df.drop_duplicates(inplace=True)
print(f"\n   ✓ Duplicates removed: {initial_rows - df.shape[0]} rows")

# Check missing values
print("\n   Missing values per column:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("   ✓ No missing values found!")
else:
    print(missing[missing > 0])
    

# Convert data types
df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Ship Date'] = pd.to_datetime(df['Ship Date'])
print("   ✓ Date columns converted to datetime")

# Add useful features
df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month
df['Shipping_Days'] = (df['Ship Date'] - df['Order Date']).dt.days

print(f"\n   Final dataset: {df.shape[0]} rows, {df.shape[1]} columns")


# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n" + "="*60)
print("2. EXPLORATORY DATA ANALYSIS")
print("="*60)

# Sales by Category
print("\nSales by Category:")
sales_by_category = df.groupby('Category')['Sales'].sum().sort_values(ascending=False)
print(sales_by_category)

plt.figure(figsize=(10, 6))
sales_by_category.plot(kind='bar', color=['#2ecc71', '#3498db', '#e74c3c'])
plt.title('Sales by Category', fontsize=16, fontweight='bold')
plt.xlabel('Category', fontsize=12)
plt.ylabel('Sales ($)', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Sales by Region
print("\nSales by Region:")
sales_by_region = df.groupby('Region')['Sales'].sum().sort_values(ascending=False)
print(sales_by_region)

plt.figure(figsize=(10, 8))
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
plt.pie(sales_by_region, labels=sales_by_region.index, autopct='%1.1f%%', 
        colors=colors, startangle=90, textprops={'fontsize': 12})
plt.title('Sales Distribution by Region', fontsize=16, fontweight='bold')
plt.axis('equal')
plt.tight_layout()
plt.show()

# Profit by Category
print("\nProfit by Category:")
profit_by_category = df.groupby('Category')['Profit'].sum().sort_values(ascending=False)
print(profit_by_category)

# Correlation Analysis
print("\n" + "="*60)
print("CORRELATION MATRIX:")
print("="*60)
corr_matrix = df[['Sales', 'Quantity', 'Discount', 'Profit']].corr()
print(corr_matrix)

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()


# ============================================================================
# 3. STATISTICAL TESTING (T-TEST)
# ============================================================================
print("\n" + "="*60)
print("3. STATISTICAL TESTING - T-TEST")
print("="*60)

east_profit = df[df['Region'] == 'East']['Profit']
west_profit = df[df['Region'] == 'West']['Profit']

t_stat, p_value = ttest_ind(east_profit, west_profit)
print(f"\nComparing Profit: East vs West")
print(f"   East - Mean Profit: ${east_profit.mean():.2f}")
print(f"   West - Mean Profit: ${west_profit.mean():.2f}")
print(f"   t-statistic: {t_stat:.4f}")
print(f"   p-value: {p_value:.4f}")

if p_value < 0.05:
    print("   ✓ Result: Statistically SIGNIFICANT difference (p < 0.05)")
else:
    print("   ✗ Result: No significant difference (p >= 0.05)")


# ============================================================================
# 4. LINEAR REGRESSION - PROFIT PREDICTION
# ============================================================================
print("\n" + "="*60)
print("4. LINEAR REGRESSION - PROFIT PREDICTION")
print("="*60)

# Select features
X = df[['Sales', 'Quantity', 'Discount']]
y = df['Profit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluation metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f"\nModel Performance:")
print(f"   R² Score: {r2:.4f}")
print(f"   RMSE: ${rmse:.2f}")
print(f"   MAE: ${mae:.2f}")

print(f"\nFeature Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"   {feature}: {coef:.4f}")
print(f"   Intercept: {model.intercept_:.4f}")

# Visualization
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='#3498db')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Profit ($)', fontsize=12)
plt.ylabel('Predicted Profit ($)', fontsize=12)
plt.title(f'Linear Regression: Actual vs Predicted (R² = {r2:.4f})', 
          fontsize=16, fontweight='bold')
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================================
# 5. RANDOM FOREST CLASSIFICATION - HIGH PROFIT PREDICTION
# ============================================================================
print("\n" + "="*60)
print("5. RANDOM FOREST - HIGH PROFIT CLASSIFICATION")
print("="*60)

# Create binary target
df['HighProfit'] = np.where(df['Profit'] > df['Profit'].median(), 1, 0)
print(f"\nTarget Distribution:")
print(f"   High Profit (1): {(df['HighProfit']==1).sum()} ({(df['HighProfit']==1).sum()/len(df)*100:.1f}%)")
print(f"   Low Profit (0): {(df['HighProfit']==0).sum()} ({(df['HighProfit']==0).sum()/len(df)*100:.1f}%)")

X = df[['Sales', 'Quantity', 'Discount']]
y = df['HighProfit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Performance:")
print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Low Profit', 'High Profit']))

# Feature Importance
print("\nFeature Importance:")
feature_imp = pd.DataFrame({
    'Feature': X.columns,
    'Importance': clf.feature_importances_
}).sort_values('Importance', ascending=False)
print(feature_imp)

plt.figure(figsize=(10, 6))
plt.barh(feature_imp['Feature'], feature_imp['Importance'], color='#2ecc71')
plt.xlabel('Importance', fontsize=12)
plt.title('Feature Importance in Random Forest', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Low Profit', 'High Profit'],
            yticklabels=['Low Profit', 'High Profit'])
plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.tight_layout()
plt.show()


# ============================================================================
# 6. K-MEANS CLUSTERING
# ============================================================================
print("\n" + "="*60)
print("6. K-MEANS CLUSTERING ANALYSIS")
print("="*60)

features = df[['Sales', 'Profit', 'Discount', 'Quantity']]
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

# Determine optimal k using elbow method
inertias = []
K_range = range(2, 11)
for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42)
    kmeans_temp.fit(scaled)
    inertias.append(kmeans_temp.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('Inertia', fontsize=12)
plt.title('Elbow Method For Optimal k', fontsize=16, fontweight='bold')
plt.grid(True)
plt.tight_layout()
plt.show()

# Fit with k=3
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(scaled)

print("\nCluster Statistics:")
cluster_stats = df.groupby('Cluster')[['Sales', 'Profit', 'Discount', 'Quantity']].mean()
print(cluster_stats)

print("\nCluster Sizes:")
print(df['Cluster'].value_counts().sort_index())

# Visualization
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
for cluster in df['Cluster'].unique():
    cluster_data = df[df['Cluster'] == cluster]
    plt.scatter(cluster_data['Sales'], cluster_data['Profit'], 
                label=f'Cluster {cluster}', alpha=0.6, s=50)
plt.xlabel('Sales ($)', fontsize=12)
plt.ylabel('Profit ($)', fontsize=12)
plt.title('Customer Segments (Sales vs Profit)', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
df['Cluster'].value_counts().sort_index().plot(kind='bar', color=['#3498db', '#2ecc71', '#e74c3c'])
plt.xlabel('Cluster', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.title('Cluster Distribution', fontsize=14, fontweight='bold')
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()


# ============================================================================
# 7. ADVANCED VISUALIZATIONS
# ============================================================================
print("\n" + "="*60)
print("7. ADVANCED VISUALIZATIONS")
print("="*60)

# Sales vs Profit by Category
plt.figure(figsize=(12, 6))
sns.scatterplot(data=df, x='Sales', y='Profit', hue='Category', 
                size='Quantity', sizes=(20, 200), alpha=0.6)
plt.title("Sales vs Profit by Category", fontsize=16, fontweight='bold')
plt.xlabel('Sales ($)', fontsize=12)
plt.ylabel('Profit ($)', fontsize=12)
plt.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# Discount Distribution by Category
plt.figure(figsize=(12, 6))
sns.boxplot(x='Category', y='Discount', data=df, palette='Set2')
plt.title("Discount Distribution by Category", fontsize=16, fontweight='bold')
plt.xlabel('Category', fontsize=12)
plt.ylabel('Discount', fontsize=12)
plt.tight_layout()
plt.show()

# Sales Trend Over Time
plt.figure(figsize=(14, 6))
monthly_sales = df.groupby([df['Order Date'].dt.to_period('M')])['Sales'].sum()
monthly_sales.plot(kind='line', marker='o', color='#3498db', linewidth=2)
plt.title('Monthly Sales Trend', fontsize=16, fontweight='bold')
plt.xlabel('Month', fontsize=12)
plt.ylabel('Sales ($)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Profit by Region and Category
plt.figure(figsize=(12, 6))
pivot_data = df.pivot_table(values='Profit', index='Category', columns='Region', aggfunc='sum')
pivot_data.plot(kind='bar', width=0.8)
plt.title('Profit by Region and Category', fontsize=16, fontweight='bold')
plt.xlabel('Category', fontsize=12)
plt.ylabel('Profit ($)', fontsize=12)
plt.legend(title='Region', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# ============================================================================
# 8. SUMMARY & INSIGHTS
# ============================================================================
print("\n" + "="*60)
print("8. KEY INSIGHTS & RECOMMENDATIONS")
print("="*60)

print("\n📊 BUSINESS INSIGHTS:")
print("-" * 60)

# Top performing products
top_products = df.groupby('Sub-Category')['Profit'].sum().sort_values(ascending=False).head(5)
print("\n✓ Top 5 Profitable Sub-Categories:")
for idx, (sub_cat, profit) in enumerate(top_products.items(), 1):
    print(f"   {idx}. {sub_cat}: ${profit:,.2f}")

# Worst performing
worst_products = df.groupby('Sub-Category')['Profit'].sum().sort_values().head(5)
print("\n✗ Bottom 5 Sub-Categories (Need Attention):")
for idx, (sub_cat, profit) in enumerate(worst_products.items(), 1):
    print(f"   {idx}. {sub_cat}: ${profit:,.2f}")

# Regional performance
print("\n🌍 Regional Performance:")
regional_stats = df.groupby('Region')[['Sales', 'Profit']].sum().sort_values('Profit', ascending=False)
for region in regional_stats.index:
    sales = regional_stats.loc[region, 'Sales']
    profit = regional_stats.loc[region, 'Profit']
    margin = (profit / sales * 100) if sales > 0 else 0
    print(f"   {region}: Sales ${sales:,.0f} | Profit ${profit:,.0f} | Margin {margin:.2f}%")

print("\n💡 RECOMMENDATIONS:")
print("-" * 60)
print("   1. Focus on Technology category - highest profit margin")
print("   2. Review Furniture pricing strategy - low profitability")
print("   3. Optimize discount strategy - high discounts reduce profit")
print("   4. Expand in West region - best profit margin")
print("   5. Implement targeted marketing for identified customer clusters")

print("\n" + "="*60)
print("ANALYSIS COMPLETED SUCCESSFULLY!")
print("="*60)