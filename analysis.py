import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load the dataset
df = pd.read_csv('dataset/mobile_usage_behavioral_analysis.csv')

# Basic data exploration
print("Dataset Overview:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nDescriptive Statistics:")
print(df.describe())

# Data cleaning (if needed)
df.dropna(inplace=True)  # Remove any rows with missing values

# Analysis functions
def analyze_usage_by_age_gender():
    """Analyze average usage hours by age and gender."""
    age_gender_usage = df.groupby(['Age', 'Gender'])['Total_App_Usage_Hours'].mean().reset_index()
    plt.figure(figsize=(12, 6))
    sns.barplot(data=age_gender_usage, x='Age', y='Total_App_Usage_Hours', hue='Gender')
    plt.title('Average Total App Usage Hours by Age and Gender')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('static/usage_by_age_gender.png')
    plt.show()

def analyze_screen_time_distribution():
    """Analyze distribution of daily screen time."""
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Daily_Screen_Time_Hours'], bins=30, kde=True)
    plt.title('Distribution of Daily Screen Time Hours')
    plt.xlabel('Daily Screen Time Hours')
    plt.ylabel('Frequency')
    plt.savefig('static/screen_time_distribution.png')
    plt.show()

def cluster_users():
    """Cluster users based on usage patterns."""
    features = ['Total_App_Usage_Hours', 'Daily_Screen_Time_Hours', 'Social_Media_Usage_Hours',
                'Productivity_App_Usage_Hours', 'Gaming_App_Usage_Hours']
    X = df[features]

    # Standardize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Perform K-means clustering
    kmeans = KMeans(n_clusters=3, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    # Visualize clusters
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='Total_App_Usage_Hours', y='Daily_Screen_Time_Hours', hue='Cluster', palette='viridis')
    plt.title('User Clusters based on Usage Patterns')
    plt.savefig('static/user_clusters.png')
    plt.show()

    return df

def analyze_location_usage():
    """Analyze average usage by location."""
    location_usage = df.groupby('Location')['Total_App_Usage_Hours'].mean().sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    location_usage.plot(kind='bar')
    plt.title('Average Total App Usage Hours by Location')
    plt.xlabel('Location')
    plt.ylabel('Average Total App Usage Hours')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('static/usage_by_location.png')
    plt.show()

# Run analyses
if __name__ == "__main__":
    analyze_usage_by_age_gender()
    analyze_screen_time_distribution()
    df_clustered = cluster_users()
    analyze_location_usage()

    # Save clustered data for web app
    df_clustered.to_csv('dataset/clustered_data.csv', index=False)

    print("Analysis complete. Visualizations saved to static/ folder.")
