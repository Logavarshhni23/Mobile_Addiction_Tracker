from flask import Flask, render_template, send_from_directory, request
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

app = Flask(__name__)

# Ensure static folder exists
if not os.path.exists('static'):
    os.makedirs('static')

# Load and prepare the model
df = pd.read_csv('dataset/mobile_usage_behavioral_analysis.csv')
features = ['Total_App_Usage_Hours', 'Daily_Screen_Time_Hours', 'Social_Media_Usage_Hours',
            'Productivity_App_Usage_Hours', 'Gaming_App_Usage_Hours']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)

def predict_cluster(user_data):
    user_features = np.array([[user_data['total_usage'], user_data['screen_time'],
                              user_data['social_media'], user_data['productivity'], user_data['gaming']]])
    user_scaled = scaler.transform(user_features)
    cluster = kmeans.predict(user_scaled)[0]
    return cluster

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        user_data = {
            'total_usage': float(request.form['total_usage']),
            'screen_time': float(request.form['screen_time']),
            'social_media': float(request.form['social_media']),
            'productivity': float(request.form['productivity']),
            'gaming': float(request.form['gaming'])
        }
        prediction = predict_cluster(user_data)

    # Load the dataset
    df = pd.read_csv('dataset/mobile_usage_behavioral_analysis.csv')

    # Basic statistics
    total_users = len(df)
    avg_age = df['Age'].mean()
    avg_screen_time = df['Daily_Screen_Time_Hours'].mean()
    avg_app_usage = df['Total_App_Usage_Hours'].mean()

    # Gender distribution
    gender_dist = df['Gender'].value_counts().to_dict()

    # Top locations by average usage
    top_locations = df.groupby('Location')['Total_App_Usage_Hours'].mean().nlargest(5).to_dict()

    # Load clustered data if available
    clustered_data = None
    if os.path.exists('dataset/clustered_data.csv'):
        clustered_df = pd.read_csv('dataset/clustered_data.csv')
        clustered_data = clustered_df['Cluster'].value_counts().to_dict()

    return render_template('index.html',
                          total_users=total_users,
                          avg_age=round(avg_age, 1),
                          avg_screen_time=round(avg_screen_time, 1),
                          avg_app_usage=round(avg_app_usage, 1),
                          gender_dist=gender_dist,
                          top_locations=top_locations,
                          clustered_data=clustered_data,
                          prediction=prediction)

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

if __name__ == '__main__':
    app.run(debug=True)
