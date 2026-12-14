## import the necessary Libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


## Load the dataset

df = pd.read_csv("single_genre_artists.csv",encoding = "utf-8")

## Data Preprocessing Step

df.describe()

## No Null & Dupliacte value found

df.isna().sum()
df.duplicated().sum()
df.shape

## finding Count of unique values

for col in df.columns:
 Unique_values = df[col].unique()
 Num = len(Unique_value)
 values = df[col].nunique()
 if Unique_value < 15:
  print(f"column {col}: \n {Num} unique values \n {Unique_values}")
        print(df[col].value_counts().sort_values())
 else:
  print(f"column {col}: \n {Num} unique values")

## Converting duration_ms to duration_min

df["duration_min"] = df["duration_ms"]/60000

df.drop("duration_ms",axis = 1 ,inplace = True)

df['release_year'] = (
    df['release_date']
    .astype(str)
    .str.extract(r'(\d{4})')
    .astype(int)
)

df.drop("release_date",axis =1,inplace = True)

## Separting necassary features for clustering

Features = df[[
       'danceability', 'energy', 'loudness', 'speechiness',
       'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_min']]

Features.info()

for col in Features.columns:
 plt.figure( figsize = (6,3))
 sns.histplot(Features[col], kde = True)
 plt.title(col)
 plt.show()


for col in Features.columns:
    plt.figure(figsize = (6,3))
    sns.boxplot(x = Features[col])
    plt.title(col)
    plt.show()


## Scaling done

from sklearn.preprocessing import StandardScaler
Scaled = StandardScaler()
Features_scaler = Scaled.fit_transform(Features)

from sklearn.decomposition import PCA
pca = PCA(n_components = 2)
X_pca = pca.fit_transform(Features_scaler)

print(pca.explained_variance_ratio_)

plt.figure(figsize=(8,5))

plt.scatter(X_pca[:,0],
            X_pca[:,1],
            alpha=0.5)

plt.xlabel("PC1")
plt.ylabel("PC2")

plt.title("PCA Projection")
plt.show()


##  KMeans Clustering
from sklearn.cluster import KMeans
sse = []
for k in range(2,11):
    kmeans = KMeans(n_clusters = k, random_state = 42)
    kmeans.fit(Features_scaler)
    sse.append(kmeans.inertia_)

## Elbow Method
plt.figure(figsize=(8,5))

plt.plot(range(2,11), sse, marker='o')

plt.xlabel("Number of Clusters")
plt.ylabel("SSE")
plt.title("Elbow Method")

plt.show()

## Silhoutte Score
from sklearn.metrics import silhouette_score

for k in range(2,11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42
    )

    labels = kmeans.fit_predict(Features_scaler)

    score = silhouette_score(
        Features_scaler,
        labels
    )

    print(k, score)


kmeans = KMeans(n_clusters = 3, random_state = 42)
labels = kmeans.fit_predict(Features_scaler)


Features["cluster"] = labels

cluster_summary = Features.groupby("cluster").mean()
cluster_summary

cluster_summary
## DBI
from sklearn.metrics import davies_bouldin_score
dbi = davies_bouldin_score(Features_scaler, labels)
print("Davies-Bouldin Index:", dbi)

## 2. Average Feature Values by Cluster

cluster_profile = Features.groupby("cluster").mean()

cluster_profile.plot(kind = "bar", figsize = (10,6))
plt.title("Average Feature Values by Cluster")
plt.ylabel("Average Value")
plt.show()

plt.figure(figsize=(12,6))


## Heat Map
sns.heatmap(
    cluster_profile,
    cmap="YlGnBu",
    annot=True,
    fmt=".2f"
)

plt.title("Cluster Feature Heatmap")
plt.show()

##4. Danceability Distribution

plt.figure(figsize = (8,5))

sns.boxplot(data = Features, x = "cluster", y = "danceability")

plt.title("Danceability Distribution Across Clusters")
plt.show()


##4. Tempo Distribution

plt.figure(figsize = (8,5))

sns.boxplot(data = Features, x = "cluster", y = "tempo")

plt.title("Tempo Distribution Across Clusters")
plt.show()


plt.show()
#%%
##4. Energy Distribution

plt.figure(figsize = (8,5))

sns.boxplot( data = Features, x = 'cluster' , y = "energy")

plt.title("Energy Distribution Across Clusters")
plt.show()

##4. Acousticness Distribution

plt.figure(figsize = (8,5))

sns.boxplot( data = Features, x = 'cluster' , y = "acousticness")

plt.title("Acousticness Distribution Across Clusters")
plt.show()

## PCA 

pca = PCA(n_components=2)

pca_data = pca.fit_transform(Features_scaler)

pca_df = pd.DataFrame(
    pca_data,
    columns=["PC1", "PC2"]
)

pca_df["Cluster"] = Features["cluster"]

plt.figure(figsize=(10,6))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Cluster",
    palette="Set1"
)

plt.title("K-Means Clusters Visualized using PCA")
plt.show()

 df["cluster"] = labels

cluster_names = {
    0: "Calm Acoustic Tracks",
    1: "High-Energy Popular Music",
    2: "Speech-Dominant Audio Content"
}

df["cluster_name"] = df["cluster"].map(cluster_names)

df["cluster_name"].value_counts()

df.to_csv(
    "amazon_music_clustered.csv",
    index=False
)
 
