from scipy.spatial.distance import cdist
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


dataset = pd.read_csv('Mall_Customers.csv')

'''ohe = OneHotEncoder(sparse_output=False)
gender = ohe.fit_transform(dataset[['Gender']])

gender_name = ohe.get_feature_names_out(['Gender'])
gender_df = pd.DataFrame(gender, columns=gender_name)

dataset = pd.concat([dataset.drop(columns=['Gender']), gender_df], axis=1)'''

dataset = dataset.values


# Tìm kiếm k của Kmeans
# Kết quả (k = 5)
'''mapping = {}
for k in range(1 , 10):
    cluster = KMeans(n_clusters=k, n_init='auto').fit(dataset)
    mapping[k] = sum(np.min(cdist(dataset, cluster.cluster_centers_, 'euclidean'), axis = 1))
    
X = []
y = []
for key, value in mapping.items():
    X.append(key)
    y.append(value)

plt.scatter(X, y)
plt.plot(X, y)
plt.show()'''

clf = StandardScaler()
kmean = KMeans(n_init='auto', n_clusters=5, random_state=42)
X = dataset[:, 2:4]
X = clf.fit_transform(X)
label = kmean.fit_predict(X)
score = silhouette_score(X, label, random_state=42)
print('Sihouette_Score: ',score)
