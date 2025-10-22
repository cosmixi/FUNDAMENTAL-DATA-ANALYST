import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
from sklearn.metrics import roc_curve,roc_auc_score,precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv('gempa.csv')
data.info()
data.describe()

#memuat dataset
print(data.isnull().values.any())
print(data.isnull().sum())
data = data.fillna(data.mean(numeric_only=True))
print(data.isnull().sum())

#memilih fitur
features = ['tsunami', 'cdi', 'mmi', 'sig', 'nst', 'dmin', 'gap', 'depth', 'latitude', 'longitude', 'Year', 'Month']
X = data[features]
y = data['magnitude']

discretizer = KBinsDiscretizer(n_bins=4, encode='ordinal', strategy='quantile') 
y_binned = discretizer.fit_transform(y.values.reshape(-1, 1)).flatten()
print("Data target setelah diskritisasi:")

#untuk mengetahui nilai nilai unik hasil diskrit
unique_values = set(y_binned)
print("Nilai unik dari y_binned:", unique_values)

#untuk mengetahui nilai detail hasil diskrit
for bin_idx in range(4):
    bin_mask = (y_binned == bin_idx)
    print(f"Bin {bin_idx}:{y[bin_mask]}")

#Bagi dataset menjadi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(X, y_binned, test_size=0.2, random_state=42)
print("Shape X_train:", X_train.shape)
print("Shape X_test:", X_test.shape)
print("Shape y_train:", y_train.shape)
print("Shape y_test:", y_test.shape)

#mencari kelas mayoritas
y_train = y_train.astype(int)

#konversi nilai
majority_class = np.bincount(y_train).argmax()

#prediksi kelas mayoritas
y_pred_baseline = np.full_like(y_test,majority_class)

#inisialisasi model 
model=DecisionTreeRegressor(random_state=42)

#latih model
model.fit(X_train,y_train)

#prediksi model
y_pred=model.predict(X_test)

#hitung metrik evaluasi
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
labels = [ 'Low', 'Medium', 'High', 'Very High']

#menghitung akurasi baseline
baseline_accuracy = accuracy_score(y_test, y_pred_baseline)
print("Baseline Accuracy:", baseline_accuracy,"\n")
print("Decision Tree Accuracy:", accuracy)
print("Decision Tree Precision:", precision, "\n")

#tampilkan confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(conf_matrix)

#evaluasi model
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

#tampilkan classification report
print(classification_report(y_test, y_pred))