# Data_Preprocessing_Techniques_Lab4
[2]
0s
import pandas as pd
from io import StringIO
import numpy as np

csv_data = '''A,B,C,D
1.0,2.0,3.0,4.0
5.0,6.0,,8.0
10.0,11.0,12.0,'''
df = pd.read_csv(StringIO(csv_data))
df.loc[0, 'A'] = np.nan

      A    B     C    D
0   NaN  2.0   3.0  4.0
1   5.0  6.0   NaN  NaN
2  10.0  NaN  12.0  NaN
A    1
B    1
C    1
D    2
dtype: int64
Run the code. How many missing values are in each column?

Column A has 0 missing value(s) Column B has 0 missing value(s) Column C has 1 missing value Column D has 1 missing value


[3]

print(df.dropna(axis=0))
print(df.dropna(axis=1))
print(df.dropna(how='all'))
print(df.dropna(thresh=4))
print(df.dropna(subset=['C']))
Empty DataFrame
Columns: [A, B, C, D]
Index: []
Empty DataFrame
Columns: []
Index: [0, 1, 2]
      A    B     C    D
0   NaN  2.0   3.0  4.0
1   5.0  6.0   NaN  NaN
2  10.0  NaN  12.0  NaN
Empty DataFrame
Columns: [A, B, C, D]
Index: []
      A    B     C    D
0   NaN  2.0   3.0  4.0
2  10.0  NaN  12.0  NaN
Experiment with different parameters. When would dropping rows vs. columns be preferable?

Drop rows(axis=0) when only few rows have missing values and drop columns(axis=1) when a column has many missing values


[9]
0s
from sklearn.impute import SimpleImputer
import numpy as np

imr = SimpleImputer(missing_values=np.nan, strategy='mean')
imr = imr.fit(df.values)
imputed_data = imr.transform(df.values)
print(imputed_data)

imr = SimpleImputer(strategy='median')
imputed_data = imr.fit_transform(df.values)
print(imputed_data)

imr = SimpleImputer(strategy='most_frequent')
imputed_data = imr.fit_transform(df.values)
print(imputed_data)

[[ 7.5  2.   3.   4. ]
 [ 5.   6.   7.5  4. ]
 [10.   4.  12.   4. ]]
[[ 7.5  2.   3.   4. ]
 [ 5.   6.   7.5  4. ]
 [10.   4.  12.   4. ]]
[[ 5.  2.  3.  4.]
 [ 5.  6.  3.  4.]
 [10.  2. 12.  4.]]

[13]
df = pd.DataFrame([
    ['green', 'M', 10.1, 'class2'],
    ['red', 'L', 13.5, 'class1'],
    ['blue', 'XL', 15.3, 'class2'],
    ['purple', 'S', 9.5, 'class1']])
df.columns = ['color', 'size', 'price', 'classlabel']

size_mapping = {'XL': 3, 'L': 2, 'M': 1, 'S':0}
df['size'] = df['size'].map(size_mapping)
print(df)


inv_size_mapping = {v: k for k, v in size_mapping.items()}
print(df['size'].map(inv_size_mapping))
    color  size  price classlabel
0   green     1   10.1     class2
1     red     2   13.5     class1
2    blue     3   15.3     class2
3  purple     0    9.5     class1
0     M
1     L
2    XL
3     S
Name: size, dtype: object

[14]
from sklearn.preprocessing import LabelEncoder

class_le = LabelEncoder()
y = class_le.fit_transform(df['classlabel'].values)
print(y)


print(class_le.inverse_transform(y))
[1 0 1 0]
['class2' 'class1' 'class2' 'class1']
Why encode labels as integers? Test with a classifier if not encoded.

Its becacause many ML models only work with numerical labels not strings. If not encoded classifiers can't calculate distances, probabilities or loss functions.


[15]
0s
X = df[['color', 'size', 'price']].values
color_le = LabelEncoder()
X[:, 0] = color_le.fit_transform(X[:, 0])
print(X)


from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder()
print(ohe.fit_transform(X[:, [0]]).toarray())  
print(pd.get_dummies(df[['price', 'color', 'size']]))
print(pd.get_dummies(df[['price', 'color', 'size']], drop_first=True))
[[1 1 10.1]
 [3 2 13.5]
 [0 3 15.3]
 [2 0 9.5]]
[[0. 1. 0. 0.]
 [0. 0. 0. 1.]
 [1. 0. 0. 0.]
 [0. 0. 1. 0.]]
   price  size  color_blue  color_green  color_purple  color_red
0   10.1     1       False         True         False      False
1   13.5     2       False        False         False       True
2   15.3     3        True        False         False      False
3    9.5     0       False        False          True      False
   price  size  color_green  color_purple  color_red
0   10.1     1         True         False      False
1   13.5     2        False         False       True
2   15.3     3        False         False      False
3    9.5     0        False          True      False
Apply one-hot encoding to the full DataFrame. Discuss multicollinearity and why dropping one column helps.

If all dummy columns are kept, one column is redundant so dropping one column avoids redundancy while keeping all information.


[18]
df_wine = pd.read_csv('https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data', header=None)
df_wine.columns = ['Class label', 'Alcohol', 'Malic acid', 'Ash', 'Alcalinity of ash', 'Magnesium',
                   'Total phenols', 'Flavanoids', 'Nonflavanoid phenols', 'Proanthocyanins',
                   'Color intensity', 'Hue', 'OD280/OD315 of diluted wines', 'Proline']
print(df_wine.head())

from sklearn.model_selection import train_test_split

X, y = df_wine.iloc[:, 1:].values, df_wine.iloc[:, 0].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
print('Train shape:', X_train.shape, 'Test shape:', X_test.shape)
import numpy as np


print("Original proportions:", np.bincount(y)/len(y))
print("Train proportions:", np.bincount(y_train)/len(y_train))
print("Test proportions:", np.bincount(y_test)/len(y_test))

   Class label  Alcohol  Malic acid   Ash  Alcalinity of ash  Magnesium  \
0            1    14.23        1.71  2.43               15.6        127   
1            1    13.20        1.78  2.14               11.2        100   
2            1    13.16        2.36  2.67               18.6        101   
3            1    14.37        1.95  2.50               16.8        113   
4            1    13.24        2.59  2.87               21.0        118   

   Total phenols  Flavanoids  Nonflavanoid phenols  Proanthocyanins  \
0           2.80        3.06                  0.28             2.29   
1           2.65        2.76                  0.26             1.28   
2           2.80        3.24                  0.30             2.81   
3           3.85        3.49                  0.24             2.18   
4           2.80        2.69                  0.39             1.82   

   Color intensity   Hue  OD280/OD315 of diluted wines  Proline  
0             5.64  1.04                          3.92     1065  
1             4.38  1.05                          3.40     1050  
2             5.68  1.03                          3.17     1185  
3             7.80  0.86                          3.45     1480  
4             4.32  1.04                          2.93      735  
Train shape: (142, 13) Test shape: (36, 13)
Original proportions: [0.         0.33146067 0.3988764  0.26966292]
Train proportions: [0.         0.33098592 0.40140845 0.26760563]
Test proportions: [0.         0.33333333 0.38888889 0.27777778]
Why use stratify=y?

Its because it ensures same class ratio in both training and test sets. It also prevent bias if some classes are underrepresented in test or training


[21]
0s
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

mms = MinMaxScaler()
X_train_norm = mms.fit_transform(X_train)
X_test_norm = mms.transform(X_test)
print(X_train_norm[:2]) 

feature_index = 0  
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.hist(X_train[:, feature_index], bins=20)
plt.title("Before Scaling")

plt.subplot(1,2,2)
plt.hist(X_train_norm[:, feature_index], bins=20)
plt.title("After Min-Max Scaling")

plt.show()


[22]
0s
from sklearn.preprocessing import StandardScaler

stdsc = StandardScaler()
X_train_std = stdsc.fit_transform(X_train)
X_test_std = stdsc.transform(X_test)
print(X_train_std[:2])
print("Means (train):", X_train_std.mean(axis=0)[:5])  
print("Std devs (train):", X_train_std.std(axis=0)[:5]) 
[[-1.45083563 -1.27985582  0.74306024 -0.49136511 -0.37078043 -0.15558334
   0.17965734 -1.20822065  1.29150989 -0.84486398 -0.74910758  0.66674895
  -0.71247369]
 [ 1.34746381 -0.75756493 -0.2118226  -0.84257574 -0.29683265 -0.15558334
   0.39838279 -0.87620839 -0.0490171  -0.00656951  0.99652401  0.29506888
   1.63245344]]
Means (train): [-2.00387437e-15 -1.32914024e-16 -1.53711160e-15  1.23922781e-16
 -1.64187912e-16]
Std devs (train): [1. 1. 1. 1. 1.]
When is standardization preferred over normalization?

When features have different scales. It works best with SVM,Logistic Regression and Linear Regression. Normalization is better when data must be bounded.


[33]
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression



weights = []  

C_values = [0.1, 1.0, 10.0]

for C in C_values:
    lr = LogisticRegression(penalty='l1', C=C, solver='liblinear', random_state=1)
    lr.fit(X_train_std, y_train)
    
    weights.append(lr.coef_[0]) 
    
    print(f"C = {C}")
    print("Training accuracy:", lr.score(X_train_std, y_train))
    print("Test accuracy:", lr.score(X_test_std, y_test))
    print("Non-zero coefficients:", np.sum(lr.coef_[0] != 0))
    print("-" * 40)

weights = np.array(weights)


import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))
for i in range(weights.shape[1]):
    plt.plot(C_values, weights[:, i], marker='o', label=df_wine.columns[1:][i])

plt.xscale('log')
plt.xlabel('C (Inverse of regularization strength)')
plt.ylabel('Coefficient value')
plt.title('L1 Regularization Path (Logistic Regression)')
plt.legend(loc='best', bbox_to_anchor=(1.05, 1))
plt.grid(True)
plt.show()





[29]


from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.base import clone
from itertools import combinations

class SBS:
    def __init__(self, estimator, k_features, scoring=accuracy_score, test_size=0.25, random_state=1):
        self.scoring = scoring
        self.estimator = clone(estimator)
        self.k_features = k_features
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        dim = X_train.shape[1]
        self.indices_ = tuple(range(dim))
        self.subsets_ = [self.indices_]
        score = self._calc_score(X_train, y_train, X_test, y_test, self.indices_)
        self.scores_ = [score]

        while dim > self.k_features:
            scores = []
            subsets = []

            for p in combinations(self.indices_, r=dim - 1):
                score = self._calc_score(X_train, y_train, X_test, y_test, p)
                scores.append(score)
                subsets.append(p)

            best = np.argmax(scores)
            self.indices_ = subsets[best]
            self.subsets_.append(self.indices_)
            dim -= 1

            self.scores_.append(scores[best])

        self.k_score_ = self.scores_[-1]
        return self

    def transform(self, X):
        return X[:, self.indices_]

    def _calc_score(self, X_train, y_train, X_test, y_test, indices):
        self.estimator.fit(X_train[:, indices], y_train)
        y_pred = self.estimator.predict(X_test[:, indices])
        return self.scoring(y_test, y_pred)

from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(max_iter=1000, solver='liblinear')
sbs = SBS(lr, k_features=1)
sbs.fit(X_train_std, y_train)


k_feat = [len(k) for k in sbs.subsets_]
plt.plot(k_feat, sbs.scores_, marker='o')
plt.ylim([0.7, 1.02])
plt.ylabel('Accuracy')
plt.xlabel('Number of features')
plt.grid()
plt.show()


k3 = list(sbs.subsets_[10])
print(df_wine.columns[1:][k3])


knn.fit(X_train_std[:, k3], y_train)
print('Test accuracy:', knn.score(X_test_std[:, k3], y_test))


[30]
from sklearn.ensemble import RandomForestClassifier

feat_labels = df_wine.columns[1:]
forest = RandomForestClassifier(n_estimators=500, random_state=1)
forest.fit(X_train, y_train)
importances = forest.feature_importances_
indices = np.argsort(importances)[::-1]

for f in range(X_train.shape[1]):
    print("%2d) %-*s %f" % (f + 1, 30, feat_labels[indices[f]], importances[indices[f]]))

plt.title('Feature Importance')
plt.bar(range(X_train.shape[1]), importances[indices], align='center')
plt.xticks(range(X_train.shape[1]), feat_labels[indices], rotation=90)
plt.xlim([-1, X_train.shape[1]])
plt.tight_layout()
plt.show()

from sklearn.feature_selection import SelectFromModel

sfm = SelectFromModel(forest, threshold=0.1, prefit=True) 
X_train_sfm = sfm.transform(X_train)
X_test_sfm = sfm.transform(X_test)

print("Original features:", X_train.shape[1])
print("Selected features:", X_train_sfm.shape[1])

forest_sfm = RandomForestClassifier(n_estimators=500, random_state=1)
forest_sfm.fit(X_train_sfm, y_train)
print("Test accuracy (reduced features):", forest_sfm.score(X_test_sfm, y_test))

selected_idx = sfm.get_support(indices=True)
print("Selected features (threshold=0.1):")
print(feat_labels[selected_idx])


Compare top features from RF and SBS.

Random Faorest uses information gain, it can detect non-linearfeature interactions while Sequential Backward Selection may keep features that are redundant but helpful for that specific model. Its a wrapper method that tests subsets using the actual classifier.

CONCLUSION

Through these exercises, I learned how preprocessing and feature selection significantly impact machine learning model performance.

Handling missing data ensures algorithms do not fail or produce biased results. Imputation strategies (mean, median, most frequent) allow us to fill gaps while preserving dataset integrity.

Encoding categorical data transforms text/labels into numeric forms suitable for algorithms. Label encoding is suitable for ordinal features, while one-hot encoding is necessary for nominal features to avoid imposing false order.

Feature scaling (normalization or standardization) improves performance for distance-based (KNN) or gradient-based algorithms, making features comparable.

Feature selection reduces overfitting and improves interpretability

L1 regularization creates sparsity in coefficients automatically.

Sequential Backward Selection (SBS) evaluates subsets iteratively using a model specific scoring method.

Random Forest importance identifies features that contribute most to prediction using tree-based impurity measures.

Questions and Answers

Why is handling missing data important?
Handling missing data is important because missing values can cause errors or bias in models.

When should you use one-hot encoding vs. label encoding?
You should use one-hot encoding for nominal features with no order and use Lbel encoding for ordinal features with order

How does feature scaling impact algorithms like KNN or SVM?
Algorithms that rely on distance or gradients are sensitive to feature scales, without scaling, features with large numeric rannges dominate the calculations leading to poor perfomance.

scaling makes sure that all features contribute equally.

Compare L1 regularization and SBS for feature selection.
L1 is fast and model intergrated, it automatically removes irrelevant features via sparse coefficients and it depends on model type, SBS is flexible but slower and depends on the estimator, it is model specific, can capture interactions.It is computationally expensive, slower on large datasets.
