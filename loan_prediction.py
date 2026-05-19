import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# -----------------------------
# LOAD DATASET
# -----------------------------

data = pd.read_csv("../dataset/train_u6lujuX_CVtuZ9i.csv")

# -----------------------------
# DISPLAY DATASET
# -----------------------------

print("FIRST 5 ROWS OF DATASET")
print(data.head())

print("\nDATASET INFO")
print(data.info())

print("\nMISSING VALUES")
print(data.isnull().sum())

# -----------------------------
# HANDLE MISSING VALUES
# -----------------------------

data = data.ffill()

# -----------------------------
# ENCODE CATEGORICAL DATA
# -----------------------------

le = LabelEncoder()

columns = [
    'Gender',
    'Married',
    'Dependents',
    'Education',
    'Self_Employed',
    'Property_Area',
    'Loan_Status'
]

for col in columns:
    data[col] = le.fit_transform(data[col].astype(str))

# -----------------------------
# REMOVE LOAN ID
# -----------------------------

data = data.drop('Loan_ID', axis=1)

# -----------------------------
# SPLIT INPUT AND OUTPUT
# -----------------------------

X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# CREATE MODEL
# -----------------------------

model = DecisionTreeClassifier()

# -----------------------------
# TRAIN MODEL
# -----------------------------

model.fit(X_train, y_train)

# -----------------------------
# PREDICTION
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# ACCURACY
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY")
print("Accuracy =", accuracy)

# -----------------------------
# CONFUSION MATRIX
# -----------------------------

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

# =========================================================
# GRAPHS
# =========================================================

# -----------------------------
# GRAPH 1 : LOAN STATUS COUNT
# -----------------------------

loan_status = data['Loan_Status'].value_counts()

plt.figure(figsize=(6, 5))

plt.bar(
    ['Approved', 'Rejected'],
    loan_status
)

plt.title("Loan Approval Status")
plt.xlabel("Loan Status")
plt.ylabel("Count")

plt.show()

# -----------------------------
# GRAPH 2 : GENDER VS LOAN STATUS
# -----------------------------

pd.crosstab(
    data['Gender'],
    data['Loan_Status']
).plot(kind='bar')

plt.title("Gender vs Loan Status")
plt.xlabel("Gender")
plt.ylabel("Count")

plt.show()

# -----------------------------
# GRAPH 3 : EDUCATION VS LOAN STATUS
# -----------------------------

pd.crosstab(
    data['Education'],
    data['Loan_Status']
).plot(kind='bar')

plt.title("Education vs Loan Status")
plt.xlabel("Education")
plt.ylabel("Count")

plt.show()

# -----------------------------
# GRAPH 4 : PROPERTY AREA VS LOAN STATUS
# -----------------------------

pd.crosstab(
    data['Property_Area'],
    data['Loan_Status']
).plot(kind='bar')

plt.title("Property Area vs Loan Status")
plt.xlabel("Property Area")
plt.ylabel("Count")

plt.show()

# -----------------------------
# GRAPH 5 : APPLICANT INCOME DISTRIBUTION
# -----------------------------

plt.figure(figsize=(8, 5))

plt.hist(
    data['ApplicantIncome'],
    bins=20
)

plt.title("Applicant Income Distribution")
plt.xlabel("Applicant Income")
plt.ylabel("Frequency")

plt.show()