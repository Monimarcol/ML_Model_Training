import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the dataset
df = pd.read_csv('data/drug200.csv')

# 2. Preprocessing
# Encode categorical variables
df_proc = df.copy()

# Label Encoding for Sex
le_sex = LabelEncoder()
df_proc['Sex'] = le_sex.fit_transform(df_proc['Sex'])

# Ordinal mapping for BP (Blood Pressure) and Cholesterol
# bp_mapping = {'LOW': 0, 'NORMAL': 1, 'HIGH': 2}
# chol_mapping = {'NORMAL': 0, 'HIGH': 1}

# df_proc['BP'] = df_proc['BP'].map(bp_mapping)
# df_proc['Cholesterol'] = df_proc['Cholesterol'].map(chol_mapping)

df_proc['BP'] = le_sex.fit_transform(df_proc['BP'])
df_proc['Cholesterol'] = le_sex.fit_transform(df_proc['Cholesterol'])

# 3. Define Features (X) and Target (y)
X = df_proc.drop('Drug', axis=1)
y = df_proc['Drug']

# df_proc.to_csv('data/drug200_processed.csv', index=False)

# 4. Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 5. Build and train the model (Decision Tree)
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 6. Make predictions
y_pred = clf.predict(X_test)

# 7. Evaluation
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 8. Visualization - Confusion Matrix
plt.figure(figsize=(10, 7))
conf_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Greens',
            xticklabels=clf.classes_, yticklabels=clf.classes_)
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png')
plt.show()

plt.figure(figsize=(10, 7))
feat_importances = pd.Series(clf.feature_importances_, index=X.columns)
feat_importances.sort_values().plot(kind='barh', color='skyblue')
plt.title('Feature Importance (Selection)')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.savefig('feature_importance.png')
plt.show()


def predict_drug(age, sex, bp, cholesterol, na_to_k):
    new_patient = {
        'Age': [age],
        'Sex': [1 if sex.upper() == 'M' else 0], 
        'BP': [{'LOW': 0, 'NORMAL': 1, 'HIGH': 2}[bp.upper()]],
        'Cholesterol': [{'NORMAL': 0, 'HIGH': 1}[cholesterol.upper()]],
        'Na_to_K': [na_to_k]
    }
    
    new_df = pd.DataFrame(new_patient)
    
    prediction = clf.predict(new_df)
    return prediction[0]

result = predict_drug(age=45, sex='M', bp='HIGH', cholesterol='HIGH', na_to_k=10.5)
print(f"The predicted drug for this patient is: {result}")