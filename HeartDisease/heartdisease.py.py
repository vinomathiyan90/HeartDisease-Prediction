from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#dataset loading
dataset = pd.read_csv("heart_disease_data.csv")
print(dataset.info())

#additional features
dataset['stress_index'] = dataset['thalach'] - (dataset['exang']*10)
dataset['bmi_ratio'] = dataset['trestbps'] / dataset['bmi']
dataset['age_diabetes_interaction'] = dataset['age'] * dataset['diabetes']
dataset['risk_score'] = dataset['chol'] + dataset['oldpeak'] + (dataset['smoking'] * 10)

X = dataset[['cp','oldpeak','stress_index','ca','thal','exang','age','chol','smoking','bmi_ratio','age_diabetes_interaction','risk_score']]
y = dataset['heart_disease']


# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=47)
 
# Scale features
data_model = GradientBoostingClassifier(
   n_estimators=200,         
    max_depth=2,            
    learning_rate=0.05,     
    min_samples_leaf=10,      
    subsample=0.7,            
    random_state=42
)
data_model.fit(X_train, y_train)

# Evaluate Accuracy
y_pred_train = data_model.predict(X_train)
y_pred_test = data_model.predict(X_test)

train_acc = accuracy_score(y_train, y_pred_train) * 100
test_acc = accuracy_score(y_test, y_pred_test) * 100

print(f"Train Accuracy: {train_acc:.2f}%")
print(f"Test Accuracy: {test_acc:.2f}%")

#cross value accuracy
scores = cross_val_score(data_model, X, y, cv=5, scoring="accuracy")
print("CV Accuracy:", scores.mean()*100)


# Predictions
y_pred_test = data_model.predict(X_test)
#print(y_pred_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_test)
print("Confusion Matrix:\n", cm)

# Classification Report
cr = classification_report(y_test, y_pred_test)
print("Classification Report:\n", cr)


#sample data for prediction
new_data = pd.DataFrame({
    'cp': [2],
    'oldpeak': [1.5],
    'stress_index': [160 - (0*10)],
    'ca': [1],
    'thal': [2],
    'exang': [0],
    'age': [55],
    'chol': [250],
    'smoking': [1],
    'bmi_ratio': [120/25],              
    'age_diabetes_interaction': [55*0], 
    'risk_score': [250 + 1.5 + (1*10)]
})

prediction = data_model.predict(new_data)
probability = data_model.predict_proba(new_data)

print("Prediction (0=NoHeart Disease, 1=Heart Disease):", prediction[0])
print("Probability:", probability)


#visualization

'''
1.Pairplot 1 → “problem”

2.Pairplot 2 → “solution / better separation”

'''

#pairplot1
features_original = ['age', 'chol', 'trestbps']
subset = dataset[features_original + ['heart_disease']].iloc[:100].copy()

# Map 0/1 to labels
subset['heart_disease_label'] = subset['heart_disease'].map({0: 'No Heart Disease', 1: 'Heart Disease'})
for feature in features_original:
    plt.figure(figsize=(6,4))
    sns.boxplot(x='heart_disease_label', y=feature, data=subset, hue='heart_disease_label', dodge=False, palette='Set1', legend=False)
    plt.title(f"{feature} Distribution by Heart Disease (First 100 Patients)")
    plt.xlabel("Heart Disease")
    plt.ylabel(feature)
    plt.show()


#pairplot2
features = ['stress_index', 'bmi_ratio', 'age_diabetes_interaction', 'risk_score', 'heart_disease']
# Slice first 100 rows
subset2 = dataset[features].iloc[:100]
sns.pairplot(subset2, hue='heart_disease', palette='Set2', diag_kind='kde')
plt.suptitle("Pairplot of First 100 Patients (Engineered Features)", y=1.02)
plt.show()




