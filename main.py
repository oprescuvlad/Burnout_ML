import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('burnout_dataset.csv') # load main dataset into a DataFrame
df2 = pd.read_csv('data_dictionary.csv') # load data dictionary (reference only, not for training)

print(df.head())  # show first 5 rows - quick visual check of the data
print(df.info())  # show column names, data types, and non-null counts
print(df.shape)  # show (rows, columns) - understand dataset size
print(df2.head())  # show first 5 rows of dictionary - understand what each column means
print(df.isnull().sum())  # count missing values per column BEFORE cleaning

df = df.dropna()  # remove rows that contain any missing values

X = df.drop('high_stress_risk', axis=1) # features: all columns EXCEPT the target
y = df['high_stress_risk'] # target: the column we want to predict (0 or 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 20% of data goes to test set, 80% to train set
# fixed seed - ensures same split every time you run the code

pipeline1 = Pipeline([
    ('scaler', StandardScaler()), # step 1: scale all features (same range)
    ('clf', LogisticRegression()) # step 2: train logistic regression classifier
    ])
pipeline1.fit(X_train, y_train) # train pipeline on training data only
y_pred_test = pipeline1.predict(X_test) # predict on unseen test data
y_pred_train = pipeline1.predict(X_train) # predict on training data (used to detect overfitting)

pipeline2 = Pipeline([
    ('scaler', StandardScaler()), # step 1: same scaling as pipeline1
    ('clf', RandomForestClassifier(random_state=42)) # step 2: ensemble of decision trees
    ])
pipeline2.fit(X_train, y_train)  # train pipeline on training data only
y_pred_test2 = pipeline2.predict(X_test)  # predict on unseen test data
y_pred_train2 = pipeline2.predict(X_train)    # predict on training data (overfitting check)

print(classification_report(y_test, y_pred_test))  # precision, recall, f1 per class
print(confusion_matrix(y_test, y_pred_test))  # TN, FP, FN, TP matrix
print("AUC:", roc_auc_score(y_test, y_pred_test))  # single quality score (closer to 1 = better)

print(classification_report(y_test, y_pred_test2))  # same metrics for random forest
print(confusion_matrix(y_test, y_pred_test2))  # confusion matrix for random forest
print("AUC:", roc_auc_score(y_test, y_pred_test2))  # AUC score for random forest

#Graph 1 — check if data is balanced (how many Safe vs Burnout cases exist)
plt.figure(figsize=(12, 8)) # create a new figure with width=12, height=8 inches
sns.countplot(x='high_stress_risk', data=df, palette={'0': 'green', '1': 'red'}) # count and plot each class | green=safe, red=burnout
plt.title('Class Distribution: High Stress Risk')  # add descriptive title at the top
plt.ylabel('Number of People') # rename Y axis from default 'count' to descriptive label
plt.xlabel("Risk") # add descriptive label on X axis
plt.xticks([0, 1], ["Safe", 'Burnout']) # replace 0 and 1 with human-readable labels
plt.show() # render and display the chart in a pop-up window
plt.close() # release memory after closing the chart

#Graph 2 — check which features are related to each other (correlations)
plt.figure(figsize=(26, 8)) # wider figure (26) to fit all 28 columns
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm') # df.corr() computes correlation matrix | annot=show numbers | coolwarm=blue(negative) to red(positive)
plt.title("Correlation Matrix - Burnout Dataset")# descriptive title
plt.xticks(rotation=45, ha='right') # rotate X labels 45 degrees and align right to prevent overlapping
plt.tight_layout() # auto-adjust margins so no labels are cut off
plt.show() #display the chart in a pop-up window
plt.close() # release memory after closing the chart

# Graph 3 and 4 — check where each model makes mistakes (confuses Safe with Burnout)
# Graph 3
plt.figure(figsize=(12, 8)) # create figure 12x8 inches
sns.heatmap(confusion_matrix(y_test, y_pred_test), annot=True, fmt='d', cmap='coolwarm') # draw 2x2 grid | real vs predicted | annot=show numbers | fmt='d'=integers | coolwarm=red/blue scale
plt.title("Confusion Matrix - Logistic Regression") # chart title
plt.xlabel('Predicted') # X axis = what the model predicted
plt.ylabel('Actual') # Y axis = the real values
plt.show() # open pop-up window
plt.close() # free memory after closing

# Graph 4
plt.figure(figsize=(12, 8)) # create figure 12x8 inches
sns.heatmap(confusion_matrix(y_test, y_pred_test2), annot=True, fmt='d', cmap='Greens') # same as graph 3 but for Random Forest | green scale to visually separate from graph 3
plt.title("Confusion Matrix - Random Forest") # chart title
plt.xlabel('Predicted') # X axis = what the model predicted
plt.ylabel('Actual') # Y axis = the real values
plt.show() # open pop-up window
plt.close() # free memory after closing

# Graph 5
plt.figure(figsize=(12, 8)) # create figure 12x8 inches
importances = pipeline2.named_steps['clf'].feature_importances_ # extract importance score for each feature from Random Forest
features = X.columns # get column names from the dataset
colors = ['green' if i >= importances.mean() else 'grey' for i in importances] # green = above average importance | grey = below average
sns.barplot(x=importances, y=features, palette=colors) # horizontal bar chart | x=score | y=feature name | palette=custom colors
plt.title('Feature Importances') # chart title
plt.xlabel("Importance Score") # X axis = how important each feature is
plt.ylabel("Feature") # Y axis = feature names
plt.tight_layout() # auto-adjust margins so nothing gets cut off
plt.show() # open pop-up window
plt.close() # free memory after closing
