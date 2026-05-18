import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv('D:\Desktop\python programms\creditcard.csv')
print("Dataset loaded. Shape:", df.shape)

print(df.head())
print(df.columns.tolist())

fraud_count  = df[df['Class'] == 1].shape[0]
normal_count = df[df['Class'] == 0].shape[0]
print("Fraud transactions:", fraud_count)
print("Normal transactions:", normal_count)

X = df.drop(columns=['Class'])
y = df['Class']
print("Features shape:", X.shape)
print("Target shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])

model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X_train, y_train)
print("Model trained!")

y_pred = model.predict(X_test)
print("Predictions done!")

print("\n=== Results ===")
print(confusion_matrix(y_test, y_pred))
print("\n")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))


def predict_transaction():
    print("\n=== Fraud Detection Bot ===")
    print("Enter transaction details below:")
    
    amount = float(input("Transaction Amount (in $): "))
    time   = float(input("Time (seconds since first transaction, e.g. 50000): "))
    
    print("\nFor the V features, just press Enter to use 0.0 if you don't know them")
    
    v_features = []
    for i in range(1, 29):
        val = input(f"V{i} (or press Enter for 0.0): ")
        if val == "":
            v_features.append(0.0)
        else:
            v_features.append(float(val))
    
    # Build the input row in exact same order as training data
    input_data = np.array([[time] + v_features + [amount]])
    
    prediction  = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] * 100
    
    print("\n=== Result ===")
    if prediction == 1:
        print(f"FRAUD DETECTED")
        print(f"Confidence: {probability:.1f}% likely fraud")
    else:
        print(f"NORMAL TRANSACTION")
        print(f"Confidence: {100 - probability:.1f}% likely normal")
        
        
predict_transaction()