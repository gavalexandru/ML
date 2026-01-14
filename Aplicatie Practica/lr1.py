import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from preprocessing import process_transactions

def prepare_dataset(transactions):
    receipt_ids = transactions[
        transactions['retail_product_name'] == 'Crazy Schnitzel'
    ]['id_bon'].unique()
    
    data = transactions[transactions['id_bon'].isin(receipt_ids)].copy()
    
    basket_pivot = data.pivot_table(
        index='id_bon', 
        columns='retail_product_name', 
        aggfunc='size', 
        fill_value=0
    )
    basket_binary = (basket_pivot > 0).astype(int)
    
    y = basket_binary['Crazy Sauce'].values
    
    X_products = basket_binary.drop(columns=['Crazy Sauce', 'Crazy Schnitzel'])
    
    aggregates = data.groupby('id_bon').agg(
        cart_size=('retail_product_name', 'count'),
        distinct_products=('retail_product_name', 'nunique'),
        total_value=('SalePriceWithVAT', 'sum')
    )
    
    temporal = data[['id_bon', 'day_of_week', 'hour', 'is_weekend']].drop_duplicates().set_index('id_bon')
    
    X = X_products.join(aggregates).join(temporal)
    
    return X, y

class LogisticRegression:
    def __init__(self, learning_rate=0.1, iterations=1500):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        num_samples, num_features = X.shape
        self.weights = np.zeros(num_features)
        self.bias = 0

        for i in range(self.iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self.sigmoid(linear_model)

            dw = (1 / num_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / num_samples) * np.sum(y_predicted - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_probability(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)

    def predict(self, X, threshold=0.5):
        probs = self.predict_probability(X)
        return np.array([1 if i >= threshold else 0 for i in probs])

if __name__ == "__main__":
    data = process_transactions('ap_dataset.csv')
    
    X, y = prepare_dataset(data)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(learning_rate=0.1, iterations=1500)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_probability(X_test_scaled)
    
    print("\n--- Rezultate ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")
    
    majority_class = 1 if np.mean(y_train) > 0.5 else 0
    baseline_acc = accuracy_score(y_test, np.full(y_test.shape, majority_class))
    print(f"Baseline Accuracy: {baseline_acc:.4f}")
    
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Weight': model.weights
    }).sort_values(by='Weight', ascending=False)
    
    print("\n--- Produse care cresc probabilitatea de a cumpara Crazy Sauce ---")
    print(importance.head(5).to_string(index=False))

    print("\n--- Produse care reduc probabilitatea de a cumpara Crazy Sauce ---")
    print(importance.tail(5).to_string(index=False))