import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from preprocessing import process_transactions

class LogisticRegression:
    def __init__(self, learning_rate=0.2, iterations=1000):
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
        for _ in range(self.iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self.sigmoid(linear_model)
            dw = (1 / num_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / num_samples) * np.sum(y_predicted - y)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_probability(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)

SAUCES = [
    "Crazy Sauce", "Cheddar Sauce", "Extra Cheddar Sauce", 
    "Garlic Sauce", "Tomato Sauce", "Blueberry Sauce", 
    "Spicy Sauce", "Pink Sauce"
]

def train_recommender(data):
    basket_pivot = data.pivot_table(index='id_bon', columns='retail_product_name', aggfunc='size', fill_value=0)
    basket_binary = (basket_pivot > 0).astype(int)
    
    context = data[['id_bon', 'hour', 'day_of_week', 'is_weekend']].drop_duplicates().set_index('id_bon')
    full_data = basket_binary.join(context)
    
    existing_sauces = [s for s in SAUCES if s in full_data.columns]
    
    X_full = full_data.drop(columns=existing_sauces)
    feature_names = X_full.columns
    
    models = {}
    scalers = {}
    
    print(f"Incepe antrenarea pentru {len(existing_sauces)} modele...")
    
    for sauce in existing_sauces:
        y = full_data[sauce].values
        
        X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        model = LogisticRegression(learning_rate=0.2, iterations=800)
        model.fit(X_train_scaled, y_train)
        
        models[sauce] = model
        scalers[sauce] = scaler
        print(f" -> Model antrenat pentru: {sauce}")
        
    return models, scalers, feature_names, full_data, existing_sauces

def evaluate_recommender(full_data, models, scalers, feature_names, existing_sauces, k=2):
    test_data = full_data[full_data[existing_sauces].sum(axis=1) > 0].copy()
    hits_model = 0
    total = len(test_data)
    
    print(f"\nEvaluare pe {total} bonuri (Hit@{k}):")
    
    for id_bon, row in test_data.iterrows():
        actual_sauces = [s for s in existing_sauces if row[s] == 1]
        
        partial_basket = row[feature_names].values.reshape(1, -1)
        X_data = pd.DataFrame(partial_basket, columns=feature_names)
        
        probs = {}
        for sauce in existing_sauces:
            scaled_input = scalers[sauce].transform(X_data)
            probs[sauce] = models[sauce].predict_probability(scaled_input)[0]
        
        recommended_model = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:k]
        rec_names = [name for name, _ in recommended_model]
        
        if any(s in rec_names for s in actual_sauces):
            hits_model += 1
            
    hit_rate = hits_model / total
    print(f" -> Hit@{k}: {hit_rate:.4f}")
    return hit_rate

if __name__ == "__main__":
    data = process_transactions('ap_dataset.csv')
    models, scalers, feature_names, full_data, existing_sauces = train_recommender(data)
    
    evaluate_recommender(full_data, models, scalers, feature_names, existing_sauces, k=1)
    evaluate_recommender(full_data, models, scalers, feature_names, existing_sauces, k=2)

    test_basket = pd.Series(0, index=feature_names)
    test_basket["Crazy Schnitzel"] = 1
    test_basket["hour"] = 14
    test_basket["day_of_week"] = 5
    test_basket["is_weekend"] = 0
    
    test_data = pd.DataFrame([test_basket])
    
    scores = {}
    for sauce in existing_sauces:
        inp = scalers[sauce].transform(test_data)
        scores[sauce] = models[sauce].predict_probability(inp)[0]
        
    recoms = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
    
    print("\n--- Recomandari finale ---")
    for sauce, prob in recoms:
        print(f"Sos: {sauce:18} | Probabilitate: {prob:.4f}")