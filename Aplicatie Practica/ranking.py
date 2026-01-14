import numpy as np
from preprocessing import process_transactions

class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha 
        self.priors = {}
        self.feature_probs = {} 

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        
        for c in self.classes:
            X_c = X[y == c]
            self.priors[c] = (X_c.shape[0] + self.alpha) / (n_samples + len(self.classes) * self.alpha)
            
            counts = np.sum(X_c, axis=0)
            self.feature_probs[c] = (counts + self.alpha) / (X_c.shape[0] + 2 * self.alpha)

    def predict_probability(self, X):
        probs = []
        log_priors = {c: np.log(self.priors[c]) for c in self.classes}
        log_feature_probs = {c: np.log(self.feature_probs[c]) for c in self.classes}
        log_one_minus_feature_probs = {c: np.log(1 - self.feature_probs[c]) for c in self.classes}

        for x in X:
            class_probs = {}
            for c in self.classes:
                log_prob = log_priors[c]
                log_prob += np.sum(x * log_feature_probs[c] + (1 - x) * log_one_minus_feature_probs[c])
                class_probs[c] = log_prob
            
            max_log = max(class_probs.values())
            unnorm_probs = {k: np.exp(v - max_log) for k, v in class_probs.items()}
            total = sum(unnorm_probs.values())
            
            if 1 in unnorm_probs:
                probs.append(unnorm_probs[1] / total)
            else:
                probs.append(0.0)
                
        return np.array(probs)

def run_ranking_system(data):
    CANDIDATES = [
        "Pepsi Cola 0.25L Doze", "Aqua Carpatica Plata 0.5L", "Mac & cheease", 
        "Breaded Chicken Schnitzel", "Spicy Sauce", "Tomato Sauce"
    ]
    
    prices = data[data['retail_product_name'].isin(CANDIDATES)].groupby('retail_product_name')['SalePriceWithVAT'].mean().to_dict()
    
    basket_pivot = data.pivot_table(index='id_bon', columns='retail_product_name', aggfunc='size', fill_value=0)
    basket_binary = (basket_pivot > 0).astype(int)
    
    X_all = basket_binary.drop(columns=[c for c in CANDIDATES if c in basket_binary.columns])
    
    models = {}
    print("Antrenare Naive Bayes pentru Ranking")
    for p in CANDIDATES:
        if p in basket_binary.columns:
            y = basket_binary[p].values
            nb = NaiveBayes()
            nb.fit(X_all.values, y)
            models[p] = nb
            print(f" -> Model P( {p} | coș ) antrenat.")

    popularity_counts = basket_binary[CANDIDATES].sum().sort_values(ascending=False)
    baseline_order = popularity_counts.index.tolist()
    print("\nOrdinea Baseline:", baseline_order)

    test_receipts = basket_binary[basket_binary[CANDIDATES].sum(axis=1) > 0].index
    
    hits_k1, hits_k3 = 0, 0
    hits_k1_base, hits_k3_base = 0, 0
    total_eval = 0

    print(f"\nEvaluare Ranking pe {len(test_receipts)} coșuri parțiale")
    
    for id_bon in test_receipts:
        row_full = basket_binary.loc[id_bon]
        actual_products = [s for s in CANDIDATES if row_full.get(s, 0) == 1]
        
        X_test = X_all.loc[[id_bon]].values
        
        scores = []
        for p in CANDIDATES:
            if p in models:
                prob = models[p].predict_probability(X_test)[0]
                expected_value = prob * prices.get(p, 0)
                scores.append((p, expected_value))
        
        ranking_model = [name for name, score in sorted(scores, key=lambda x: x[1], reverse=True)]
        
        ranking_baseline = baseline_order 
        
        if any(s in ranking_model[:1] for s in actual_products): hits_k1 += 1
        if any(s in ranking_model[:3] for s in actual_products): hits_k3 += 1
        
        if any(s in ranking_baseline[:1] for s in actual_products): hits_k1_base += 1
        if any(s in ranking_baseline[:3] for s in actual_products): hits_k3_base += 1
        
        total_eval += 1

    print("-" * 40)
    print(f"Rezultat Model Hit@1: {hits_k1/total_eval:.4f}")
    print(f"Rezultat Model Hit@3: {hits_k3/total_eval:.4f}")
    print("-" * 40)
    print(f"Rezultat Baseline Hit@1: {hits_k1_base/total_eval:.4f}")
    print(f"Rezultat Baseline Hit@3: {hits_k3_base/total_eval:.4f}")

if __name__ == "__main__":
    data = process_transactions('ap_dataset.csv')
    run_ranking_system(data)