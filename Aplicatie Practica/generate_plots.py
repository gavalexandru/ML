import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from preprocessing import process_transactions
import lr1
import lr2
from ranking import NaiveBayes

def generate_dynamic_visualizations():
    data = process_transactions('ap_dataset.csv')
    
    X, y = lr1.prepare_dataset(data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model1 = lr1.LogisticRegression(learning_rate=0.1, iterations=1500)
    model1.fit(X_train_scaled, y_train)
    
    y_prob = model1.predict_probability(X_test_scaled)
    y_pred = model1.predict(X_test_scaled)
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - LR #1')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig('roc_curve_lr1.png')
    plt.close()
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
    plt.title('Matrice de Confuzie - LR #1')
    plt.xlabel('Predictie')
    plt.ylabel('Realitate')
    plt.savefig('confusion_matrix_lr1.png')
    plt.close()

    models, scalers, feature_names, full_data, existing_sauces = lr2.train_recommender(data)
    hk1 = lr2.evaluate_recommender(full_data, models, scalers, feature_names, existing_sauces, k=1)
    hk2 = lr2.evaluate_recommender(full_data, models, scalers, feature_names, existing_sauces, k=2)
    
    plt.figure(figsize=(8, 5))
    plt.bar(['Hit@1', 'Hit@2'], [hk1, hk2], color=['#a1c9f4', '#8de5a1'])
    plt.ylim(0, 1)
    plt.title('Performanta Recomandare Sosuri LR #2')
    plt.ylabel('Hit Rate')
    for i, v in enumerate([hk1, hk2]):
        plt.text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
    plt.savefig('hit_k_lr2.png')
    plt.close()

    CANDIDATES = ["Pepsi Cola 0.25L Doze", "Aqua Carpatica Plata 0.5L", "Mac & cheease", 
                  "Breaded Chicken Schnitzel", "Spicy Sauce", "Tomato Sauce"]
    
    prices = data[data['retail_product_name'].isin(CANDIDATES)].groupby('retail_product_name')['SalePriceWithVAT'].mean().to_dict()
    
    basket_pivot = data.pivot_table(index='id_bon', columns='retail_product_name', aggfunc='size', fill_value=0)
    basket_binary = (basket_pivot > 0).astype(int)
    X_all = basket_binary.drop(columns=[c for c in CANDIDATES if c in basket_binary.columns])
    
    nb_models = {}
    for p in CANDIDATES:
        if p in basket_binary.columns:
            nb = NaiveBayes()
            nb.fit(X_all.values, basket_binary[p].values)
            nb_models[p] = nb
    
    popularity_counts = basket_binary[CANDIDATES].sum().sort_values(ascending=False)
    baseline_order = popularity_counts.index.tolist()

    test_receipts = basket_binary[basket_binary[CANDIDATES].sum(axis=1) > 0].index
    h1_m, h3_m, h1_b, h3_b = 0, 0, 0, 0
    total = len(test_receipts)
    
    for id_bon in test_receipts:
        actual = [s for s in CANDIDATES if basket_binary.loc[id_bon].get(s, 0) == 1]
        X_row = X_all.loc[[id_bon]].values
        scores = []
        for p in CANDIDATES:
            if p in nb_models:
                prob = nb_models[p].predict_probability(X_row)[0]
                scores.append((p, prob * prices.get(p, 0)))
        
        ranking_m = [name for name, _ in sorted(scores, key=lambda x: x[1], reverse=True)]
        
        if any(s in ranking_m[:1] for s in actual): h1_m += 1
        if any(s in ranking_m[:3] for s in actual): h3_m += 1
        if any(s in baseline_order[:1] for s in actual): h1_b += 1
        if any(s in baseline_order[:3] for s in actual): h3_b += 1
    
    categories = ['Hit@1', 'Hit@3']
    model_vals = [h1_m/total, h3_m/total]
    base_vals = [h1_b/total, h3_b/total]
    
    x = np.arange(len(categories))
    width = 0.35
    
    plt.figure(figsize=(9, 6))
    plt.bar(x - width/2, model_vals, width, label='Naive Bayes (Ranking)', color='forestgreen')
    plt.bar(x + width/2, base_vals, width, label='Popularity (Baseline)', color='silver')
    plt.ylabel('Hit Rate')
    plt.title('Comparare Ranking: Model vs Baseline (Hit@1 si Hit@3)')
    plt.xticks(x, categories)
    plt.ylim(0, 1.1)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    for i, v in enumerate(model_vals): plt.text(i - width/2, v + 0.02, f'{v:.4f}', ha='center')
    for i, v in enumerate(base_vals): plt.text(i + width/2, v + 0.02, f'{v:.4f}', ha='center')
        
    plt.savefig('ranking_comparison.png')
    plt.close()

    print("Toate graficele au fost salvate in folderul curent.")

if __name__ == "__main__":
    generate_dynamic_visualizations()