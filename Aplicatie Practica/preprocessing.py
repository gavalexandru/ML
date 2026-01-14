import pandas as pd

def process_transactions(file_path):
    transactions = pd.read_csv(file_path)
    transactions['data_bon'] = pd.to_datetime(transactions['data_bon'])
    transactions['day_of_week'] = transactions['data_bon'].dt.dayofweek + 1
    transactions['hour'] = transactions['data_bon'].dt.hour
    transactions['is_weekend'] = transactions['data_bon'].dt.dayofweek.isin([5, 6]).astype(int)
    
    column_order = [
        'id_bon', 
        'data_bon', 
        'day_of_week', 
        'hour', 
        'is_weekend', 
        'retail_product_name', 
        'SalePriceWithVAT'
    ]
    return transactions[column_order]

def get_dataset_summary(transactions):
    basket_sizes = transactions.groupby('id_bon').size()
    
    summary = {
        "interval_start": transactions['data_bon'].min(),
        "interval_end": transactions['data_bon'].max(),
        "total_receipts": transactions['id_bon'].nunique(),
        "total_lines": len(transactions),
        "unique_products": transactions['retail_product_name'].nunique(),
        "avg_basket_size": basket_sizes.mean(),
        "max_basket_size": basket_sizes.max(),
    }
    return summary

if __name__ == "__main__":
    data = process_transactions('ap_dataset.csv')
    stats = get_dataset_summary(data)
    
    print("--- Statistici ---")
    print(f"Interval: {stats['interval_start'].date()} → {stats['interval_end'].date()}")
    print(f"Bonuri: {stats['total_receipts']:,}")
    print(f"Linii: {stats['total_lines']:,}")
    print(f"Produse unice: {stats['unique_products']}")
    print(f"Cos mediu: {stats['avg_basket_size']:.2f} produse/bon (max: {stats['max_basket_size']})")