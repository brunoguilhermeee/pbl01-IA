import pandas as pd
import os

# Caminho para a pasta extraída do Olist
BASE_PATH = "Olist-dataset"

# 1) Carregar datasets principais
customers = pd.read_csv(os.path.join(BASE_PATH, "olist_customers_dataset.csv"))
orders = pd.read_csv(os.path.join(BASE_PATH, "olist_orders_dataset.csv"))
order_items = pd.read_csv(os.path.join(BASE_PATH, "olist_order_items_dataset.csv"))
products = pd.read_csv(os.path.join(BASE_PATH, "olist_products_dataset.csv"))
translations = pd.read_csv(os.path.join(BASE_PATH, "product_category_name_translation.csv"))

# 2) Join clientes -> pedidos
cust_orders = orders.merge(customers, on="customer_id")

# 3) Join pedidos -> itens
cust_order_items = cust_orders.merge(order_items, on="order_id")

# 4) Join itens -> produtos
cust_order_prods = cust_order_items.merge(products, on="product_id", how="left")

# 5) Criar interações (cada compra vale 1)
interactions = cust_order_prods.groupby(
    ["customer_unique_id", "product_id"]
).size().reset_index(name="weight")

# 6) Adicionar categoria traduzida
interactions = interactions.merge(
    products[["product_id", "product_category_name"]],
    on="product_id", how="left"
).merge(
    translations,
    on="product_category_name", how="left"
)

# 7) Salvar CSV final
interactions.to_csv("interactions.csv", index=False)

print("✅ Arquivo 'interactions.csv' criado com sucesso!")
print(interactions.head(10))
