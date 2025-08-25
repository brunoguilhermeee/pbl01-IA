# pip install implicit scikit-learn pandas numpy scipy
import pandas as pd, numpy as np, scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from collections import defaultdict

# 1) Carregar interações
inter = pd.read_csv("interactions.csv")

# 2) Mapear ids -> índices
uid = {u:i for i,u in enumerate(inter["customer_unique_id"].unique())}
iid = {it:i for i,it in enumerate(inter["product_id"].unique())}
rid = {i:u for u,i in uid.items()}
cid = {i:it for it,i in iid.items()}
inter["u_idx"] = inter["customer_unique_id"].map(uid)
inter["i_idx"] = inter["product_id"].map(iid)

# 3) Matriz esparsa (item-user)
rows = inter["i_idx"].values
cols = inter["u_idx"].values
data = inter["weight"].values
item_user = sp.coo_matrix((data, (rows, cols)),
                          shape=(len(iid), len(uid))).tocsr()

# 4) Treinar ALS (colaborativo implícito)
als = AlternatingLeastSquares(
    factors=64, regularization=0.08, iterations=20, random_state=42
)
als.fit(item_user * 1.0)

# 5) Conteúdo (TF-IDF das categorias)
texts = (inter.groupby("i_idx")["product_category_name_english"]
              .first().fillna("").tolist())
tfidf = TfidfVectorizer(max_features=5000)
X_items = tfidf.fit_transform(texts)

# 6) Popularidade (normalizada)
pop_raw = inter.groupby("i_idx")["weight"].sum()
pop = MinMaxScaler().fit_transform(pop_raw.values.reshape(-1,1)).ravel()

# 7) Função de recomendação híbrida
def recommend_user(u_original, K=10, w_cf=0.6, w_cbf=0.3, w_pop=0.1):
    if u_original not in uid:
        # Cold start → Popularidade
        top_i = np.argsort(-pop)[:K]
        return [cid[i] for i in top_i]

    u = uid[u_original]

    # CF (ALS)
    user_items = item_user.T.tocsr()
    rec_i, scores_cf = als.recommend(u, item_user.T, N=200,
                                     filter_already_liked_items=True)
    cf_scores = defaultdict(float, {i:s for i,s in zip(rec_i, scores_cf)})

    # CBF (similaridade média com histórico do usuário)
    hist = inter[inter["u_idx"]==u]["i_idx"].unique()
    if len(hist):
        user_profile = X_items[hist].mean(axis=0)
        cbf_scores_vec = (X_items @ user_profile.T).A.ravel()
    else:
        cbf_scores_vec = np.zeros(X_items.shape[0])

    # Normalizar
    def norm(x): 
        x = np.array(x, dtype=float)
        return (x - x.min())/(x.max()-x.min()+1e-9)

    cf_dense = np.zeros(X_items.shape[0])
    for i,s in cf_scores.items(): cf_dense[i]=s

    score = w_cf*norm(cf_dense) + w_cbf*norm(cbf_scores_vec) + w_pop*norm(pop)

    # remover já vistos
    seen = set(inter.loc[inter["u_idx"]==u, "i_idx"])
    idx_sorted = [i for i in np.argsort(-score) if i not in seen][:K]
    return [cid[i] for i in idx_sorted]

# 8) Exemplo de uso
example_user = inter["customer_unique_id"].iloc[0]
print("Recomendações para usuário:", example_user)
print(recommend_user(example_user, K=5))
