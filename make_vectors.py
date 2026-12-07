"""make_vectors.py: reproduces stocks.csv and managers.csv offline from data/ and external.parquet.

Closed-form construction (no training loop, no randomness). 16 dims = 1 appetite + 10 text + 5 holdings:
  d1      listing appetite: investors  log(1 + #listings held) - log 2;  stocks  1 if a listing, else 0
  d2-d11  text: stock = unit(text_s + unit(sum of its holders' profiles)); investor = unit(sum of held stocks)
  d12-d16 holdings (collaborative filtering): truncated SVD of the degree-normalised holdings matrix;
          zero for stocks with no holdings (the 2026 listings), so they rank on appetite + text only
Holdings: each investor's latest report filed by the cutoff (2 March 2026, i.e. the December 2025 report).
"""
import numpy as np
import pandas as pd

CUTOFF = "2026-03-02"
KT, KC, W_CF = 10, 5, 1.5  # text dims, holdings dims, weight of the holdings block


def unit(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0, 1, n)


def svd(X):
    """SVD with a fixed sign per component (largest loading positive), so results do not depend on LAPACK."""
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    sign = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(1)])
    return u * sign, s, vt * sign[:, None]


def load():
    hold = pd.read_csv("data/holdings.csv")
    comp = pd.read_csv("data/companies.csv")
    mgr = pd.read_csv("data/manager_info.csv")
    ext = pd.read_parquet("external.parquet").set_index("stock_id").loc[comp.stock_id]
    return hold, comp, mgr, ext


def holdings(hold, comp, mgr, cutoff):
    """0/1 matrix (investors x stocks) from each investor's latest report filed by the cutoff."""
    h = hold[hold.filing_date <= cutoff]
    h = h[h.quarter_end == h.groupby("manager_id").quarter_end.transform("max")]
    Y = pd.crosstab(h.manager_id, h.stock_id).reindex(index=mgr.manager_id, columns=comp.stock_id, fill_value=0)
    return (Y.to_numpy() > 0).astype(float)


def build(cutoff=CUTOFF, data=None, hide=()):
    """hide: stocks whose holdings are withheld (used only for cross-validation in backtest.py)."""
    hold, comp, mgr, ext = data or load()
    Y = holdings(hold, comp, mgr, cutoff)
    Y[:, comp.stock_id.isin(hide).to_numpy()] = 0
    listing = comp.status.ne("established").to_numpy(float)

    # text block: PCA of the bge embeddings of "Industry: <SIC>. <business description>"
    T = np.stack(ext.embedding.to_numpy()).astype(float)
    T -= T.mean(0)
    Z = unit(T @ svd(T)[2][:KT].T)
    Zs = unit(Z + unit(Y.T @ unit(Y @ Z)))  # pull each held stock towards the profile of its holders
    P = unit(Y @ Zs)

    # holdings block: SVD of D_i^-1/2 Y D_s^-1/2 (damps very active investors and very popular stocks)
    Yn = Y / np.sqrt(np.maximum(Y.sum(0), 1)) / np.sqrt(np.maximum(Y.sum(1, keepdims=True), 1))
    u, s, vt = svd(Yn)
    Uc, Vc = u[:, :KC] * np.sqrt(s[:KC]), vt[:KC].T * np.sqrt(s[:KC])
    Vc[Y.sum(0) == 0] = 0

    appetite = np.log1p(Y @ listing) - np.log(2)
    U = np.column_stack([appetite, P, W_CF * unit(Uc)])
    V = np.column_stack([listing, Zs, W_CF * unit(Vc)])
    return U, V


def write(path, id_col, ids, X):
    df = pd.DataFrame(X, columns=[f"d{j}" for j in range(1, X.shape[1] + 1)])
    df.insert(0, id_col, ids)
    df.to_csv(path, index=False, float_format="%.8f")


if __name__ == "__main__":
    data = load()
    U, V = build(data=data)
    write("stocks.csv", "stock_id", data[1].stock_id, V)
    write("managers.csv", "manager_id", data[2].manager_id, U)
