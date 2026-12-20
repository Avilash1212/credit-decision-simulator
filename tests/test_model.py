import sys, pathlib, pytest; sys.path.insert(0, "src")
DATA = pathlib.Path("data/cs-training.csv")
@pytest.mark.skipif(not DATA.exists(), reason="Kaggle file not present")
def test_no_leakage_and_auc():
    from model import load_clean, split, fit
    from sklearn.metrics import roc_auc_score
    X, y = load_clean(DATA); X_tr, X_va, X_te, y_tr, y_va, y_te = split(X, y)
    assert not set(X_tr.index) & set(X_va.index) and not set(X_tr.index) & set(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.002          # stratified
    cols = [c for c in X.columns if c != "age"]; m = fit(X_tr, y_tr, cols)
    assert roc_auc_score(y_va, m.predict_proba(X_va[cols])[:, 1]) > 0.8
