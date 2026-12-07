from xgboost import XGBClassifier

def build_model() -> XGBClassifier:
    return XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            scale_pos_weight=1,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )
