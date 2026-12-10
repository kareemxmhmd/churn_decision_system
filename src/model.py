from xgboost import XGBClassifier

def build_model() -> XGBClassifier:
    return XGBClassifier(
            n_estimators=938,
            learning_rate=0.0054,
            max_depth=5,
            min_child_weight=0.158,
            subsample=0.64,
            colsample_bytree=0.80,
            reg_alpha=0.03,
            reg_lambda=0.09,
            gamma=0.002,
            scale_pos_weight=1,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )
