import numpy as np

from sklearn.base            import clone
from sklearn.metrics         import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

from Preprocessing           import normalization, cleaning, augmentation



method_names = ["ElasticNet", "SVR", "RandomForest", "XGBoost", "MLP", "kNN", "ExtraTrees", "GaussianProcess", "CatBoost"]



def method_ElasticNet(X, y, **model_evaluation_kwargs):
    from sklearn.linear_model import ElasticNet

    model = ElasticNet(
        l1_ratio    =0.9,
        random_state=1107
    )

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def method_SVR(X, y, **model_evaluation_kwargs):
    from sklearn.svm         import SVR
    from sklearn.multioutput import MultiOutputRegressor

    svr = SVR(
        kernel="rbf",
        C=10.0,
        epsilon=0.1,
        gamma="scale"
    )
    model = MultiOutputRegressor(svr)

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def method_SVR_ensemble(X, y, **model_evaluation_kwargs):
    from sklearn.svm import SVR

    model = SVR(
        kernel ="rbf",
        C      =10.0,
        epsilon=0.1,
        gamma  ="scale"
    )

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def method_RandomForest(X, y, **model_evaluation_kwargs):
    from sklearn.ensemble import RandomForestRegressor

    model = RandomForestRegressor(
        n_estimators=500,
        random_state=1107,
    )

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def method_XGBoost(X, y, **model_evaluation_kwargs):
    from xgboost import XGBRegressor

    model = XGBRegressor(
        n_estimators =500,
        learning_rate=0.1,
        max_depth    =12,
        subsample    =0.8,
        random_state =67
    )

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def method_MLP(X, y, **model_evaluation_kwargs):
    from sklearn.neural_network import MLPRegressor

    model = MLPRegressor(
        hidden_layer_sizes=(256, 128, 64, 32),
        activation        ="relu",
        solver            ="adam",
        alpha             =0.0001,
        learning_rate_init=0.01,
        max_iter          =500,
        early_stopping    =True,
        random_state      =1107,
    )

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def method_kNN(X, y, **model_evaluation_kwargs):
    from sklearn.neighbors import KNeighborsRegressor

    model = KNeighborsRegressor(
        n_neighbors=5,
        weights="uniform"
    )

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def method_ExtraTrees(X, y, **model_evaluation_kwargs):
    from sklearn.ensemble import ExtraTreesRegressor

    model = ExtraTreesRegressor(
        n_estimators=500,
        max_features=1,
        random_state=1107
    )

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def method_GaussianProcess(X, y, **model_evaluation_kwargs):
    from sklearn.gaussian_process import GaussianProcessRegressor

    model = GaussianProcessRegressor()

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def method_CatBoost(X, y, loss_function='MultiRMSE', **model_evaluation_kwargs):
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(
        iterations   =300,
        learning_rate=0.1,
        depth        =8,
        loss_function=loss_function,
        random_seed  =1107,
        verbose      =0
    )

    return model_evaluation(model, X, y, **model_evaluation_kwargs)



def model_evaluation(model, X, y, with_normalization=False, quantity=0, bias=0):
    X = np.asarray(X)
    y = np.asarray(y)

    kf = KFold(n_splits=5, shuffle=True, random_state=1107)

    R2, MAE, RMSE = [], [], []

    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        if quantity > 0:
            X_train, y_train = augmentation(X_train, y_train, quantity, bias)

        if with_normalization:
            X_train, X_val, y_train, y_val = normalization(X_train, X_val, y_train, y_val)

        fold_model = clone(model)
        fold_model.fit(X_train, y_train)
        y_pred = fold_model.predict(X_val)

        R2.append(r2_score(y_val, y_pred))
        MAE.append(mean_absolute_error(y_val, y_pred))
        RMSE.append(mean_squared_error(y_val, y_pred) ** 0.5)

    score = [np.mean(R2), np.mean(MAE), np.mean(RMSE)]

    return score



def all_methods(X, y, with_normalization):
    model_evaluation_kwargs = {
        'with_normalization': with_normalization
    }

    scores = [
        method_ElasticNet(X, y, **model_evaluation_kwargs),
        method_SVR(X, y, **model_evaluation_kwargs),
        method_RandomForest(X, y, **model_evaluation_kwargs),
        method_XGBoost(X, y, **model_evaluation_kwargs),
        method_MLP(X, y, **model_evaluation_kwargs),
        method_kNN(X, y, **model_evaluation_kwargs),
        method_ExtraTrees(X, y, **model_evaluation_kwargs),
        method_GaussianProcess(X, y, **model_evaluation_kwargs),
        method_CatBoost(X, y, **model_evaluation_kwargs)
    ]

    return scores



def ensemble(method, X, y, with_normalization, quantity=0, bias=0):
    if method == method_SVR:
        method = method_SVR_ensemble

    R_2, MAE, RMSE = [], [], []

    for material_property in range(len(y[0])):
        X_clean, y_clean = cleaning(X, y, material_property)

        model_evaluation_kwargs = {
            'with_normalization': with_normalization,
            'quantity': quantity,
            'bias': bias,
        }

        if method == method_CatBoost:
            model_evaluation_kwargs['loss_function'] = 'RMSE'

        score = method(X_clean, y_clean, **model_evaluation_kwargs)

        R_2.append(score[0])
        MAE.append(score[1])
        RMSE.append(score[2])

    return [R_2, MAE, RMSE]
