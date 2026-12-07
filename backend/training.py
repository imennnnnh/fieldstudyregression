"""使用有效落點進行分組五折驗證、選模與正式重訓。"""

import warnings
from collections import Counter
from math import floor, hypot, sqrt
from statistics import mean

import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
    VotingRegressor,
)
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .excel_loader import PARAMETERS, PARAMETER_KEYS


FOLDS = "ABCDE"
TREE_COUNT = 300
RANDOM_SEED = 42
# 個別模型先在五折中各自訓練；ENS 為四者預測平均，不另外訓練。
# 樹模型擅長切出落點跳格的邊界，MLP 擅長在測點之間平滑內插，兩類平均比任一類單獨準。
BASE_ALGORITHMS = ("RF", "ET", "HGB", "MLP")
ALGORITHMS = (*BASE_ALGORITHMS, "ENS")
CANDIDATES = {
    f"{algorithm}{axis}": (algorithm, column)
    for column, axis in enumerate("xy")
    for algorithm in ALGORITHMS
}
CROSS_VALIDATION_FITS = len(FOLDS) * 2 * len(BASE_ALGORITHMS)
VALIDITY_FITS = len(FOLDS) + 1
# 有效球機率分段，用來檢查「機率說 20%」時實測是否真的大約兩成有效。
VALIDITY_BANDS = (0.0, 0.2, 0.5, 0.8, 1.0)
REPORT_NOTE = "成績來自五折留出的球。正式模型用全部資料重訓，實際表現以獨立測試為準。"


class TrainingError(ValueError):
    pass


def is_valid(landing):
    return all(1 <= coordinate <= 5 for coordinate in landing)


# 同一組四參數至少要有幾顆有效球，才判斷離群球；球太少時無從比較。
OUTLIER_MIN_BALLS = 3


def contiguous_runs(values):
    """把整數座標排序後切成「連在一起」的群：相鄰兩值差 1 格以內算同一群。"""
    order = sorted(range(len(values)), key=values.__getitem__)
    runs = [[order[0]]]
    for previous, current in zip(order, order[1:]):
        if values[current] - values[previous] > 1:
            runs.append([])
        runs[-1].append(current)
    return runs


def outlier_mask(coordinates, groups):
    """標出離群球：同組四參數的有效球，X、Y 分開看，不在最大「連在一起」群的球即離群。

    最大群不唯一（例如兩顆在 1、兩顆在 4）時無法判斷誰才是正常落點，該軸不剔除。
    只用來清理訓練資料；評估仍以全部有效球計分，成績反映發球機的真實表現。
    """
    outliers = np.zeros(len(coordinates), dtype=bool)
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        if members.size < OUTLIER_MIN_BALLS:
            continue
        for column in range(2):
            runs = contiguous_runs(coordinates[members, column].tolist())
            sizes = sorted(map(len, runs), reverse=True)
            if len(runs) > 1 and sizes[0] > sizes[1]:
                largest = max(runs, key=len)
                outliers[np.delete(members, largest)] = True
    return outliers


def make_folds(features, coordinates):
    settings, groups = np.unique(features, axis=0, return_inverse=True)
    groups = groups.ravel()
    if len(settings) < len(FOLDS):
        raise TrainingError("五折驗證至少需要五組不同的有效四參數設定。")

    # X、Y 實測值仍分別作為迴歸目標。合成的格號只用於分層。
    landing_classes = (coordinates[:, 1] - 1) * 5 + coordinates[:, 0]
    options = dict(n_splits=len(FOLDS), shuffle=True, random_state=RANDOM_SEED)

    def split(splitter):
        method = type(splitter).__name__
        try:
            return list(splitter.split(features, landing_classes, groups))
        except Exception as error:
            raise TrainingError(f"{method} 切分失敗（{type(error).__name__}: {error}）。") from error

    split_warnings = []
    fallback_reason = None
    max_balls_in_cell = max(Counter(landing_classes).values())
    method = "StratifiedGroupKFold"
    if max_balls_in_cell < len(FOLDS):
        fallback_reason = f"單格最大球數為 {max_balls_in_cell}，少於五顆。"
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            folds = split(StratifiedGroupKFold(**options))
        split_warnings = [str(warning.message) for warning in caught]
        try:
            validate_folds(folds, groups)
        except TrainingError as error:
            fallback_reason = f"StratifiedGroupKFold 切分未通過驗證。{error}"

    if fallback_reason is not None:
        method = "GroupKFold"
        folds = split(GroupKFold(**options))
        try:
            validate_folds(folds, groups)
        except TrainingError as error:
            raise TrainingError(f"GroupKFold 切分未通過驗證。{error}") from error

    return folds, {
        "method": method,
        "warnings": split_warnings,
        "fallback_reason": fallback_reason,
        "folds": {
            fold: {
                "training_balls": len(training),
                "validation_balls": len(validation),
                "training_groups": int(np.unique(groups[training]).size),
                "validation_groups": int(np.unique(groups[validation]).size),
            }
            for fold, (training, validation) in zip(FOLDS, folds, strict=True)
        },
    }


def validate_folds(folds, groups):
    if len(folds) != len(FOLDS):
        raise TrainingError(f"預期五折，實際取得 {len(folds)} 折。")
    seen = np.zeros(len(groups), dtype=int)
    for fold, (training, validation) in zip(FOLDS, folds, strict=True):
        if not len(training) or not len(validation):
            raise TrainingError(f"{fold} 折缺少訓練或驗證資料。")
        if np.intersect1d(groups[training], groups[validation]).size:
            raise TrainingError(f"{fold} 折的訓練集和驗證集出現同一組四參數。")
        np.add.at(seen, validation, 1)
    if not np.all(seen == 1):
        raise TrainingError("每顆有效球須恰好被驗證一次。")


def summarize_data(balls, features, coordinates):
    cells = Counter(ball.landing for ball in balls)
    groups = {cell: set() for cell in cells}
    for ball in balls:
        groups[ball.landing].add(ball.parameters)

    grid = []
    unobserved = []
    sparse = []
    for y in range(1, 6):
        row = []
        for x in range(1, 6):
            cell = (x, y)
            counts = {"balls": cells[cell], "groups": len(groups.get(cell, ()))}
            row.append(counts)
            if not counts["balls"]:
                unobserved.append([x, y])
            elif counts["groups"] < len(FOLDS):
                sparse.append({"x": x, "y": y, **counts})
        grid.append(row)

    labels = [label for _, label, _ in PARAMETERS] + ["實測 X", "實測 Y"]
    columns = np.column_stack((features, coordinates))
    varying = np.flatnonzero(np.any(columns != columns[0], axis=0))
    matrix = [[None for _ in labels] for _ in labels]
    if varying.size == 1:
        index = varying[0]
        matrix[index][index] = 1.0
    elif varying.size > 1:
        correlations = np.corrcoef(columns[:, varying], rowvar=False)
        for row, i in enumerate(varying):
            for column, j in enumerate(varying):
                matrix[i][j] = 1.0 if i == j else float(correlations[row, column])

    return {
        "x_counts": [sum(row[x]["balls"] for row in grid) for x in range(5)],
        "y_counts": [sum(cell["balls"] for cell in row) for row in grid],
        "grid": grid,
        "unobserved_cells": unobserved,
        "min_observed_balls": min(cells.values()),
        "sparse_cells": sparse,
        "pearson": {"labels": labels, "matrix": matrix},
    }


def engineer(features):
    """把四參數轉成模型特徵：旋球是 360° 圓盤（01 上、16、31 下、46），改用角度的 sin/cos，再加上物理交互項。"""
    features = np.asarray(features, dtype=float)
    angle, position, spin, strength = features.T
    theta = (spin - 1) * (2 * np.pi / 60)
    side, top = np.sin(theta), np.cos(theta)
    return np.column_stack((
        angle, position, side, top, strength,
        strength * side, strength * top, angle * strength, (position - 5) * side, angle * top,
    ))


class AdaptiveMLP(MLPRegressor):
    """和 MLPRegressor 相同；只在資料少到抽不出像樣的驗證集時，暫時關掉 early_stopping。"""

    MIN_VALIDATION_SAMPLES = 10

    def fit(self, X, y, **kwargs):
        early_stopping = self.early_stopping
        if early_stopping and len(X) * self.validation_fraction < self.MIN_VALIDATION_SAMPLES:
            self.early_stopping = False
        try:
            return super().fit(X, y, **kwargs)
        finally:
            self.early_stopping = early_stopping


def make_estimator(algorithm):
    if algorithm == "RF":
        return RandomForestRegressor(
            n_estimators=TREE_COUNT, min_samples_leaf=3, max_features=0.6,
            n_jobs=-1, random_state=RANDOM_SEED,
        )
    if algorithm == "ET":
        return ExtraTreesRegressor(
            n_estimators=TREE_COUNT, min_samples_leaf=3, max_features=1.0,
            n_jobs=-1, random_state=RANDOM_SEED,
        )
    if algorithm == "HGB":
        # early_stopping 預設在超過一萬筆時自動開啟並抽走一成資料，固定關閉讓資料變多時行為一致。
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=10,
            l2_regularization=1.0, early_stopping=False, random_state=RANDOM_SEED,
        )
    if algorithm == "MLP":
        # 神經網路對特徵尺度敏感，先標準化；early_stopping 抽一成資料監看，避免背死訓練資料。
        return Pipeline([
            ("scale", StandardScaler()),
            ("mlp", AdaptiveMLP(
                hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=800,
                early_stopping=True, random_state=RANDOM_SEED,
            )),
        ])
    return VotingRegressor([(name, make_estimator(name)) for name in BASE_ALGORITHMS])


def single_threaded(model):
    """訓練完改成單執行緒；單球預測時多執行緒的啟動成本比計算本身還高。"""
    estimator = model.named_steps["model"]
    for fitted in estimator.estimators_ if isinstance(estimator, VotingRegressor) else [estimator]:
        if "n_jobs" in fitted.get_params():
            fitted.set_params(n_jobs=None)
    return model


def make_model(algorithm):
    """回傳可直接輸入原始四參數的模型；特徵轉換一併保存在模型內。"""
    return Pipeline([
        ("features", FunctionTransformer(engineer, validate=True)),
        ("model", make_estimator(algorithm)),
    ])


def make_validity_model():
    """預測一組四參數發出有效球的機率；輸入同樣是原始四參數。"""
    return Pipeline([
        ("features", FunctionTransformer(engineer, validate=True)),
        ("model", RandomForestClassifier(
            n_estimators=TREE_COUNT, min_samples_leaf=5, max_features=0.6,
            n_jobs=-1, random_state=RANDOM_SEED,
        )),
    ])


def valid_probability(model, features):
    """回傳有效球（類別 1）的機率；訓練資料只有單一類別時也能正確回答。"""
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(features))
    return model.predict_proba(features)[:, classes.index(1)]


def validity_skip_reason(labels, groups):
    if np.unique(groups).size < len(FOLDS):
        return "全部球（含無效球）的四參數組合少於五組，無法做五折驗證。"
    if labels.all():
        return "這批資料沒有無效球，無法學習哪些參數容易發出無效球。"
    return None


def validity_folds(features, labels, groups):
    options = dict(n_splits=len(FOLDS), shuffle=True, random_state=RANDOM_SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            folds = list(StratifiedGroupKFold(**options).split(features, labels, groups))
            validate_folds(folds, groups)
            return folds, "StratifiedGroupKFold"
        except (ValueError, TrainingError):
            return list(GroupKFold(**options).split(features, labels, groups)), "GroupKFold"


def summarize_validity(labels, probabilities, baseline):
    """以逐球留出機率評估：分段命中、Brier 分數與 AUC，並和「只猜整體有效率」的基準線比較。"""
    bands = []
    for low, high in zip(VALIDITY_BANDS, VALIDITY_BANDS[1:]):
        inside = (probabilities >= low) & ((probabilities < high) if high < 1 else (probabilities <= high))
        balls = int(inside.sum())
        bands.append({
            "low": low, "high": high, "balls": balls,
            "valid_balls": int(labels[inside].sum()),
            "mean_probability": float(probabilities[inside].mean()) if balls else None,
        })
    majority = labels.mean() >= 0.5
    return {
        "balls": int(labels.size),
        "valid_rate": float(labels.mean()),
        "accuracy": float(((probabilities >= 0.5) == labels).mean()),
        "baseline_accuracy": float((labels == majority).mean()),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "baseline_brier": float(np.mean((baseline - labels) ** 2)),
        "auc": float(roc_auc_score(labels, probabilities)) if 0 < labels.sum() < labels.size else None,
        "bands": bands,
    }


def train_validity(balls, progress):
    """用全部球（含無效球）訓練有效球機率模型；資料不足時回傳原因而不中斷落點訓練。"""
    features = np.asarray([ball.parameters for ball in balls], dtype=int)
    labels = np.asarray([is_valid(ball.landing) for ball in balls], dtype=int)
    _, groups = np.unique(features, axis=0, return_inverse=True)
    groups = groups.ravel()
    reason = validity_skip_reason(labels, groups)
    if reason:
        return None, {"available": False, "reason": reason}

    folds, method = validity_folds(features, labels, groups)
    probabilities = np.empty(len(balls))
    baseline = np.empty(len(balls))
    for completed, (fold, (training, validation)) in enumerate(zip(FOLDS, folds, strict=True)):
        progress("validity", f"{fold} 折有效球機率", completed=completed, total=VALIDITY_FITS)
        model = make_validity_model().fit(features[training], labels[training])
        probabilities[validation] = valid_probability(model, features[validation])
        baseline[validation] = labels[training].mean()
    progress("validity", "重訓有效球機率模型", completed=len(FOLDS), total=VALIDITY_FITS)
    model = single_threaded(make_validity_model().fit(features, labels))
    return model, {
        "available": True,
        "method": method,
        "groups": int(np.unique(groups).size),
        **summarize_validity(labels, probabilities, baseline),
    }


def landing_errors(actual, predicted):
    dx = float(predicted[0] - actual[0])
    dy = float(predicted[1] - actual[1])
    return {"dx": dx, "dy": dy, "distance": hypot(dx, dy)}


def validation_hits(records):
    same_cell = within_one = 0
    for row in records:
        x, y = float(row["predicted_x"]), float(row["predicted_y"])
        same_cell += (floor(x + 0.5), floor(y + 0.5)) == (int(row["actual_x"]), int(row["actual_y"]))
        within_one += float(row["distance"]) <= 1
    return {"same_cell": same_cell, "within_one": within_one}


def evaluate(records, x_key="predicted_x", y_key="predicted_y"):
    """以同一批球逐球同權計算兩軸及整球誤差。"""
    errors = [
        landing_errors(
            (record["actual_x"], record["actual_y"]),
            (record[x_key], record[y_key]),
        )
        for record in records
    ]
    metrics = {"balls": len(errors)}
    for axis in "xy":
        differences = [error[f"d{axis}"] for error in errors]
        mse = mean(difference ** 2 for difference in differences)
        metrics[axis] = {"mae": mean(map(abs, differences)), "mse": mse, "rmse": sqrt(mse)}
    metrics["mean_distance"] = mean(error["distance"] for error in errors)
    metrics["rmse_distance"] = sqrt(metrics["x"]["mse"] + metrics["y"]["mse"])
    return metrics


def summarize_hits(records):
    """命中數換成比例，連同平均偏差，給單球預測說明這類預測大概多準。"""
    hits = validation_hits(records)
    balls = len(records)
    return {
        "balls": balls,
        "same_cell": hits["same_cell"] / balls,
        "within_one": hits["within_one"] / balls,
        "mean_distance": evaluate(records)["mean_distance"],
    }


def seen_folds(groups):
    """逐球五折：以四參數組當分層標籤，同組的球盡量分散到各折。"""
    options = dict(n_splits=len(FOLDS), shuffle=True, random_state=RANDOM_SEED)
    indices = np.arange(len(groups))
    with warnings.catch_warnings():
        # 有些組不到五顆球時 sklearn 會警告，這裡本來就預期如此。
        warnings.simplefilter("ignore", UserWarning)
        try:
            return list(StratifiedKFold(**options).split(indices, groups))
        except ValueError:
            # 每組都不到五顆球時無法分層，改用單純隨機切。
            return list(KFold(**options).split(indices))


def seen_evaluation(features, coordinates, groups, winners, progress):
    """「已實測參數」的命中率：同一次連發的其他球都當過教材，再猜這一球。

    不能拿正式模型回測它訓練過的同一批球（等於拿考過的考卷再考一次，會偏高）。
    改成逐球五折：每顆球由「同組其他球都當過教材、只有這顆沒看過」的兩軸勝者模型來猜。
    同組沒有其他球可當教材的球（例如整組只有一顆有效球）不計分；全部都不能計分時回傳 None。
    同組的球多半是同一列連發的五球，所以這是「同一次連發」的重現性；改天重測同一組參數會低一些。
    離群球每折只用教材自己判斷：用全部資料判斷的話，考卷那顆球的落點會影響哪些教材球被剔除，等於偷看。
    """
    predicted = np.empty(coordinates.shape, dtype=float)
    scored = np.zeros(len(groups), dtype=bool)
    total = len(FOLDS) * 2
    for index, (fold, (training, validation)) in enumerate(zip(FOLDS, seen_folds(groups), strict=True)):
        training = training[~outlier_mask(coordinates[training], groups[training])]
        scored[validation] = np.isin(groups[validation], groups[training])
        if not scored[validation].any():
            continue
        for column, axis in enumerate("xy"):
            progress("seen_validation", f"{fold} 折 {winners[axis]}", completed=index * 2 + column, total=total)
            model = make_model(CANDIDATES[winners[axis]][0]).fit(features[training], coordinates[training, column])
            predicted[validation, column] = model.predict(features[validation])
    if not scored.any():
        return None
    return summarize_hits([
        {
            "actual_x": int(actual[0]), "actual_y": int(actual[1]),
            "predicted_x": float(estimate[0]), "predicted_y": float(estimate[1]),
            **landing_errors(actual, estimate),
        }
        for actual, estimate in zip(coordinates[scored], predicted[scored], strict=True)
    ])


def validation_record(ball, fold, predictions, winners):
    x, y = (predictions[winners[axis]] for axis in "xy")
    return {
        "ball_id": ball.ball_id,
        "file_id": ball.file_id,
        "filename": ball.filename,
        "sheet": ball.sheet,
        "excel_row": ball.row,
        "test_id": ball.test_id,
        "serve": ball.serve,
        **dict(zip(PARAMETER_KEYS, ball.parameters, strict=True)),
        "raw_landing": ball.raw_landing,
        "fold": fold,
        "actual_x": ball.landing[0],
        "actual_y": ball.landing[1],
        **{name: predictions[name] for name in CANDIDATES},
        "predicted_x": x,
        "predicted_y": y,
        "baseline_x": predictions["baseline_x"],
        "baseline_y": predictions["baseline_y"],
        **landing_errors(ball.landing, (x, y)),
    }


def train(balls, counts, run_id, progress):
    all_balls = balls
    balls = [ball for ball in balls if is_valid(ball.landing)]
    counts = {
        **counts, "training_balls": len(balls),
        "training_groups": len({ball.parameters for ball in balls}),
    }
    progress("analyzing", "逐球篩選並分析有效落點", counts=counts)
    if not balls:
        raise TrainingError("無有效球可訓練。")
    if counts["training_groups"] < len(FOLDS):
        raise TrainingError("五折驗證至少需要五組不同的有效四參數設定。")
    ball_ids = [ball.ball_id for ball in balls]
    if len(set(ball_ids)) != len(ball_ids):
        raise TrainingError("逐球紀錄包含重複的唯一球號。")

    features = np.asarray([ball.parameters for ball in balls], dtype=int)
    coordinates = np.asarray([ball.landing for ball in balls], dtype=int)
    _, groups = np.unique(features, axis=0, return_inverse=True)
    groups = groups.ravel()
    outliers = outlier_mask(coordinates, groups)
    counts["outlier_balls"] = int(outliers.sum())
    summary = summarize_data(balls, features, coordinates)
    progress("splitting", "建立 A～E 五折", counts=counts)
    folds, split = make_folds(features, coordinates)
    # 離群球不當教材，但仍留在驗證集計分。
    folds = [(training[~outliers[training]], validation) for training, validation in folds]
    for (training, _), fold in zip(folds, FOLDS, strict=True):
        split["folds"][fold]["fitted_balls"] = len(training)

    baseline_names = ("baseline_x", "baseline_y")
    scores = {name: {} for name in (*CANDIDATES, *baseline_names)}
    predictions = {name: {} for name in scores}
    fold_by_id = {}
    completed = 0
    for fold, (training, validation) in zip(FOLDS, folds, strict=True):
        ids = [ball_ids[index] for index in validation]
        fold_by_id.update(dict.fromkeys(ids, fold))
        for column, name in enumerate(baseline_names):
            average = float(coordinates[training, column].mean())
            estimates = [average] * len(validation)
            scores[name][fold] = float(mean_squared_error(coordinates[validation, column], estimates))
            predictions[name].update(dict.fromkeys(ids, average))
        for column, axis in enumerate("xy"):
            estimates = {}
            for algorithm in BASE_ALGORITHMS:
                progress("cross_validation", f"{fold} 折 {algorithm}{axis}",
                         completed=completed, total=CROSS_VALIDATION_FITS)
                model = make_model(algorithm).fit(features[training], coordinates[training, column])
                estimates[algorithm] = model.predict(features[validation])
                completed += 1
            estimates["ENS"] = np.mean([estimates[algorithm] for algorithm in BASE_ALGORITHMS], axis=0)
            for algorithm, values in estimates.items():
                name = f"{algorithm}{axis}"
                scores[name][fold] = float(mean_squared_error(coordinates[validation, column], values))
                predictions[name].update(zip(ids, map(float, values), strict=True))

    progress("evaluating", "選出 X、Y 模型並計算整批評估",
             completed=CROSS_VALIDATION_FITS, total=CROSS_VALIDATION_FITS)
    selection = {
        name: {"folds": fold_scores, "mean": mean(fold_scores.values())}
        for name, fold_scores in scores.items()
    }
    # 同分時依 ALGORITHMS 順序取前者。
    winners = {
        axis: min((f"{algorithm}{axis}" for algorithm in ALGORITHMS), key=lambda name: selection[name]["mean"])
        for axis in "xy"
    }
    records = [
        {
            **validation_record(
                ball, fold_by_id[ball.ball_id],
                {name: by_id[ball.ball_id] for name, by_id in predictions.items()},
                winners,
            ),
            "outlier": int(outlier),
        }
        for ball, outlier in zip(balls, outliers, strict=True)
    ]

    seen = seen_evaluation(features, coordinates, groups, winners, progress)

    models = {}
    kept = ~outliers
    for column, axis in enumerate("xy"):
        winner = winners[axis]
        progress("refitting", f"重訓 {axis.upper()} 軸 {winner}", completed=column, total=2)
        models[axis] = single_threaded(
            make_model(CANDIDATES[winner][0]).fit(features[kept], coordinates[kept, column])
        )
    validity_model, validity = train_validity(all_balls, progress)
    if validity_model is not None:
        models["valid"] = validity_model
    return models, records, {
        "seen_evaluation": seen,
        "run_id": run_id,
        "data": counts,
        "data_summary": summary,
        "split": split,
        "selection": selection,
        "winners": winners,
        "validation_hits": validation_hits(records),
        "evaluation": evaluate(records),
        "baseline_evaluation": evaluate(records, "baseline_x", "baseline_y"),
        "validity": validity,
        "note": REPORT_NOTE,
    }
