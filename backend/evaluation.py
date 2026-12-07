"""用已發布的 X、Y 模型評估一份獨立測試活頁簿。"""

from .excel_loader import DataError, read_excel
from .training import evaluate, is_valid, landing_errors, validation_hits


def evaluate_test_workbook(published, source):
    """對每顆有效實測球評分，並標出哪些球的四參數已用於訓練。"""
    balls, counts = read_excel([source], lambda *args: None)
    balls = [ball for ball in balls if is_valid(ball.landing)]
    ball_counts = {
        key: counts[key] for key in ("valid_balls", "invalid_balls", "missing_balls")
    }
    if not balls:
        raise DataError("無有效球可評估", counts=ball_counts)

    features = list(dict.fromkeys(ball.parameters for ball in balls))
    predicted_x = published.models["x"].predict(features)
    predicted_y = published.models["y"].predict(features)
    by_parameters = {
        parameters: (float(x), float(y))
        for parameters, x, y in zip(features, predicted_x, predicted_y, strict=True)
    }
    records = []
    unseen = []
    for ball in balls:
        predicted = by_parameters[ball.parameters]
        record = {
            "actual_x": ball.landing[0], "actual_y": ball.landing[1],
            "predicted_x": predicted[0], "predicted_y": predicted[1],
            **landing_errors(ball.landing, predicted),
        }
        records.append(record)
        if ball.parameters not in published.settings:
            unseen.append(record)
    seen_balls = len(records) - len(unseen)
    return {
        "run_id": published.run_id,
        "filename": source.filename,
        "counts": ball_counts,
        "evaluation": evaluate(records),
        "hits": validation_hits(records),
        "seen_balls": seen_balls,
        # 只有部分球看過時，另外給「從未訓練過的球」的命中數，才能代表新資料的準確率。
        "unseen": {"balls": len(unseen), **validation_hits(unseen)} if unseen and seen_balls else None,
    }
