from typing import Tuple


def calculate_cer(prediction: str, ground_truth: str) -> float:
    """
    Character Error Rate (CER) 계산

    CER = (S + D + I) / N
    S: 치환(Substitution) 횟수
    D: 삭제(Deletion) 횟수
    I: 삽입(Insertion) 횟수
    N: ground_truth의 총 문자 수

    Args:
        prediction: OCR 모델이 예측한 텍스트
        ground_truth: 정답 텍스트

    Returns:
        CER 값 (0.0 ~ 1.0, 낮을수록 좋음)
    """
    if len(ground_truth) == 0:
        return 0.0 if len(prediction) == 0 else 1.0

    # Levenshtein distance 계산
    distance = levenshtein_distance(prediction, ground_truth)
    cer = distance / len(ground_truth)

    return cer


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    두 문자열 간의 Levenshtein distance 계산

    Args:
        s1: 첫 번째 문자열
        s2: 두 번째 문자열

    Returns:
        Levenshtein distance
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)

    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            # 삽입, 삭제, 치환 비용 계산
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def calculate_cer_detailed(prediction: str, ground_truth: str) -> Tuple[float, dict]:
    """
    상세한 CER 정보 반환

    Args:
        prediction: OCR 모델이 예측한 텍스트
        ground_truth: 정답 텍스트

    Returns:
        (CER 값, 상세 정보 딕셔너리)
    """
    distance = levenshtein_distance(prediction, ground_truth)
    cer = distance / len(ground_truth) if len(ground_truth) > 0 else 0.0

    details = {
        "cer": cer,
        "edit_distance": distance,
        "prediction_length": len(prediction),
        "ground_truth_length": len(ground_truth),
        "prediction": prediction,
        "ground_truth": ground_truth
    }

    return cer, details
