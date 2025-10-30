from typing import Optional, Dict
from ocr_base import OCRBase
from ocr_easyocr import EasyOCRModel
from ocr_paddle import PaddleOCRModel
from ocr_deepseek import DeepSeekOCRModel


class OCRFactory:
    """OCR 모델 팩토리 클래스"""

    @staticmethod
    def create_ocr(model_type: str, config: Optional[Dict] = None) -> OCRBase:
        """
        OCR 모델 생성

        Args:
            model_type: 모델 타입 ('easyocr', 'paddle', 'deepseek')
            config: 모델별 설정 옵션

        Returns:
            OCRBase를 상속한 OCR 모델 인스턴스

        Raises:
            ValueError: 지원하지 않는 모델 타입인 경우
        """
        model_type = model_type.lower()

        if model_type == 'easyocr':
            return EasyOCRModel(config)
        elif model_type == 'paddle' or model_type == 'paddleocr':
            return PaddleOCRModel(config)
        elif model_type == 'deepseek':
            return DeepSeekOCRModel(config)
        else:
            raise ValueError(
                f"지원하지 않는 모델 타입입니다: {model_type}. "
                f"사용 가능한 타입: 'easyocr', 'paddle', 'deepseek'"
            )

    @staticmethod
    def get_available_models() -> list:
        """
        사용 가능한 모델 타입 반환

        Returns:
            모델 타입 리스트
        """
        return ['easyocr', 'paddle', 'deepseek']
