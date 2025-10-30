import base64
import tempfile
import os
from typing import Optional
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer
from ocr_base import OCRBase


class DeepSeekOCRModel(OCRBase):
    """DeepSeek OCR 모델 구현"""

    def __init__(self, config: Optional[dict] = None):
        """
        Args:
            config: DeepSeek OCR 설정
                - model_name: 모델 이름 (기본값: 'deepseek-ai/DeepSeek-OCR')
                - prompt: OCR 프롬프트 (기본값: '<image>\nFree OCR. ')
                - base_size: 베이스 크기 (기본값: 1024)
                - image_size: 이미지 크기 (기본값: 640)
                - crop_mode: 크롭 모드 (기본값: True)
                - use_gpu: GPU 사용 여부 (기본값: True)
                - gpu_device: GPU 디바이스 번호 (기본값: '0')
        """
        super().__init__(config)

        model_name = self.config.get('model_name', 'deepseek-ai/DeepSeek-OCR')
        use_gpu = self.config.get('use_gpu', True)
        gpu_device = self.config.get('gpu_device', '0')

        # GPU 설정
        if use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_device

        # 모델과 토크나이저 로드
        print(f"Loading DeepSeek OCR model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            _attn_implementation='flash_attention_2',
            trust_remote_code=True,
            use_safetensors=True
        )

        # 모델을 evaluation 모드로 설정
        self.model = self.model.eval()

        # GPU 사용 시 설정
        if use_gpu and torch.cuda.is_available():
            self.model = self.model.cuda().to(torch.bfloat16)
            print("DeepSeek OCR model loaded on GPU")
        else:
            print("DeepSeek OCR model loaded on CPU")

    def extract_text(self, base64_image: str) -> str:
        """
        base64 이미지에서 텍스트 추출

        Args:
            base64_image: base64로 인코딩된 이미지 문자열

        Returns:
            추출된 텍스트
        """
        # base64 디코딩
        if ',' in base64_image:
            base64_image = base64_image.split(',')[1]

        image_data = base64.b64decode(base64_image)

        # 임시 파일로 저장 (DeepSeek은 파일 경로를 요구함)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp_file:
            tmp_file.write(image_data)
            tmp_path = tmp_file.name

        try:
            # DeepSeek OCR 실행
            prompt = self.config.get('prompt', '<image>\nFree OCR. ')
            base_size = self.config.get('base_size', 1024)
            image_size = self.config.get('image_size', 640)
            crop_mode = self.config.get('crop_mode', True)

            # 임시 출력 디렉토리 생성
            with tempfile.TemporaryDirectory() as output_dir:
                result = self.model.infer(
                    self.tokenizer,
                    prompt=prompt,
                    image_file=tmp_path,
                    output_path=output_dir,
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=crop_mode,
                    save_results=False,
                    test_compress=False
                )

            return result

        finally:
            # 임시 파일 삭제
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def get_model_name(self) -> str:
        """
        OCR 모델의 이름 반환

        Returns:
            모델 이름
        """
        model_name = self.config.get('model_name', 'deepseek-ai/DeepSeek-OCR')
        base_size = self.config.get('base_size', 1024)
        image_size = self.config.get('image_size', 640)
        crop_mode = self.config.get('crop_mode', True)

        # 모델 크기 정보 추가
        if base_size == 512 and image_size == 512 and not crop_mode:
            size_info = "Tiny"
        elif base_size == 640 and image_size == 640 and not crop_mode:
            size_info = "Small"
        elif base_size == 1024 and image_size == 1024 and not crop_mode:
            size_info = "Base"
        elif base_size == 1280 and image_size == 1280 and not crop_mode:
            size_info = "Large"
        elif base_size == 1024 and image_size == 640 and crop_mode:
            size_info = "Gundam"
        else:
            size_info = f"Custom({base_size}/{image_size})"

        return f"DeepSeek-OCR ({size_info})"
