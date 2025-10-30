import base64
from io import BytesIO
from typing import List, Dict, Optional
from datasets import load_dataset
from PIL import Image


class HuggingFaceDatasetLoader:
    """HuggingFace 데이터셋 로더"""

    def __init__(self, dataset_name: str, split: str = "train", streaming: bool = False):
        """
        Args:
            dataset_name: HuggingFace 데이터셋 이름
            split: 데이터셋 split (train, validation, test 등)
            streaming: 스트리밍 모드 (True면 디스크에 저장하지 않고 필요한 만큼만 다운로드)
        """
        self.dataset_name = dataset_name
        self.split = split
        self.streaming = streaming
        self.dataset = None

    def load(self):
        """데이터셋 로드"""
        print(f"Loading dataset: {self.dataset_name} ({self.split})...")
        if self.streaming:
            print("Streaming mode: 데이터를 디스크에 저장하지 않습니다")
        self.dataset = load_dataset(self.dataset_name, split=self.split, streaming=self.streaming)
        if not self.streaming:
            print(f"Dataset loaded: {len(self.dataset)} samples")
        else:
            print("Dataset loaded in streaming mode")
        return self

    def image_to_base64(self, image: Image.Image) -> str:
        """
        PIL Image를 base64 문자열로 변환

        Args:
            image: PIL Image 객체

        Returns:
            base64로 인코딩된 이미지 문자열
        """
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        encoded = base64.b64encode(img_bytes).decode('utf-8')
        return encoded

    def prepare_test_data(
        self,
        image_column: str = "image",
        text_column: str = "text",
        num_samples: Optional[int] = None
    ) -> List[Dict[str, str]]:
        """
        테스트 데이터 준비

        Args:
            image_column: 이미지 컬럼 이름
            text_column: 텍스트(ground truth) 컬럼 이름
            num_samples: 사용할 샘플 수 (None이면 전체)

        Returns:
            [{"image": base64_image, "ground_truth": text}, ...] 형식의 리스트
        """
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load() first.")

        test_data = []

        # 스트리밍 모드와 일반 모드 처리 분기
        if self.streaming:
            # 스트리밍 모드: take()로 필요한 만큼만 가져오기
            if num_samples is not None:
                samples = self.dataset.take(num_samples)
                print(f"Preparing {num_samples} samples (streaming)...")
            else:
                samples = self.dataset
                print(f"Preparing samples (streaming, all available)...")
        else:
            # 일반 모드: select()로 슬라이싱
            if num_samples is not None:
                samples = self.dataset.select(range(min(num_samples, len(self.dataset))))
                print(f"Preparing {len(samples)} samples...")
            else:
                samples = self.dataset
                print(f"Preparing {len(samples)} samples...")

        for idx, sample in enumerate(samples):
            try:
                # 이미지와 텍스트 추출
                image = sample[image_column]
                ground_truth = sample[text_column]

                # PIL Image가 아닌 경우 변환
                if not isinstance(image, Image.Image):
                    image = Image.open(BytesIO(image))

                # base64로 변환
                base64_image = self.image_to_base64(image)

                test_data.append({
                    "image": base64_image,
                    "ground_truth": ground_truth
                })

                if (idx + 1) % 10 == 0:
                    print(f"Processed {idx + 1} samples")

            except Exception as e:
                print(f"Error processing sample {idx}: {e}")
                continue

        print(f"Prepared {len(test_data)} samples successfully")
        return test_data

    def get_sample(self, index: int = 0) -> Dict:
        """
        단일 샘플 가져오기

        Args:
            index: 샘플 인덱스

        Returns:
            샘플 데이터
        """
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load() first.")

        return self.dataset[index]


class KoreanOCRDatasetLoader(HuggingFaceDatasetLoader):
    """AbdullahRian/Korean.OCR.Img.text.pair 데이터셋 전용 로더"""

    def __init__(self, split: str = "train", streaming: bool = False):
        """
        Args:
            split: 데이터셋 split
            streaming: 스트리밍 모드 (True면 디스크에 저장하지 않고 필요한 만큼만 다운로드)
        """
        super().__init__("AbdullahRian/Korean.OCR.Img.text.pair", split, streaming)

    def prepare_test_data(self, num_samples: Optional[int] = None) -> List[Dict[str, str]]:
        """
        Korean OCR 데이터셋 준비
        (이 데이터셋의 컬럼명에 맞게 자동 설정)

        Args:
            num_samples: 사용할 샘플 수 (None이면 전체)

        Returns:
            테스트 데이터 리스트
        """
        # 데이터셋의 실제 컬럼명 확인 필요 - 기본값은 'image', 'text'
        return super().prepare_test_data(
            image_column="jpg",
            text_column="txt",
            num_samples=num_samples
        )
