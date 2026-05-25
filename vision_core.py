"""
vision_core.py —— 核心引擎（"发动机"）
================================================
这是整个工具的心脏。它只负责一件事：
    输入一张图片  ->  返回识别结果（一个 VisionResult 对象）

关键设计：这里【不打印、不复制文件、不管命令行】。
为什么？因为这样它就是"纯净"的，谁都能调用它：
    - 命令行批处理（main.py）可以调用它
    - 以后的网页后端（比如 FastAPI）也可以直接调用它
这就是"以后能接网页"的底层原因 —— 发动机和车壳分开了。
"""

import re
import time
import base64
from dataclasses import dataclass

import cv2
import numpy as np

from providers import BaseVisionProvider


@dataclass
class VisionResult:
    """识别结果的统一格式。不管成功失败，都返回这个结构，外层好处理。"""
    success: bool          # 是否成功
    raw_text: str = ""     # AI 返回的原始文字（未处理）
    cleaned_text: str = "" # 清洗后的文字（去掉空格等干扰字符）
    extracted: str = ""    # 最终提取到的内容（用于命名文件等）
    error: str = ""        # 失败时的错误说明


class VisionExtractor:
    """视觉识别引擎。把'AI 服务'和'识别任务'组装在一起。"""

    def __init__(self, provider: BaseVisionProvider, prompt: str,
                 extract_regex: str = "", max_image_size: int = 1800,
                 max_retries: int = 3, retry_delay: int = 2):
        self.provider = provider                  # 用哪个 AI 服务（来自 providers.py）
        self.prompt = prompt                       # 识别任务指令
        self.regex = re.compile(extract_regex) if extract_regex else None
        self.max_image_size = max_image_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    # ============ 对外的两个入口 ============

    def extract_from_path(self, image_path: str) -> VisionResult:
        """【给命令行用】传入图片文件路径。"""
        try:
            with open(image_path, "rb") as f:
                image_bytes = f.read()
        except Exception as e:
            return VisionResult(success=False, error=f"读取文件失败: {e}")
        return self.extract_from_bytes(image_bytes)

    def extract_from_bytes(self, image_bytes: bytes) -> VisionResult:
        """【给网页用】传入图片的二进制数据。
        以后做网页时，用户上传的图片就是二进制，直接喂给这个方法即可。"""
        b64 = self._to_base64(image_bytes)
        if b64 is None:
            return VisionResult(success=False, error="图片解码失败，可能不是有效的图片文件")

        raw = self._call_with_retry(b64)
        if raw is None:
            return VisionResult(success=False, error="AI 接口多次调用均失败")

        cleaned = self._sanitize(raw)

        # 情况一：设置了正则规则 -> 从识别结果里精确提取
        if self.regex:
            match = self.regex.search(cleaned)
            if match:
                # 有捕获组就取第一组，否则取整段匹配
                value = match.group(1) if match.groups() else match.group(0)
                return VisionResult(True, raw, cleaned, value)
            return VisionResult(False, raw, cleaned, "", error="识别结果不符合设定的规则")

        # 情况二：没设置正则 -> 直接把识别结果当作最终内容（适合"识别任何东西"）
        return VisionResult(True, raw, cleaned, cleaned)

    # ============ 内部工具方法 ============

    def _to_base64(self, image_bytes: bytes):
        """把图片二进制解码、按需缩小，再编码成 base64 字符串。
        用 numpy 解码而非直接读路径，可以兼容中文文件名。"""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None

        h, w = img.shape[:2]
        if max(h, w) > self.max_image_size:
            scale = self.max_image_size / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)

        ok, buffer = cv2.imencode(".jpg", img)
        if not ok:
            return None
        return base64.b64encode(buffer).decode("utf-8")

    def _call_with_retry(self, b64: str):
        """调用 AI，失败自动重试几次（应对偶发的超时/限流）。"""
        for attempt in range(1, self.max_retries + 1):
            try:
                return self.provider.recognize(b64, self.prompt)
            except Exception as e:
                print(f"      [重试 {attempt}/{self.max_retries}] 调用失败: {e}")
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay)
        return None

    def _sanitize(self, text: str) -> str:
        """清洗 AI 返回的文字，去掉常见的干扰字符。
        注意：原始结果仍保存在 raw_text 里，这里清洗不会丢信息。"""
        for ch in [" ", "\n", "\t", "·", "•"]:
            text = text.replace(ch, "")
        return text.strip()
