"""
providers.py —— AI 服务抽象层（"加油口"）
================================================
这一层负责"怎么跟 AI 大模型对话"。

为什么要单独一层？
因为不同公司的大模型五花八门，但好消息是：通义、OpenAI、DeepSeek、Kimi 等
绝大多数都支持【OpenAI 兼容接口】。所以我们只需要一个标准接口类，
换模型时改 config.py 里的 base_url / model / key 三个值即可，这里的代码完全不用动。

如果将来遇到某个"不兼容 OpenAI 接口"的模型（比如某些自建模型），
你只需要照着 OpenAICompatibleProvider 再写一个新类，
继承 BaseVisionProvider 并实现 recognize 方法即可。这就是"可扩展"。
"""

from abc import ABC, abstractmethod
from openai import OpenAI


class BaseVisionProvider(ABC):
    """所有 AI 服务的统一接口（抽象基类）。
    任何接入的模型都必须能做到一件事：给它一张图，它返回识别到的文字。"""

    @abstractmethod
    def recognize(self, base64_image: str, prompt: str) -> str:
        """输入：图片的 base64 编码 + 任务指令；输出：AI 识别出的文字。"""
        raise NotImplementedError


class OpenAICompatibleProvider(BaseVisionProvider):
    """适用于所有兼容 OpenAI 接口的服务（通义、OpenAI、DeepSeek、Kimi 等）。"""

    def __init__(self, api_key: str, base_url: str, model_name: str,
                 temperature: float = 0.1, max_tokens: int = 100):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def recognize(self, base64_image: str, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                        },
                    ],
                }
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()
