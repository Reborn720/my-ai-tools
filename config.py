"""
config.py —— 配置中心
================================================
所有"可以调整的东西"都集中放在这里，方便管理。
密钥这类敏感信息从【环境变量】读取，绝不写死在代码里，
这样把代码传上 GitHub 也不会泄露你的账号。
"""

import os

# 尝试自动加载同目录下的 .env 文件（如果你装了 python-dotenv）
# .env 文件用来存放你的密钥等私密配置，且不会被上传到 GitHub
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # 没装 python-dotenv 也没关系，直接用系统环境变量即可
    pass


class Config:
    # ---------- AI 服务配置（核心：换模型只改这三行） ----------
    # 你的 API 密钥（必填）。从环境变量 VISION_API_KEY 读取。
    API_KEY = os.getenv("VISION_API_KEY", "")

    # AI 服务地址。默认是阿里通义千问；换成 OpenAI、DeepSeek 等只需改这个值。
    BASE_URL = os.getenv("VISION_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    # 模型名称。比如 qwen-vl-max（通义）、gpt-4o（OpenAI）等。
    MODEL_NAME = os.getenv("VISION_MODEL", "qwen-vl-max")

    # ---------- 任务配置（核心：识别什么内容，改这两行） ----------
    # 告诉 AI 要做什么。识别车牌、身份证、发票号……只需改这句话。
    TASK_PROMPT = os.getenv(
        "VISION_PROMPT",
        "请识别这张图片中的主要文字内容（例如编号、车牌号、单据号等），"
        "只返回内容本身，不要任何多余的解释或标点。"
    )

    # 正则提取规则。用来从 AI 返回的文字里抽取你真正想要的部分。
    # 留空 = 不做提取，直接使用 AI 的识别结果（适合"识别任何东西"）。
    EXTRACT_REGEX = os.getenv("VISION_REGEX", "")

    # ---------- 图像与模型参数（一般不用改） ----------
    MAX_IMAGE_SIZE = 1800   # 图片最长边超过这个像素就缩小，省流量、提速度
    TEMPERATURE = 0.1       # 越低 AI 越"老实"，识别任务建议保持低值
    MAX_TOKENS = 100        # AI 最多返回多少内容

    # ---------- 网络重试（接口偶尔抽风时自动重试） ----------
    MAX_RETRIES = 3         # 失败最多重试几次
    RETRY_DELAY = 2         # 每次重试间隔几秒
