"""
main.py —— 命令行入口（"车壳"之一）
================================================
这是给你"用命令行"用的外壳。它负责：
    1. 读取配置、组装好引擎
    2. 遍历文件夹里的每张图片
    3. 调用引擎识别，并按识别结果重命名、保存到输出文件夹

它本身不含识别逻辑 —— 真正干活的是 vision_core.py 里的引擎。
以后做网页时，你会再写一个"网页外壳"，但调用的还是同一个引擎。

用法（在命令行里）：
    python main.py 图片文件夹路径
    python main.py ./images -o ./results
"""

import os
import shutil
import argparse

from config import Config
from providers import OpenAICompatibleProvider
from vision_core import VisionExtractor

# 支持的图片格式
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def build_extractor() -> VisionExtractor:
    """根据 config.py 的配置，组装好一台"识别引擎"。"""
    if not Config.API_KEY:
        raise SystemExit(
            "\n❌ 没有检测到 API 密钥！\n"
            "   请先设置环境变量 VISION_API_KEY，"
            "或复制 .env.example 为 .env 并填入你的密钥。\n"
        )

    provider = OpenAICompatibleProvider(
        api_key=Config.API_KEY,
        base_url=Config.BASE_URL,
        model_name=Config.MODEL_NAME,
        temperature=Config.TEMPERATURE,
        max_tokens=Config.MAX_TOKENS,
    )

    return VisionExtractor(
        provider=provider,
        prompt=Config.TASK_PROMPT,
        extract_regex=Config.EXTRACT_REGEX,
        max_image_size=Config.MAX_IMAGE_SIZE,
        max_retries=Config.MAX_RETRIES,
        retry_delay=Config.RETRY_DELAY,
    )


def _safe_name(text: str) -> str:
    """把识别结果转成合法的文件名（去掉文件名里不允许的字符）。"""
    for ch in r'/\:*?"<>|':
        text = text.replace(ch, "_")
    return text.strip() or "未命名"


def _unique_path(folder: str, name: str, ext: str) -> str:
    """避免重名覆盖：如果文件已存在，自动加 _1 _2 …"""
    candidate = os.path.join(folder, f"{name}{ext}")
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(folder, f"{name}_{counter}{ext}")
        counter += 1
    return candidate


def process_directory(input_dir: str, output_dir: str):
    """批量处理一个文件夹里的所有图片。"""
    if not os.path.isdir(input_dir):
        raise SystemExit(f"❌ 输入文件夹不存在：{input_dir}")

    os.makedirs(output_dir, exist_ok=True)
    extractor = build_extractor()

    images = [f for f in os.listdir(input_dir) if f.lower().endswith(VALID_EXT)]
    total = len(images)
    if total == 0:
        print("⚠️  这个文件夹里没有找到图片。")
        return

    print(f"\n🚀 开始处理，共 {total} 张图片\n")
    success = fail = 0

    for i, name in enumerate(images, start=1):
        path = os.path.join(input_dir, name)
        ext = os.path.splitext(name)[1]
        print(f"[{i}/{total}] {name}")

        result = extractor.extract_from_path(path)

        if result.success and result.extracted:
            dest = _unique_path(output_dir, _safe_name(result.extracted), ext)
            shutil.copy(path, dest)
            print(f"   ✅ 识别为：{result.extracted}  ->  {os.path.basename(dest)}")
            success += 1
        else:
            origin = os.path.splitext(name)[0]
            dest = _unique_path(output_dir, f"未识别_{origin}", ext)
            shutil.copy(path, dest)
            reason = result.raw_text or result.error
            print(f"   ⚠️  未识别（原因/原始返回：{reason}）")
            fail += 1

    print(f"\n🎉 完成！成功 {success} 张，失败 {fail} 张。")
    print(f"   结果已保存到：{os.path.abspath(output_dir)}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AI 视觉识别小工具：批量识别图片内容并按结果重命名"
    )
    parser.add_argument("input", help="输入图片文件夹的路径")
    parser.add_argument("-o", "--output", default="output",
                        help="输出文件夹路径（默认：output）")
    args = parser.parse_args()

    process_directory(args.input, args.output)
