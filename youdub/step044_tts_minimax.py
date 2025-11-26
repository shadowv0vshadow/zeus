# coding=utf-8
"""
MiniMax TTS 模块
使用 MiniMax 平台的语音合成服务进行文本转语音
支持模型：speech-01-turbo, speech-01-hd, speech-01
参考文档：https://www.minimaxi.com/document/guides/speech-generation/t2a-v2-api
"""

import os
import time
import json
import requests
import librosa
import soundfile as sf
import numpy as np
from loguru import logger
from dotenv import load_dotenv
from .utils import save_wav

load_dotenv()

# MiniMax 配置
# 支持两种环境变量名：MINIMAX_API_KEY 或 MINIMAX_KEY
MINIMAX_API_KEY = os.getenv("MINIMAX_API_KEY") or os.getenv("MINIMAX_KEY", "")
MINIMAX_GROUP_ID = os.getenv("MINIMAX_GROUP_ID", "")

# API 配置
MINIMAX_API_URL = os.getenv("MINIMAX_API_URL", "https://api.minimax.chat/v1/t2a_v2")

# 支持的模型列表
MINIMAX_TTS_MODELS = [
    "speech-01-turbo",  # 快速模型，适合实时应用
    "speech-01-hd",     # 高质量模型，适合有声书和配音
    "speech-01",        # 标准模型
]

# MiniMax 支持的音色列表（部分常用音色）
# 完整音色列表请参考官方文档
MINIMAX_VOICES = {
    "zh": {
        # 中文音色
        "male-qn-qingse": "青涩青年音-男",
        "male-qn-jingying": "精英青年音-男",
        "male-qn-badao": "霸道青年音-男",
        "male-qn-daxuesheng": "青年大学生-男",
        "female-shaonv": "少女音",
        "female-yujie": "御姐音",
        "female-chengshu": "成熟女性",
        "female-tianmei": "甜美女性",
        "presenter_male": "男性主持人",
        "presenter_female": "女性主持人",
        "audiobook_male_1": "有声书男声1",
        "audiobook_male_2": "有声书男声2",
        "audiobook_female_1": "有声书女声1",
        "audiobook_female_2": "有声书女声2",
    },
    "en": {
        # 英文音色
        "male-en-us": "美式英语男声",
        "female-en-us": "美式英语女声",
        "male-en-uk": "英式英语男声",
        "female-en-uk": "英式英语女声",
        "Credible_Alex": "Credible Alex (可能需要验证ID)",
        "male-qn-credible-alex": "Credible Alex (备选ID)",
    },
}

# 默认音色（根据语言自动选择）
DEFAULT_VOICES = {
    "zh": "male-qn-jingying",  # 精英青年音-男
    "en": "male-en-us",        # 美式英语男声
}


def init_minimax_tts():
    """初始化 MiniMax TTS"""
    if not MINIMAX_API_KEY:
        logger.warning("MINIMAX_API_KEY 未设置，无法使用 MiniMax TTS")
        return False
    if not MINIMAX_GROUP_ID:
        logger.warning("MINIMAX_GROUP_ID 未设置，无法使用 MiniMax TTS")
        return False
    logger.info("MiniMax TTS 初始化成功")
    return True


def tts(text, output_path, speaker_wav=None, model="speech-01-turbo", language="zh", voice=None):
    """使用 MiniMax TTS 生成语音

    Args:
        text: 要合成的文本
        output_path: 输出音频文件路径
        speaker_wav: 说话人参考音频（MiniMax 支持声音克隆，但需要额外配置）
        model: 模型名称，可选：
            - 'speech-01-turbo': 快速模型（推荐，适合实时应用）
            - 'speech-01-hd': 高质量模型（适合有声书和配音）
            - 'speech-01': 标准模型
        language: 语言代码，'zh' 表示中文，'en' 表示英文
        voice: 音色名称，如 'male-qn-jingying', 'female-shaonv' 等
            如果不指定，会根据 language 自动选择合适的默认音色
            可用音色列表见 MINIMAX_VOICES

    Raises:
        ValueError: 当 MiniMax 配置缺失时抛出
    """
    if os.path.exists(output_path):
        logger.info(f"MiniMax TTS {text} 已存在")
        return

    # 检查文本是否为空
    if not text or not text.strip():
        logger.warning(f"文本为空，创建静音文件: {output_path}")
        # 创建0.1秒的静音文件
        silence = np.zeros(int(0.1 * 24000))
        sf.write(output_path, silence, 24000, format="WAV")
        return

    if not MINIMAX_API_KEY:
        error_msg = (
            "MiniMax TTS 配置缺失。请在 .env 文件中设置：\n"
            "  MINIMAX_API_KEY=your_api_key\n"
            "  或 MINIMAX_KEY=your_api_key\n\n"
            "从 https://www.minimaxi.com 获取 API Key\n"
            "或者切换到其他 TTS 模型（bytedance、aliyun 或 xtts_v2）"
        )
        logger.error(error_msg)
        raise ValueError("MINIMAX_API_KEY 或 MINIMAX_KEY 环境变量未设置")

    # GROUP_ID 是可选的，如果没有设置则不添加到 URL 参数中
    if not MINIMAX_GROUP_ID:
        logger.info("MINIMAX_GROUP_ID 未设置，将使用默认 Group（如果 API Key 中包含 Group 信息）")

    # 如果没有指定 voice，根据 language 自动选择默认音色
    if voice is None:
        voice = DEFAULT_VOICES.get(language, "male-qn-jingying")
        logger.info(f"未指定音色，自动选择 {language} 语言的默认音色: {voice}")
    else:
        logger.info(f"使用指定音色: {voice}")

    for retry in range(3):
        try:
            # 构建请求头
            headers = {
                "Authorization": f"Bearer {MINIMAX_API_KEY}",
                "Content-Type": "application/json",
            }

            # 构建请求体
            payload = {
                "model": model,
                "text": text,
                "stream": False,  # 非流式请求
                "voice_setting": {
                    "voice_id": voice,
                    "speed": 1.0,      # 语速，范围 0.5-2.0
                    "vol": 1.0,        # 音量，范围 0.1-10.0
                    "pitch": 0,        # 音调，范围 -12 到 12
                },
                "audio_setting": {
                    "sample_rate": 24000,  # 采样率
                    "bitrate": 128000,     # 比特率
                    "format": "mp3",       # 输出格式
                },
            }

            # 如果设置了 GROUP_ID，添加到 URL 参数中
            url = MINIMAX_API_URL
            if MINIMAX_GROUP_ID:
                url = f"{MINIMAX_API_URL}?GroupId={MINIMAX_GROUP_ID}"

            logger.info(f"使用 {model} 进行语音合成")

            # 发送请求
            response = requests.post(url, headers=headers, json=payload, timeout=60)

            # 检查响应状态
            if response.status_code != 200:
                error_msg = f"MiniMax TTS API 调用失败: status_code={response.status_code}, message={response.text}"
                logger.warning(f"{error_msg} (重试 {retry + 1}/3)")
                if retry < 2:
                    time.sleep(0.5)
                    continue
                else:
                    raise Exception(error_msg)

            # 解析响应
            result = response.json()

            # 检查是否有错误
            if "base_resp" in result and result["base_resp"].get("status_code") != 0:
                error_msg = f"MiniMax TTS API 返回错误: {result['base_resp'].get('status_msg', '未知错误')}"
                logger.warning(f"{error_msg} (重试 {retry + 1}/3)")
                if retry < 2:
                    time.sleep(0.5)
                    continue
                else:
                    raise Exception(error_msg)

            # 提取音频数据
            if "audio_file" not in result or not result["audio_file"]:
                error_msg = "MiniMax TTS API 响应中没有音频数据"
                logger.warning(f"{error_msg} (重试 {retry + 1}/3)")
                if retry < 2:
                    time.sleep(0.5)
                    continue
                else:
                    raise ValueError(error_msg)

            # 音频数据是 base64 编码的
            import base64
            audio_data = base64.b64decode(result["audio_file"])

            # 保存音频文件（先保存到临时文件）
            temp_path = output_path + ".tmp.mp3"

            with open(temp_path, "wb") as f:
                f.write(audio_data)

            # 验证并转换音频文件为标准 WAV 格式
            try:
                # 使用 librosa 加载音频（支持多种格式）
                wav, sample_rate = librosa.load(temp_path, sr=24000)

                # 使用 soundfile 保存为标准 WAV 格式（RIFF）
                sf.write(output_path, wav, sample_rate, format="WAV")

                # 删除临时文件
                if os.path.exists(temp_path):
                    os.remove(temp_path)

                logger.info(f"MiniMax TTS 成功: {text[:50]}... -> {output_path} (长度: {len(wav)/sample_rate:.2f}s)")
            except Exception as e:
                # 如果转换失败，尝试直接使用临时文件
                if os.path.exists(temp_path):
                    import shutil
                    shutil.move(temp_path, output_path)
                    logger.warning(f"音频格式转换失败，使用原始文件: {e}")
                else:
                    raise Exception(f"音频验证和转换失败: {e}")

            break  # 成功处理，跳出重试循环

        except Exception as e:
            logger.warning(f"MiniMax TTS 失败 (重试 {retry + 1}/3): {e}")
            if retry < 2:
                time.sleep(0.5)
            else:
                raise


def get_available_models():
    """获取可用的 MiniMax TTS 模型列表"""
    return MINIMAX_TTS_MODELS


def get_available_voices(language="zh"):
    """获取指定语言可用的音色列表

    Args:
        language: 语言代码，'zh', 'en'

    Returns:
        dict: 音色名称到描述的映射
    """
    return MINIMAX_VOICES.get(language, {})


def get_default_voice(language="zh"):
    """获取指定语言的默认音色

    Args:
        language: 语言代码，'zh', 'en'

    Returns:
        str: 默认音色名称
    """
    return DEFAULT_VOICES.get(language, "male-qn-jingying")


if __name__ == "__main__":
    # 测试
    test_text = "你好，这是 MiniMax 语音合成测试"
    test_output = "test_minimax_tts.wav"
    test_speaker = None  # 可选：提供参考音频路径
    tts(test_text, test_output, speaker_wav=test_speaker, model="speech-01-turbo")
