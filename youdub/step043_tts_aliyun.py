# coding=utf-8
"""
阿里云百炼 TTS 模块
支持 CosyVoice、Qwen-TTS 和 Sambert 系列模型
"""

import os
import time
import dashscope
from loguru import logger

# 从环境变量获取 API Key
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")

# 检查是否使用 tts_v2 模块
USE_TTS_V2 = False
try:
    from dashscope.audio.tts_v2 import SpeechSynthesizer as TTSV2Synth
    USE_TTS_V2 = True
except ImportError:
    USE_TTS_V2 = False


def init_aliyun_tts():
    """初始化阿里云百炼 TTS"""
    if not DASHSCOPE_API_KEY:
        logger.error("DASHSCOPE_API_KEY not found in environment variables")
        return False
    
    # 设置 API Key
    dashscope.api_key = DASHSCOPE_API_KEY
    
    logger.info(f"阿里云百炼 TTS 初始化成功，使用模块: {'tts_v2' if USE_TTS_V2 else 'tts'}")
    return True


# 阿里云 TTS 模型列表
# 参考文档：https://help.aliyun.com/zh/model-studio/cosyvoice-python-sdk# 阿里云 TTS 模型列表
ALIYUN_TTS_MODELS = [
    "cosyvoice-v1",
    "qwen-tts-latest",  # 最新版本，支持更多音色
    "qwen-tts",  # 基础版本
    "qwen-tts-2025-05-22",  # 快照版本
    "qwen-tts-2025-04-10",  # 快照版本
    "sambert-zh-v1",
]

# Qwen-TTS 支持的音色列表
QWEN_TTS_VOICES = {
    "zh": {
        "Cherry": "芊悦 - 阳光积极、亲切自然小姐姐",
        "Serena": "苏瑶 - 温柔小姐姐",
        "Ethan": "晨煦 - 阳光、温暖、活力、朝气",
        "Chelsie": "千雪 - 二次元虚拟女友",
        "Sunny": "四川-晴儿 - 甜到你心里的川妹子（仅latest/2025-05-22）",
        "Jada": "上海-阿珍 - 风风火火的沪上阿姐（仅latest/2025-05-22）",
        "Dylan": "北京-晓东（仅latest/2025-05-22）",
    },
    "en": {
        "Cherry": "芊悦 - Sunny and positive",
        "Serena": "苏瑶 - Gentle voice",
        "Ethan": "晨煦 - Warm and energetic",
        "Chelsie": "千雪 - Anime style",
    }
}


def get_qwen_voices(language="zh"):
    """获取 Qwen-TTS 支持的音色列表
    
    Args:
        language: 语言代码，'zh' 或 'en'
    
    Returns:
        dict: 音色名称到描述的映射
    """
    return QWEN_TTS_VOICES.get(language, {})


# CosyVoice 支持的音色列表
# 参考：阿里云百炼 CosyVoice 音色列表
COSYVOICE_VOICES = {
    "zh": {
        "longyue_v2": "龙悦 - 女声，温柔知性",
        "longxiaochun": "龙小春 - 女声，活泼可爱",
        "longwan": "龙婉 - 女声，成熟稳重",
        "longxiaoxia": "龙小夏 - 女声，清新自然",
        "longxiaomo": "龙小墨 - 女声，温柔甜美",
        "longshuo": "龙硕 - 男声，浑厚有力",
        "longxiaobei": "龙小北 - 男声，阳光活力",
        "longfei": "龙飞 - 男声，沉稳大气",
        "longjing": "龙晶 - 男声，清晰明朗",
    },
    "en": {
        "longyue_v2": "Longyue - Female, gentle and intellectual",
    }
}

# Sambert 支持的音色列表
SAMBERT_VOICES = {
    "zh": {
        "zhiyan_emo": "知燕 - 女声，情感丰富",
        "zhimi_emo": "知米 - 女声，亲切自然",
        "zhixiaobai": "知小白 - 女声，清新甜美",
        "zhixiaoxia": "知小夏 - 女声，活泼可爱",
        "zhixiaomei": "知小梅 - 女声，温柔知性",
        "zhibei_emo": "知贝 - 男声，沉稳大气",
        "zhitian_emo": "知甜 - 男声，阳光活力",
    }
}

# 默认音色
DEFAULT_VOICES = {
    "zh": "longyue_v2",
    "en": "longyue_v2",
}


def get_available_voices(language="zh"):
    """获取可用的音色列表
    
    Args:
        language: 语言代码，'zh' 或 'en'
    
    Returns:
        dict: 音色名称到描述的映射
    """
    return COSYVOICE_VOICES.get(language, {})


def tts(text, output_path, speaker_wav=None, model="cosyvoice-v1", language="zh", voice=None):
    """使用阿里云百炼 TTS 生成语音
    
    Args:
        text: 要合成的文本
        output_path: 输出音频文件路径
        speaker_wav: 参考音频（暂不使用）
        model: 模型名称
        language: 语言代码
        voice: 音色名称
    """
    if not init_aliyun_tts():
        raise RuntimeError("Failed to initialize Aliyun TTS")
    
    # 检查文件是否已存在
    if os.path.exists(output_path):
        logger.info(f"阿里云百练TTS {text} 已存在")
        return
    
    # 默认音色处理
    if not voice:
        if model.startswith("qwen"):
            voice = "Cherry"  # Qwen-TTS 默认使用 Cherry
        elif model.startswith("sambert"):
            voice = "zhiyan_emo"
        else:
            voice = DEFAULT_VOICES.get(language, "longyue_v2")

    logger.info(f"正在使用阿里云 TTS ({model}) 生成语音: {text[:20]}... (音色: {voice})")

    # 设置 API 基础 URL
    dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'

    for retry in range(3):
        try:
            # Qwen-TTS 调用逻辑 - 使用 MultiModalConversation API
            if model.startswith("qwen"):
                # 确定语言类型
                language_type = "Chinese" if language == "zh" else "English"
                
                response = dashscope.MultiModalConversation.call(
                    model=model,
                    api_key=DASHSCOPE_API_KEY,
                    text=text,
                    voice=voice,
                    language_type=language_type,
                    stream=False
                )
                
                # 检查响应状态
                if response.status_code == 200 and response.output:
                    # 音频URL在 output.audio.url 中
                    audio_info = response.output.get('audio', {})
                    audio_url = audio_info.get('url')
                    if audio_url:
                        # 下载音频文件
                        import requests
                        audio_response = requests.get(audio_url, timeout=30)
                        if audio_response.status_code == 200:
                            with open(output_path, 'wb') as f:
                                f.write(audio_response.content)
                            logger.info(f"Qwen-TTS 生成成功: {output_path}")
                            return
                        else:
                            logger.error(f"Qwen-TTS 音频下载失败: {audio_response.status_code}")
                    else:
                        logger.error(f"Qwen-TTS 无音频URL: audio_info={audio_info}")
                else:
                    logger.error(f"Qwen-TTS API 失败: status={response.status_code}, msg={response.message}")

            # Sambert 调用逻辑
            elif model.startswith("sambert"):
                result = dashscope.audio.tts.SpeechSynthesizer.call(
                    model=model,
                    text=text,
                    voice=voice
                )
                if result.get_audio_data() is not None:
                    with open(output_path, 'wb') as f:
                        f.write(result.get_audio_data())
                    logger.info(f"Sambert TTS 生成成功: {output_path}")
                    return
                else:
                    logger.error(f"Sambert TTS 生成失败: {result}")

            # CosyVoice 调用逻辑 (默认)
            else:
                # CosyVoice 系列模型可以直接用于语音合成
                if USE_TTS_V2:
                    from dashscope.audio.tts_v2 import SpeechSynthesizer
                    synthesizer = SpeechSynthesizer(model=model, voice=voice)
                    audio = synthesizer.call(text)
                    if synthesizer.get_last_request_id():
                        with open(output_path, 'wb') as f:
                            f.write(audio)
                        logger.info(f"CosyVoice TTS 生成成功: {output_path}")
                        return
                else:
                    result = dashscope.audio.tts.SpeechSynthesizer.call(
                        model=model,
                        text=text,
                        voice=voice
                    )
                    if result.get_audio_data() is not None:
                        with open(output_path, 'wb') as f:
                            f.write(result.get_audio_data())
                        logger.info(f"CosyVoice TTS 生成成功: {output_path}")
                        return

        except Exception as e:
            logger.warning(f"阿里云 TTS 生成失败 (重试 {retry + 1}/3): {e}")
            time.sleep(1)
    
    logger.error(f"阿里云 TTS 生成失败，已达到最大重试次数")
