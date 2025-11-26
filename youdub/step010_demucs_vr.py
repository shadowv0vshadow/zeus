"""Demucs 音频分离模块

该模块提供基于 Demucs 的音频分离功能，用于分离人声和伴奏
"""

import os
import subprocess

# 设置 TORCH_HOME 环境变量，将模型保存到项目根目录的 models 文件夹
# 必须在导入 torch 之前设置
project_root = os.getcwd()
models_dir = os.path.join(project_root, "models")
os.environ["TORCH_HOME"] = models_dir
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

import time
from typing import Optional

import torch
from demucs.api import Separator
from loguru import logger

from .utils import save_wav

# 自动选择设备
AUTO_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 全局模型缓存
separator: Optional[Separator] = None


def init_demucs() -> None:
    """初始化 Demucs 模型"""
    global separator
    if separator is None:
        load_model()


def load_model(model_name: str = "htdemucs_ft", device: str = "auto", progress: bool = True, shifts: int = 5) -> None:
    """加载 Demucs 模型

    Args:
        model_name: 模型名称
        device: 设备选择，'auto'/'cuda'/'cpu'
        progress: 是否显示进度条
        shifts: Shifts 参数，增加可以提高质量但会更慢
    """
    global separator

    if separator is not None:
        logger.info("Demucs model already loaded")
        return

    logger.info(f"Loading Demucs model: {model_name}")
    t_start = time.time()

    # 选择设备
    if device == "auto":
        device_obj = AUTO_DEVICE
    else:
        device_obj = torch.device(device)

    separator = Separator(model_name, device=device_obj, progress=progress, shifts=shifts)

    t_end = time.time()
    logger.info(f"Demucs model loaded in {t_end - t_start:.2f} seconds")


def separate_audio(
    folder: str, model_name: str = "htdemucs_ft", device: str = "auto", progress: bool = True, shifts: int = 5
) -> None:
    """分离音频中的人声和伴奏

    Args:
        folder: 音频文件所在文件夹
        model_name: Demucs 模型名称
        device: 设备选择
        progress: 是否显示进度条
        shifts: Shifts 参数
    """
    global separator

    audio_path = os.path.join(folder, "audio.wav")
    if not os.path.exists(audio_path):
        logger.warning(f"Audio file not found: {audio_path}")
        return

    vocal_output_path = os.path.join(folder, "audio_vocals.wav")
    instruments_output_path = os.path.join(folder, "audio_instruments.wav")

    # 检查是否已经分离
    if os.path.exists(vocal_output_path) and os.path.exists(instruments_output_path):
        logger.info(f"Audio already separated in {folder}")
        # 即使已经分离，也尝试根据字幕进行优化（支持二次运行优化）
        try:
            refine_vocals_with_transcript(folder, vocal_output_path, instruments_output_path)
        except Exception as e:
            logger.warning(f"Failed to refine vocals with transcript: {e}")
        return

    logger.info(f"Separating audio from {folder}")

    # 加载模型
    load_model(model_name, device, progress, shifts)

    # 分离音频
    t_start = time.time()
    try:
        origin, separated = separator.separate_audio_file(audio_path)
    except Exception as e:
        logger.error(f"Error separating audio from {folder}: {e}")
        raise Exception(f"Failed to separate audio: {e}")

    t_end = time.time()
    logger.info(f"Audio separated in {t_end - t_start:.2f} seconds")

    # 提取人声
    vocals = separated["vocals"].numpy().T

    # 合并所有非人声轨道作为伴奏
    instruments = None
    for key, value in separated.items():
        if key == "vocals":
            continue
        if instruments is None:
            instruments = value
        else:
            instruments += value

    instruments = instruments.numpy().T

    # 保存分离后的音频
    save_wav(vocals, vocal_output_path, sample_rate=44100)
    logger.info(f"Vocals saved to {vocal_output_path}")

    save_wav(instruments, instruments_output_path, sample_rate=44100)
    logger.info(f"Instruments saved to {instruments_output_path}")
    
    # 1. 尝试使用声像宽度（Stereo Width）进行盲源分离优化
    # 原理：解说通常是单声道（居中）的，而背景歌声/音乐通常是立体声（宽声场）的
    try:
        refine_vocals_by_stereo_width(vocal_output_path, instruments_output_path)
    except Exception as e:
        logger.warning(f"Failed to refine vocals by stereo width: {e}")

    # 2. 如果有字幕文件，进行二次精确优化
    try:
        refine_vocals_with_transcript(folder, vocal_output_path, instruments_output_path)
    except Exception as e:
        logger.warning(f"Failed to refine vocals with transcript: {e}")


def refine_vocals_by_stereo_width(vocal_path: str, inst_path: str, threshold: float = 0.15):
    """基于声像宽度优化人声分离（无需字幕）
    
    原理：
    纪录片中的解说通常是 Center-panned (Mid 能量大，Side 能量小)
    而背景音乐或歌声通常是 Wide Stereo (Side 能量较大)
    通过检测 Side/Mid 比率，可以将宽声场的人声（歌声）移回伴奏
    """
    import numpy as np
    import librosa
    import soundfile as sf
    
    logger.info("Refining vocals based on stereo width (Center-channel extraction)...")
    
    # 加载音频
    y_vocal, sr = librosa.load(vocal_path, sr=44100, mono=False)
    y_inst, _ = librosa.load(inst_path, sr=44100, mono=False)
    
    # 必须是立体声才能处理
    if y_vocal.ndim < 2 or y_vocal.shape[0] < 2:
        logger.info("Audio is mono, skipping stereo width refinement.")
        return

    # 确保长度一致
    min_len = min(y_vocal.shape[1], y_inst.shape[1])
    y_vocal = y_vocal[:, :min_len]
    y_inst = y_inst[:, :min_len]
    
    # 计算 Mid 和 Side 分量
    # Mid = (L + R) / 2
    # Side = (L - R) / 2
    mid = (y_vocal[0] + y_vocal[1]) / 2
    side = (y_vocal[0] - y_vocal[1]) / 2
    
    # 计算短时能量
    frame_length = 2048
    hop_length = 512
    
    # 计算能量包络
    rms_mid = librosa.feature.rms(y=mid, frame_length=frame_length, hop_length=hop_length)[0]
    rms_side = librosa.feature.rms(y=side, frame_length=frame_length, hop_length=hop_length)[0]
    
    # 计算 Side/Mid 比率 (加一个小值防止除以零)
    ratio = rms_side / (rms_mid + 1e-6)
    
    # 创建掩码：如果 ratio 小于阈值，认为是解说（保留）；否则认为是歌声（移走）
    # 阈值 0.15 意味着 Side 能量是 Mid 的 15% 以下，非常居中
    mask_frames = (ratio < threshold).astype(np.float32)
    
    # 平滑掩码 (中值滤波去除噪点)
    from scipy.signal import medfilt
    mask_frames = medfilt(mask_frames, kernel_size=5)
    
    # 将帧级掩码插值回样本级
    mask = np.interp(
        np.arange(min_len),
        np.arange(len(mask_frames)) * hop_length,
        mask_frames
    )
    
    # 再次平滑边缘
    window_size = int(0.1 * sr)
    if window_size > 0:
        mask = np.convolve(mask, np.hanning(window_size) / np.sum(np.hanning(window_size)), mode='same')
        
    mask_stereo = np.vstack([mask, mask])
    
    # 重新分配
    # 移走的歌声 = 原人声 * (1 - mask)
    vocals_to_move = y_vocal * (1 - mask_stereo)
    
    y_inst_new = y_inst + vocals_to_move
    y_vocal_new = y_vocal * mask_stereo
    
    # 保存
    sf.write(inst_path, y_inst_new.T, sr, subtype='PCM_16')
    sf.write(vocal_path, y_vocal_new.T, sr, subtype='PCM_16')
    
    logger.info("Stereo width refinement completed.")


def refine_vocals_with_transcript(folder: str, vocal_path: str, inst_path: str):
    """使用字幕文件优化人声分离
    
    原理：
    1. 读取 translation.json 或 transcript.json
    2. 确定哪些时间段是"人声解说"（Speech）
    3. 将"非人声解说"时间段的 Vocals（可能是歌声）移动到 Instruments 轨道
    4. 这样可以保留背景歌声，同时只替换解说人声
    """
    import json
    import numpy as np
    import librosa
    import soundfile as sf
    
    # 寻找字幕文件
    trans_file = os.path.join(folder, "translation.json")
    if not os.path.exists(trans_file):
        trans_file = os.path.join(folder, "transcript.json")
        if not os.path.exists(trans_file):
            logger.info("No translation/transcript file found, skipping vocal refinement.")
            return

    logger.info(f"Refining vocals using {os.path.basename(trans_file)}...")
    
    # 读取字幕
    with open(trans_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    if not data:
        return

    # 读取音频
    # librosa 加载会自动重采样，我们希望保持 44100
    y_vocal, sr = librosa.load(vocal_path, sr=44100, mono=False)
    y_inst, _ = librosa.load(inst_path, sr=44100, mono=False)
    
    # 确保是立体声 (2, N)
    if y_vocal.ndim == 1:
        y_vocal = np.vstack([y_vocal, y_vocal])
    if y_inst.ndim == 1:
        y_inst = np.vstack([y_inst, y_inst])
        
    # 确保长度一致
    min_len = min(y_vocal.shape[1], y_inst.shape[1])
    y_vocal = y_vocal[:, :min_len]
    y_inst = y_inst[:, :min_len]
    
    # 创建人声掩码 (1 = 保留人声, 0 = 移至伴奏)
    mask = np.zeros(min_len, dtype=np.float32)
    
    # 填充掩码
    # 添加一点缓冲时间 (padding)，避免切断首尾呼吸声
    padding = 0.1 # 秒
    
    for item in data:
        start = max(0, item["start"] - padding)
        end = min(min_len / sr, item["end"] + padding)
        
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        
        mask[start_sample:end_sample] = 1.0
        
    # 应用平滑处理，避免突变爆音
    # 使用汉宁窗进行平滑
    window_size = int(0.1 * sr) # 100ms 平滑
    if window_size > 0:
        mask = np.convolve(mask, np.hanning(window_size) / np.sum(np.hanning(window_size)), mode='same')
    
    # 扩展掩码维度以匹配立体声
    mask_stereo = np.vstack([mask, mask])
    
    # 重新分配音频
    # 新伴奏 = 原伴奏 + (人声 * (1 - 掩码))  <- 把非解说部分的人声加回伴奏
    # 新人声 = 人声 * 掩码                 <- 只保留解说部分的人声
    
    y_inst_new = y_inst + y_vocal * (1 - mask_stereo)
    y_vocal_new = y_vocal * mask_stereo
    
    # 保存文件
    sf.write(inst_path, y_inst_new.T, sr, subtype='PCM_16')
    sf.write(vocal_path, y_vocal_new.T, sr, subtype='PCM_16')
    
    logger.info("Vocal refinement completed: Singing/Background vocals moved to instruments.")


def extract_audio_from_video(folder: str) -> bool:
    """从视频中提取音频

    Args:
        folder: 视频文件所在文件夹

    Returns:
        是否提取成功
    """
    video_path = os.path.join(folder, "download.mp4")
    if not os.path.exists(video_path):
        logger.warning(f"Video file not found: {video_path}")
        return False

    audio_path = os.path.join(folder, "audio.wav")
    if os.path.exists(audio_path):
        logger.info(f"Audio already extracted in {folder}")
        return True

    logger.info(f"Extracting audio from {folder}")

    # 1. 检查是否有音频流
    try:
        check_cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            video_path
        ]
        result = subprocess.run(check_cmd, capture_output=True, text=True, check=True)
        if not result.stdout.strip():
            logger.warning(f"No audio stream found in {video_path}")
            return False
    except Exception as e:
        logger.warning(f"Failed to check audio stream: {e}")
        # 继续尝试提取，以防 ffprobe 失败但 ffmpeg 能工作

    # 2. 使用 subprocess 调用 ffmpeg 提取音频
    # 使用列表形式传参，避免 shell 转义问题
    cmd = [
        "ffmpeg",
        "-y", # 覆盖输出
        "-loglevel", "error",
        "-i", video_path,
        "-vn", # 禁用视频
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        audio_path
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True)
        time.sleep(1)
        logger.info(f"Audio extracted to {audio_path}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to extract audio from {video_path}: {e}")
        # 尝试打印 stderr
        if e.stderr:
            logger.error(f"FFmpeg stderr: {e.stderr.decode('utf-8', errors='ignore')}")
        return False


def separate_all_audio_under_folder(
    root_folder: str, model_name: str = "htdemucs_ft", device: str = "auto", progress: bool = True, shifts: int = 5
) -> str:
    """分离指定文件夹下所有视频的音频

    Args:
        root_folder: 根文件夹路径
        model_name: Demucs 模型名称
        device: 设备选择
        progress: 是否显示进度条
        shifts: Shifts 参数

    Returns:
        处理结果描述
    """
    logger.info(f"Starting audio separation for all files under: {root_folder}")
    processed_count = 0

    for subdir, dirs, files in os.walk(root_folder):
        if "download.mp4" not in files:
            continue

        # 提取音频
        if "audio.wav" not in files:
            if not extract_audio_from_video(subdir):
                continue

        # 分离音频
        if "audio_vocals.wav" not in files:
            try:
                separate_audio(subdir, model_name, device, progress, shifts)
                processed_count += 1
            except Exception as e:
                logger.error(f"Failed to separate audio in {subdir}: {e}")

    result_msg = f"Separated {processed_count} audio files under {root_folder}"
    logger.info(result_msg)
    return result_msg


if __name__ == "__main__":
    folder = r"videos"
    separate_all_audio_under_folder(folder, shifts=0)
