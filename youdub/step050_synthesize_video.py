# -*- coding: utf-8 -*-
"""视频合成模块

该模块提供视频合成功能，包括：
- 生成字幕文件（SRT格式）
- 合成视频、音频和字幕
- 视频处理和格式转换
- 动态调整视频速度以匹配音频长度
- 动态调整背景音乐速度以匹配视频
"""

import json
import os
import subprocess
import time
import shutil
from typing import List, Dict, Any, Tuple

from loguru import logger


def split_text(input_data: List[Dict[str, Any]], punctuations: List[str] = None) -> List[Dict[str, Any]]:
    """将翻译文本按标点符号分割成短句"""
    if punctuations is None:
        punctuations = ["，", "；", "：", "。", "？", "！", "\n", '"']

    def is_punctuation(char: str) -> bool:
        return char in punctuations

    output_data = []

    for item in input_data:
        start = item["start"]
        text = item["translation"]
        speaker = item.get("speaker", "SPEAKER_00")
        original_text = item["text"]
        sentence_start = 0

        if len(text) == 0:
            continue

        duration_per_char = (item["end"] - item["start"]) / len(text)

        for i, char in enumerate(text):
            is_last_char = i == len(text) - 1
            is_too_short = i - sentence_start < 5
            next_is_punct = i < len(text) - 1 and is_punctuation(text[i + 1])

            if not is_punctuation(char) and not is_last_char:
                continue

            if is_too_short and not is_last_char:
                continue

            if next_is_punct:
                continue

            sentence = text[sentence_start : i + 1]
            sentence_end = start + duration_per_char * len(sentence)

            output_data.append(
                {
                    "start": round(start, 3),
                    "end": round(sentence_end, 3),
                    "text": original_text,
                    "translation": sentence,
                    "speaker": speaker,
                }
            )

            start = sentence_end
            sentence_start = i + 1

    return output_data


def format_timestamp(seconds: float) -> str:
    """将秒数转换为 SRT 时间格式"""
    millisec = int((seconds - int(seconds)) * 1000)
    hours, remaining_seconds = divmod(int(seconds), 3600)
    minutes, secs = divmod(remaining_seconds, 60)
    return f"{hours:02}:{minutes:02}:{secs:02},{millisec:03}"


def generate_srt(
    translation: List[Dict[str, Any]], srt_path: str, speed_up: float = 1.0, max_line_char: int = 30
) -> None:
    """生成 SRT 字幕文件"""
    translation = split_text(translation)

    with open(srt_path, "w", encoding="utf-8") as f:
        for i, item in enumerate(translation):
            start = format_timestamp(item["start"] / speed_up)
            end = format_timestamp(item["end"] / speed_up)
            text = item["translation"]

            punctuation_chars = "。.！!？?，,；;：:、\"'\"'\"'"
            text = text.rstrip(punctuation_chars)

            if not text.strip():
                continue

            num_lines = len(text) // (max_line_char + 1) + 1
            chars_per_line = min(round(len(text) / num_lines), max_line_char)

            text_lines = [text[j * chars_per_line : (j + 1) * chars_per_line] for j in range(num_lines)]
            text_lines = [line.rstrip(punctuation_chars) for line in text_lines]
            text_lines = [line for line in text_lines if line.strip()]
            formatted_text = "\n".join(text_lines)
            
            if not formatted_text.strip():
                continue

            f.write(f"{i + 1}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{formatted_text}\n\n")


def get_aspect_ratio(video_path: str) -> float:
    """获取视频的宽高比"""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        video_path,
    ]

    result = subprocess.run(command, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)

    if not data.get("streams"):
        raise ValueError(f"No video stream found in {video_path}")

    dimensions = data["streams"][0]
    width = dimensions["width"]
    height = dimensions["height"]

    if height == 0:
        raise ValueError(f"Invalid video dimensions: {width}x{height}")

    return width / height


def convert_resolution(aspect_ratio: float, resolution: str = "1080p") -> Tuple[int, int]:
    """根据宽高比和目标分辨率计算视频尺寸"""
    target_pixels = int(resolution[:-1])

    if aspect_ratio < 1:
        width = target_pixels
        height = int(width / aspect_ratio)
    else:
        height = target_pixels
        width = int(height * aspect_ratio)

    width = width - width % 2
    height = height - height % 2

    return width, height


def synthesize_video(
    folder: str, subtitles: bool = True, speed_up: float = 1.0, fps: int = 30, resolution: str = "1080p"
) -> None:
    """合成最终视频，支持动态调整视频速度以匹配音频"""
    output_video = os.path.join(folder, "video.mp4")

    if os.path.exists(output_video):
        logger.info(f"Video already synthesized in {folder}")
        return

    translation_path = os.path.join(folder, "translation.json")
    # 注意：我们现在使用 audio_tts.wav (纯TTS) 而不是 audio_combined.wav
    # 因为我们要在 step050 中重新处理背景音乐
    input_audio_tts = os.path.join(folder, "audio_tts.wav")
    input_video = os.path.join(folder, "download.mp4")
    
    # 背景音乐源文件
    input_audio_instruments = os.path.join(folder, "audio_instruments.wav")
    input_audio_vocals = os.path.join(folder, "audio_vocals.wav")

    if not os.path.exists(translation_path):
        logger.warning(f"Translation file not found: {translation_path}")
        return

    if not os.path.exists(input_audio_tts):
        logger.warning(f"TTS Audio file not found: {input_audio_tts}")
        # 如果没有 audio_tts.wav，尝试回退到 audio_combined.wav
        if os.path.exists(os.path.join(folder, "audio_combined.wav")):
            logger.warning("Using audio_combined.wav as fallback")
            input_audio_tts = os.path.join(folder, "audio_combined.wav")
        else:
            return

    if not os.path.exists(input_video):
        logger.warning(f"Video file not found: {input_video}")
        return

    logger.info(f"Synthesizing video in {folder}")

    with open(translation_path, "r", encoding="utf-8") as f:
        translation = json.load(f)

    # 生成字幕文件
    srt_path = os.path.join(folder, "subtitles.srt")
    generate_srt(translation, srt_path, speed_up)
    srt_path = srt_path.replace("\\", "/")

    # 计算视频尺寸
    aspect_ratio = get_aspect_ratio(input_video)
    width, height = convert_resolution(aspect_ratio, resolution)
    resolution_str = f"{width}x{height}"
    font_size = int(width / 128)
    outline = int(round(font_size / 8))

    # 创建临时文件夹存放视频片段
    temp_dir = os.path.join(folder, "temp_segments")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)
    
    # 准备背景音乐源
    # 如果用户需要 vocals 和 instruments，我们先混合它们作为源
    bgm_source = os.path.join(temp_dir, "bgm_source.wav")
    has_bgm = False
    
    try:
        inputs = []
        if os.path.exists(input_audio_instruments):
            inputs.append(input_audio_instruments)
        if os.path.exists(input_audio_vocals):
            inputs.append(input_audio_vocals)
            
        if inputs:
            # 混合所有背景音轨
            cmd = ["ffmpeg", "-y"]
            for inp in inputs:
                cmd.extend(["-i", inp])
            
            filter_complex = ""
            for i in range(len(inputs)):
                filter_complex += f"[{i}:a]"
            filter_complex += f"amix=inputs={len(inputs)}:duration=longest[a]"
            
            cmd.extend(["-filter_complex", filter_complex, "-map", "[a]", bgm_source])
            subprocess.run(cmd, check=True, capture_output=True)
            has_bgm = True
        else:
            logger.warning("No background audio found (instruments/vocals)")
    except Exception as e:
        logger.error(f"Failed to prepare background audio: {e}")
        has_bgm = False

    segment_files = []
    bgm_segment_files = []
    
    # 视频处理游标
    video_cursor = 0.0
    timeline_cursor = 0.0
    
    # 遍历每个片段
    for i, item in enumerate(translation):
        # 获取时间信息
        new_start = item["start"]
        new_end = item["end"]
        
        # 确保 original_start/end 存在
        if "original_start" not in item:
            item["original_start"] = item["start"]
        if "original_end" not in item:
            item["original_end"] = item["end"]
            
        original_end = item["original_end"]
        
        # 1. 处理空隙 (Gap)
        # 如果当前时间轴位置小于片段开始时间，说明有空隙（静音/背景视频）
        gap = new_start - timeline_cursor
        if gap > 0.05: # 忽略过小的间隙
            # 填充空隙：使用当前视频游标后的视频，保持原速 (speed=1.0)
            gap_filename = os.path.join(temp_dir, f"gap_{i:04d}.mp4")
            
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(video_cursor),
                "-t", str(gap),
                "-i", input_video,
                "-filter:v", f"scale={width}:{height},setsar=1", # 原速，不需要setpts
                "-r", str(fps),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "ultrafast",
                "-an",
                gap_filename
            ]
            
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                segment_files.append(gap_filename)
                
                # 处理对应的背景音乐空隙
                if has_bgm:
                    gap_bgm_filename = os.path.join(temp_dir, f"gap_bgm_{i:04d}.wav")
                    subprocess.run([
                        "ffmpeg", "-y",
                        "-ss", str(video_cursor),
                        "-t", str(gap),
                        "-i", bgm_source,
                        "-c:a", "pcm_s16le", # 使用 PCM 避免编码损耗
                        gap_bgm_filename
                    ], check=True, capture_output=True)
                    bgm_segment_files.append(gap_bgm_filename)
                    
            except subprocess.CalledProcessError as e:
                logger.error(f"Failed to create gap segment {i}: {e}")
            
            # 更新游标
            video_cursor += gap
            timeline_cursor += gap

        # 2. 处理当前片段
        # 我们希望视频播放到 original_end
        video_segment_len = original_end - video_cursor
        target_duration = new_end - new_start
        
        if video_segment_len <= 0:
            # 异常情况：视频游标已经超过了当前片段的原始结束时间
            logger.warning(f"Segment {i} video length <= 0, generating black screen")
            segment_filename = os.path.join(temp_dir, f"seg_{i:04d}_black.mp4")
            subprocess.run([
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:d={target_duration}",
                "-r", str(fps),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                segment_filename
            ], check=True, capture_output=True)
            segment_files.append(segment_filename)
            
            # 音频也生成静音
            if has_bgm:
                bgm_filename = os.path.join(temp_dir, f"seg_bgm_{i:04d}_silence.wav")
                subprocess.run([
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo",
                    "-t", str(target_duration),
                    bgm_filename
                ], check=True, capture_output=True)
                bgm_segment_files.append(bgm_filename)
                
            timeline_cursor = new_end
            video_cursor = max(video_cursor, original_end)
            continue

        # 计算速度因子
        # setpts = (target_duration / video_segment_len) * PTS
        speed_factor = target_duration / video_segment_len
        
        # 音频速度因子 (atempo)
        # atempo = video_segment_len / target_duration (注意：atempo参数定义与setpts相反，>1是加速)
        # 但是 ffmpeg atempo 滤镜范围是 0.5 - 2.0
        # 如果超出范围需要级联
        audio_speed = video_segment_len / target_duration
        
        segment_filename = os.path.join(temp_dir, f"seg_{i:04d}.mp4")
        
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(video_cursor),
            "-t", str(video_segment_len),
            "-i", input_video,
            "-filter:v", f"setpts={speed_factor}*PTS,scale={width}:{height},setsar=1",
            "-r", str(fps),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            "-an",
            segment_filename
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            segment_files.append(segment_filename)
            
            # 处理背景音乐片段
            if has_bgm:
                bgm_filename = os.path.join(temp_dir, f"seg_bgm_{i:04d}.wav")
                
                # 构建 atempo 滤镜链
                atempo_filter = ""
                curr_speed = audio_speed
                while curr_speed > 2.0:
                    atempo_filter += "atempo=2.0,"
                    curr_speed /= 2.0
                while curr_speed < 0.5:
                    atempo_filter += "atempo=0.5,"
                    curr_speed /= 0.5
                atempo_filter += f"atempo={curr_speed}"
                
                subprocess.run([
                    "ffmpeg", "-y",
                    "-ss", str(video_cursor),
                    "-t", str(video_segment_len),
                    "-i", bgm_source,
                    "-filter:a", atempo_filter,
                    bgm_filename
                ], check=True, capture_output=True)
                bgm_segment_files.append(bgm_filename)
                
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to process segment {i}: {e}")
            # 失败回退
            subprocess.run([
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:d={target_duration}",
                "-r", str(fps),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                segment_filename
            ], check=True, capture_output=True)
            segment_files.append(segment_filename)
            
            if has_bgm:
                bgm_filename = os.path.join(temp_dir, f"seg_bgm_{i:04d}_silence.wav")
                subprocess.run([
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo",
                    "-t", str(target_duration),
                    bgm_filename
                ], check=True, capture_output=True)
                bgm_segment_files.append(bgm_filename)

        # 更新游标
        video_cursor = original_end
        timeline_cursor = new_end

    # 创建视频文件列表
    list_file = os.path.join(temp_dir, "list.txt")
    with open(list_file, "w", encoding="utf-8") as f:
        for seg in segment_files:
            abs_path = os.path.abspath(seg)
            seg_path = abs_path.replace("\\", "/")
            f.write(f"file '{seg_path}'\n")

    # 拼接视频
    concat_video = os.path.join(temp_dir, "concat.mp4")
    try:
        subprocess.run([
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", list_file,
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            concat_video
        ], check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to concatenate video segments: {e}")
        if e.stderr:
            logger.error(f"FFmpeg stderr: {e.stderr[-500:]}")
        return

    # 拼接背景音乐
    final_bgm = os.path.join(temp_dir, "final_bgm.wav")
    if has_bgm and bgm_segment_files:
        bgm_list_file = os.path.join(temp_dir, "bgm_list.txt")
        with open(bgm_list_file, "w", encoding="utf-8") as f:
            for seg in bgm_segment_files:
                abs_path = os.path.abspath(seg)
                seg_path = abs_path.replace("\\", "/")
                f.write(f"file '{seg_path}'\n")
        
        try:
            subprocess.run([
                "ffmpeg", "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", bgm_list_file,
                "-c:a", "pcm_s16le", # 保持高质量
                final_bgm
            ], check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to concatenate bgm segments: {e}")
            has_bgm = False
    else:
        has_bgm = False

    # 最终合成：合并视频、TTS音频、背景音乐和字幕
    # 混合 TTS 和 背景音乐
    final_audio = os.path.join(temp_dir, "final_audio.wav")
    
    if has_bgm:
        # 混合 TTS 和 BGM
        # 假设 TTS 音量 1.0, BGM 音量 0.3 (通常背景音要小一点)
        # 但用户说要"考虑进去"，可能是指保留原声？
        # 我们使用 amix，并稍微降低 BGM 音量以突出 TTS
        # 或者使用 sidechain 压缩？简单起见先直接混合
        try:
            subprocess.run([
                "ffmpeg", "-y",
                "-i", input_audio_tts,
                "-i", final_bgm,
                "-filter_complex", "[0:a]volume=1.0[a1];[1:a]volume=0.4[a2];[a1][a2]amix=inputs=2:duration=longest[a]",
                "-map", "[a]",
                final_audio
            ], check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to mix audio: {e}")
            final_audio = input_audio_tts # 回退
    else:
        final_audio = input_audio_tts

    if subtitles:
        subtitle_filter = (
            f"subtitles={srt_path}:"
            f"force_style='FontName=Songti SC,"
            f"FontSize={font_size},"
            f"PrimaryColour=&HFFFFFF,"
            f"OutlineColour=&H000000,"
            f"Outline={outline},"
            f"WrapStyle=2'"
        )
        filter_complex = f"[0:v]{subtitle_filter}[v]"
        
        ffmpeg_command = [
            "ffmpeg", "-y",
            "-i", concat_video,
            "-i", final_audio,
            "-filter_complex", filter_complex,
            "-map", "[v]",
            "-map", "1:a",
            "-c:v", "libx264",
            "-c:a", "aac",
            "-shortest", 
            output_video
        ]
    else:
        ffmpeg_command = [
            "ffmpeg", "-y",
            "-i", concat_video,
            "-i", final_audio,
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            output_video
        ]

    logger.info(f'Running final FFmpeg command...')
    try:
        result = subprocess.run(ffmpeg_command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"Final FFmpeg failed: {e.stderr}")
        raise

    # 清理临时文件
    shutil.rmtree(temp_dir)
    
    time.sleep(1)
    logger.info(f"Video synthesized successfully: {output_video}")


def synthesize_all_video_under_folder(
    folder: str, subtitles: bool = True, speed_up: float = 1.0, fps: int = 30, resolution: str = "1080p"
) -> str:
    """合成指定文件夹下的所有视频"""
    logger.info(f"Starting video synthesis for all videos under: {folder}")
    synthesized_count = 0

    for root, dirs, files in os.walk(folder):
        if "download.mp4" in files and "video.mp4" not in files:
            try:
                synthesize_video(root, subtitles=subtitles, speed_up=speed_up, fps=fps, resolution=resolution)
                synthesized_count += 1
            except Exception as e:
                logger.error(f"Error synthesizing video in {root}: {e}")
                import traceback
                logger.error(traceback.format_exc())

    result_msg = f"Synthesized {synthesized_count} videos under {folder}"
    logger.info(result_msg)
    return result_msg


if __name__ == "__main__":
    folder = r"videos\3Blue1Brown\20231207 Im still astounded this is true"
    synthesize_all_video_under_folder(folder, subtitles=True)
