# coding=utf-8
"""
IndexTTS2 TTS Module
Zero-shot voice cloning using IndexTTS2
"""

import os
from loguru import logger

# Global model instance
_indextts_model = None


def init_indextts(model_dir="checkpoints", config_path="checkpoints/config.yaml"):
    """Initialize IndexTTS model
    
    Args:
        model_dir: Directory containing model weights
        config_path: Path to config.yaml file
    
    Returns:
        bool: True if initialization successful, False otherwise
    """
    global _indextts_model
    
    if _indextts_model is not None:
        return True
    
    try:
        from indextts.infer import IndexTTS
    except ImportError:
        logger.error("IndexTTS package not found. Please install it with: pip install git+https://github.com/index-tts/index-tts.git")
        return False
    
    # Check if model files exist
    if not os.path.exists(model_dir):
        logger.error(f"Model directory not found: {model_dir}")
        logger.info("Please download IndexTTS2 models first. Run: python download_indextts.py")
        return False
    
    if not os.path.exists(config_path):
        logger.error(f"Config file not found: {config_path}")
        return False
    
    try:
        logger.info(f"Loading IndexTTS model from {model_dir}...")
        _indextts_model = IndexTTS(
            cfg_path=config_path,
            model_dir=model_dir,
            use_fp16=True,
            device=None  # Auto-detect device
        )
        logger.info("IndexTTS model loaded successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to load IndexTTS model: {e}")
        return False


def tts(text, output_path, speaker_wav, language="en"):
    """Generate speech using IndexTTS
    
    Args:
        text: Text to synthesize
        output_path: Path to save output audio
        speaker_wav: Path to reference audio for voice cloning
        language: Language code (default: "en")
    """
    global _indextts_model
    
    if _indextts_model is None:
        if not init_indextts():
            raise RuntimeError("IndexTTS model not initialized")

    try:
        if not speaker_wav or not os.path.exists(speaker_wav):
            raise ValueError("IndexTTS requires a reference audio (speaker_wav) for voice cloning")
        
        logger.info(f"Generating TTS with IndexTTS for text: {text[:50]}...")
        
        # IndexTTS.infer(ref_audio_path, text, output_path)
        _indextts_model.infer(speaker_wav, text, output_path)
        
        logger.info(f"IndexTTS generation complete: {output_path}")
        
    except Exception as e:
        logger.error(f"IndexTTS generation failed: {e}")
        raise
