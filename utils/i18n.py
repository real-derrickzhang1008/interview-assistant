"""Internationalized UI strings."""

STRINGS = {
    "zh": {
        "app_title": "面试助手",
        "file": "文件",
        "settings": "设置",
        "quit": "退出",
        "start": "开始监听",
        "stop": "停止监听",
        "mic_start": "🎤 我要发言",
        "mic_stop": "⏹ 结束发言",
        "profile": "个人情报",
        "basic_info": "基本信息",
        "name": "姓名",
        "desired_position": "期望职位",
        "skills": "技能标签",
        "work_experience": "工作经历",
        "project_experience": "项目经历",
        "education": "教育背景",
        "free_text": "自由文本",
        "save_profile": "保存",
        "load_profile": "加载",
        "question": "面试问题",
        "answer": "AI 回答建议",
        "listening": "监听中...",
        "paused": "已暂停",
        "recognizing": "识别中...",
        "generating": "生成回答中...",
        "status_stt": "语音识别",
        "status_llm": "大模型",
        "status_audio": "音频状态",
        "hotkey_hint": "快捷键: {} 手动触发",
        "settings_title": "设置",
        "about": "关于",
        "show_window": "显示主窗口",
        "auto_mode": "自动模式",
        "manual_mode": "手动模式",
        "stealth_on": "🛡️ 隐身开",
        "stealth_off": "👁 隐身关",
    },
    "en": {
        "app_title": "Interview Assistant",
        "file": "File",
        "settings": "Settings",
        "quit": "Quit",
        "start": "Start Listening",
        "stop": "Stop Listening",
        "mic_start": "🎤 My Voice",
        "mic_stop": "⏹ Finish",
        "profile": "Profile",
        "basic_info": "Basic Info",
        "name": "Name",
        "desired_position": "Desired Position",
        "skills": "Skills",
        "work_experience": "Work Experience",
        "project_experience": "Project Experience",
        "education": "Education",
        "free_text": "Free Text",
        "save_profile": "Save",
        "load_profile": "Load",
        "question": "Interview Question",
        "answer": "AI Answer Suggestion",
        "listening": "Listening...",
        "paused": "Paused",
        "recognizing": "Recognizing...",
        "generating": "Generating answer...",
        "status_stt": "STT",
        "status_llm": "LLM",
        "status_audio": "Audio",
        "hotkey_hint": "Hotkey: {} to trigger manually",
        "settings_title": "Settings",
        "about": "About",
        "show_window": "Show Window",
        "auto_mode": "Auto Mode",
        "manual_mode": "Manual Mode",
        "stealth_on": "🛡️ Stealth",
        "stealth_off": "👁 Visible",
    },
}

DEFAULT_LANGUAGE = "zh"


def get_strings(language: str) -> dict[str, str]:
    """Get UI strings for the given language, falling back to zh."""
    return STRINGS.get(language, STRINGS[DEFAULT_LANGUAGE])


def tr(key: str, language: str) -> str:
    """Translate a single key."""
    strings = get_strings(language)
    return strings.get(key, key)
