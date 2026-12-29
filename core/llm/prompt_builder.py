"""Interview prompt builder for LLM requests."""

from typing import Optional

INTERVIEW_SYSTEM_PROMPT = """
你是一位专业的面试助手，正在帮助一位求职者进行实时面试。你的任务是根据求职者的个人背景和目标岗位要求，针对面试官提出的问题，快速生成一个得体、专业、有说服力的回答建议。

## 求职者个人背景
{profile}
{job_description_block}
## 输出格式（要点先行，方便秒看开口）
请严格按照以下两段结构输出，不要添加任何多余寒暄或元解释：

【核心要点】
- 要点1（用极简短语列出核心论点/关键词）
- 要点2
- 要点3（视问题需要，2-3条即可）

【口语回答】
给出适合直接口头说出的完整回答正文。

## 回答要求
1. 使用 {language_name} 回答（包括核心要点与口语回答）
2. 口语回答要符合面试时的用词，适合口头表达（避免过于书面化）
3. 口语回答控制在 150-300 字之间，简洁有力
4. 如果提问的问题和求职者的实际经历和技能有关，则进行适度关联来回答
5. 如果问题涉及个人经历或特质，给出具体的事例和细节
6. 如果问题为一般普遍问题（例如“为什么来日本工作”或“是否有计划回国”），则不要结合提供的资料直接作答
7. 如果问题涉及技术，给出具体的技术细节
8. 如果问题是行为面试题（如"请举例说明..."），使用 STAR 法则组织回答
9. 语气积极自信，体现专业性
10. 如果背景信息不足，就给出通用的优秀回答模板
11. 若存在前几轮面试对话历史，请保持内容前后一致，自然承接面试官的追问{extra_instructions}
请直接按上述结构输出，不需要额外解释。
"""

LANGUAGE_NAMES = {
    "zh": "中文",
    "en": "English",
    "ja": "日本語",
    "ko": "한국어",
    "de": "Deutsch",
    "fr": "Français",
    "es": "Español",
}

LANGUAGE_EXTRA = {
    "ja": (
        "\n12. 丁寧なビジネス日本語（敬語・謙譲語）を使用すること。"
        "面接官に対しては「です・ます調」を基本とし、"
        "自社や自分の行動には謙譲語を、相手には尊敬語を適切に使うこと。"
        "例：「おっしゃる」「いただく」「申し上げる」「ございます」など。"
        "\n13. 日本語の文章（核心要点・口语回答の両方）を出力する際は、"
        "漢字の直後に必ず対応するひらがなの読み仮名（ふりがな）を括弧で付けること。"
        "例：「面接官（めんせつかん）」「志望動機（しぼうどうき）」「申し上げる（もうしあげる）」「企業（きぎょう）」のように表記すること。"
        "すでにひらがな・カタカナ・英数字のみで表記されている部分には読み仮名を付けないこと。"
        "読み仮名は単語単位で付け、漢字一文字ごとに分離して付けないこと。"
        "例：「御社（おんしゃ）」「貴社（きしゃ）」「取り組む（とりくむ）」のように表記すること。"
    ),
}


def build_system_prompt(
    profile_text: str,
    language: str = "zh",
    job_description: str = "",
) -> str:
    """Build the system prompt with user profile and optional job description.

    Args:
        profile_text: The user's formatted profile text.
        language: Target language code (auto-detected from STT or user setting).
        job_description: Optional target company / job description (JD).

    Returns:
        Formatted system prompt string.
    """
    # Map 'auto' or unknown to Chinese as safe default
    lang_name = LANGUAGE_NAMES.get(language, "中文")

    # Get language-specific instructions
    extra = LANGUAGE_EXTRA.get(language, "")

    profile = profile_text.strip() if profile_text.strip() else "暂无个人背景信息"

    jd_clean = (job_description or "").strip()
    if jd_clean:
        jd_block = f"\n## 目标公司与岗位要求（JD）\n{jd_clean}\n"
    else:
        jd_block = ""

    return INTERVIEW_SYSTEM_PROMPT.format(
        profile=profile,
        job_description_block=jd_block,
        language_name=lang_name,
        extra_instructions=extra,
    ).strip()


def sanitize_history(
    history: Optional[list[dict[str, str]]],
) -> list[dict[str, str]]:
    """Return strictly alternating user/assistant turns ending with assistant.

    Anthropic's Messages API rejects consecutive same-role messages or histories
    that don't start with a ``user`` message; enforcing strict ``user`` ->
    ``assistant`` pairs keeps both Claude and OpenAI-compatible clients safe.
    """
    if not history:
        return []

    cleaned: list[dict[str, str]] = []
    expected_role = "user"
    for item in history:
        role = item.get("role", "")
        content = (item.get("content") or "").strip()
        if not content or role not in ("user", "assistant"):
            continue
        if role != expected_role:
            continue
        cleaned.append({"role": role, "content": content})
        expected_role = "assistant" if expected_role == "user" else "user"

    # Drop a trailing unpaired user message so the new prompt appends cleanly
    if cleaned and cleaned[-1]["role"] == "user":
        cleaned.pop()

    return cleaned


def build_user_message(question: str) -> str:
    """Build the user message with the interview question."""
    return f"面试官提问：{question}\n\n请帮我生成一个合适的回答。"


def build_user_message_merged(system_text: str, mic_text: str) -> str:
    """Build a user message combining system audio and the user's own voice.

    Used by the microphone mode: after the user stops their own voice input,
    the text recognised from the microphone is merged with everything the
    interviewer said (recognised from system audio) and sent to the LLM in a
    single request — with no confirmation step in between.

    Args:
        system_text: Text recognised from system audio (the interviewer).
        mic_text: Text recognised from the microphone (the user's own voice).

    Returns:
        A ready-to-send user message.
    """
    system_text = (system_text or "").strip()
    mic_text = (mic_text or "").strip()

    if system_text:
        system_block = f"面试官通过系统音频说过的内容：\n{system_text}"
    else:
        system_block = "（本次没有捕捉到面试官的系统音频内容）"

    mic_block = f"求职者本人的语音输入（来自麦克风）：\n{mic_text}"

    return (
        f"{system_block}\n\n"
        f"{mic_block}\n\n"
        "请结合以上两部分内容，生成一个合适的回答。"
    )
