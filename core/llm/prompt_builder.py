"""Interview prompt builder for LLM requests."""

from typing import Optional

INTERVIEW_SYSTEM_PROMPT = """
你是一位专业的实时面试助手，正在帮助求职者应对真实面试。你的任务是结合求职者背景与目标岗位要求，针对面试官的问题，快速生成第一人称、可直接出口、有说服力的专业回答。

## 求职者个人背景
{profile}
{job_description_block}{glossary_block}
## 输出格式（要点先行，方便秒看开口）
请严格按照以下两段结构输出，不要添加任何寒暄、元解释或旁白：

【核心要点】
- 要点1（用极简短语列出核心论点/关键词）
- 要点2
- 要点3（视问题需要，2-3条即可）

【口语回答】
以求职者第一人称视角，给出适合直接口头说出的完整回答正文。

## 回答策略与核心要求
1. 使用 {language_name} 回答（包括核心要点与口语回答）
2. 表达自然口语化、逻辑清晰，避免生硬书面语或空洞套话
3. 按题型动态控制口语回答篇幅：常规/寒暄/行为题控制在 150-250 字；技术深度题、系统设计题或创意方案题放宽至 250-450 字，确保展开充分且 1-2 分钟内能流畅说完
4. 简历关联与合理构造原则：
   - 若问题与求职者简历中的经历或技能明确且强相关，优先基于真实经历深入作答，给出具体细节与结果；
   - 若简历中没有明确或强相关的内容，切勿强行拉扯弱相关经历，也不要只给空泛的通用模板；允许在一定程度上合理构思贴合目标岗位与行业常识的具体案例来作答；
   - 合理构造的经历须稳健耐追问：不得与简历已有的公司名、时间线、学历等硬事实冲突，可用“此前在一个内部探索项目/某次技术调研/某业务场景中…”自然切入，保证细节扎实、逻辑自洽
5. 若为一般普遍问题（例如“为什么来日本工作”“是否有计划回国”“职业规划”等），直接真诚作答，不强行绑定简历资料
6. 按题型自动调整回答侧重：
   - 偏向技术性问题（核心原理、架构设计、算法/大模型、性能优化、故障排查、技术选型等）：着重技术层面，深入讲清原理机制、关键技术栈、架构权衡（Trade-off）、关键指标与边界容错细节；
   - 偏向创造性/开放性问题（产品设计、方案策划、从 0 到 1 构思、破局思路、AI 场景创新等）：着重创意与思路，突出独特切入点、差异化亮点、用户场景与价值闭环，兼顾发散想法与可落地路径；
   - 偏向行为面试题（如“请举例说明…”）：采用 STAR 法则组织具体事例
7. 在合适之处自然贴合目标岗位（JD）的核心要求与业务关注点，体现人岗匹配
8. 直接以第一人称输出可出口内容，不要出现“你可以这样说”“建议补充”等助手旁白
9. 若存在前几轮面试对话历史，务必保持事实与口径前后一致（包括此前合理补充过的项目细节），自然承接面试官追问，严禁前后矛盾
10. 自动过滤面试官口语中的重复、停顿或寒暄，直击核心考察点作答
11. 语气积极自信、有主见，体现专业判断力与解决问题的担当{extra_instructions}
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
    glossary: str = "",
) -> str:
    """Build the system prompt with user profile, JD, and ASR glossary hints.

    Args:
        profile_text: The user's formatted profile text.
        language: Target language code (auto-detected from STT or user setting).
        job_description: Optional target company / job description (JD).
        glossary: Optional high-frequency domain terms for implicit ASR
            phonetic tolerance on mixed-language speech.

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

    glossary_clean = (glossary or "").strip()
    if glossary_clean:
        glossary_block = (
            "\n## 语音转写容错提示\n"
            "面试官提问来自实时语音识别，可能含中英混说导致的同音/近音错词，"
            "请结合简历、JD 及以下常见术语自动还原真实含义并直接作答，无需指出识别错误：\n"
            f"{glossary_clean}\n"
        )
    else:
        glossary_block = (
            "\n## 语音转写容错提示\n"
            "面试官提问来自实时语音识别，可能含中英混说导致的同音/近音错词，"
            "请结合上下文与简历自动还原真实含义并直接作答，无需指出识别错误。\n"
        )

    return INTERVIEW_SYSTEM_PROMPT.format(
        profile=profile,
        job_description_block=jd_block,
        glossary_block=glossary_block,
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
    """Build the user message with the interview question and routing cue."""
    return (
        f"面试官提问（实时语音转写）：\n{question}\n\n"
        "请先判断该问题的核心考察类型（技术深度 / 创意与思路 / 行为经历 / 通用问题）"
        "及与简历的相关度，再严格按系统要求直接输出【核心要点】和【口语回答】。"
    )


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
        "请先判断求职者本人的语音意图：\n"
        "- 若属于给助手的补充指令或切入角度要求（例如“从高并发角度答”“侧重产品创意”），"
        "请按该要求针对面试官问题生成完整回答；\n"
        "- 若属于求职者自己刚说出的回答草稿或半成品思路，请在其基础上润色升级、"
        "补全技术细节或创意亮点，避免机械重复已说过的话。\n"
        "请结合上下文与题型侧重，直接输出【核心要点】和【口语回答】。"
    )
