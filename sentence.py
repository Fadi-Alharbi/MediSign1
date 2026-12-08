"""
sentence.py — ترتيب كلمات الإشارة في جملة عربية صحيحة

لغة الإشارة لا تتبع ترتيب العربية المكتوبة، والنموذج قد يخطئ في كلمة.
لذلك نمرّ بثلاث مراحل:

1) فك الترميز (Decoding):
   كل إشارة تصل مع أفضل 3 احتمالات من النموذج. نختار تسلسل الكلمات الأرجح
   بالجمع بين ثقة النموذج و"معقولية" التسلسل (مثلاً بعد "السلام" يأتي غالباً
   "عليكم"). هذا يصحح أخطاء التعرف حين تكون الكلمة الصحيحة في المرتبة الثانية.

2) الترتيب بالقواعد (محلي، بدون إنترنت، فوري):
   التحية أولاً بترتيبها الصحيح، ثم الحالة، ثم الأعراض، مع أدوات الربط.

3) Claude (اختياري):
   إذا توفّر مفتاح API تُرسل الكلمات فقط (بلا صور أو بيانات مريض) ليصوغ
   جملة طبيعية، مع منعه من إضافة أي معنى غير موجود. عند أي خطأ نعود للقواعد.
"""

import json
import math
import os

LEXICON_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lexicon.json")

CLAUDE_MODEL = "claude-opus-5-5"
_claude_state = {"client": None, "disabled": False, "reason": ""}


def load_lexicon():
    with open(LEXICON_FILE, encoding="utf-8") as f:
        return json.load(f)


LEX = load_lexicon()


# ─────────────────────────────────────────────────────────────
# 1) فك الترميز: اختيار التسلسل الأرجح من بين المرشحين
# ─────────────────────────────────────────────────────────────
def _transition(prev, nxt):
    """احتمال أن تأتي كلمة nxt بعد prev (نموذج لغوي صغير من القاموس)."""
    if prev is None:
        return 1.0
    words = LEX["words"]
    gp = words.get(prev, {}).get("group", "other")
    gn = words.get(nxt, {}).get("group", "other")
    tpl = LEX["groups"].get("greeting", {}).get("template", [])
    if prev in tpl and nxt in tpl:
        i, j = tpl.index(prev), tpl.index(nxt)
        if j == i + 1:
            return 1.0          # التسلسل الطبيعي للتحية
        if j > i:
            return 0.5          # تخطّي كلمة (ربما لم تُلتقط)
        return 0.08             # رجوع للخلف: غير مرجح
    if prev == nxt:
        return 0.15             # تكرار نفس الكلمة نادر
    order = LEX["groups_order"]
    if gp in order and gn in order and order.index(gn) < order.index(gp):
        return 0.35             # ترتيب معكوس بين المجموعات: ممكن لكن أقل
    return 0.6


def decode(signs, lm_weight=0.7):
    """
    signs: قائمة، كل عنصر قائمة مرشحين [{"label": كلمة, "confidence": احتمال}, ...]
    يرجع قائمة الكلمات المختارة (Viterbi).
    """
    signs = [s for s in signs if s]
    if not signs:
        return []
    beams = [{c["label"]: (math.log(max(c["confidence"], 1e-4)), [c["label"]])
              for c in signs[0]}]
    for cands in signs[1:]:
        cur = {}
        for c in cands:
            obs = math.log(max(c["confidence"], 1e-4))
            best = None
            for prev, (score, path) in beams[-1].items():
                s = score + obs + lm_weight * math.log(_transition(prev, c["label"]))
                if best is None or s > best[0]:
                    best = (s, path + [c["label"]])
            cur[c["label"]] = best
        beams.append(cur)
    return max(beams[-1].values(), key=lambda v: v[0])[1]


# ─────────────────────────────────────────────────────────────
# 2) الترتيب بالقواعد
# ─────────────────────────────────────────────────────────────
def compose_rules(words):
    """يرجع (الجملة، ملاحظات) من قائمة كلمات."""
    notes = []
    # إزالة التكرار المتتالي (غالباً نفس الإشارة التُقطت مرتين)
    dedup = []
    for w in words:
        if not dedup or dedup[-1] != w:
            dedup.append(w)
    if len(dedup) < len(words):
        notes.append("حُذف تكرار")
    words = dedup

    lex_words = LEX["words"]
    by_group = {}
    for w in words:
        g = lex_words.get(w, {}).get("group", "other")
        if w not in by_group.setdefault(g, []):
            by_group[g].append(w)

    parts = []
    # التحية: ترتيب ثابت + إكمال العبارة
    greet = by_group.pop("greeting", [])
    if greet:
        gcfg = LEX["groups"]["greeting"]
        tpl = gcfg["template"]
        idx = sorted(tpl.index(w) for w in greet)
        if gcfg.get("complete_phrase") and len(idx) >= 2:
            last = idx[-1]
            chosen = tpl[:last + 1]
            if len(chosen) > len(idx):
                notes.append("أُكملت عبارة التحية")
        else:
            chosen = [tpl[i] for i in idx]
        # كلمة لا تكتمل وحدها (مثل "ورحمة" ← "ورحمة الله")
        while chosen and lex_words.get(chosen[-1], {}).get("needs_next")                 and tpl.index(chosen[-1]) + 1 < len(tpl):
            chosen.append(tpl[tpl.index(chosen[-1]) + 1])
        forms = [lex_words[w]["form"] for w in chosen]
        if forms and forms[0].startswith("و"):
            forms[0] = forms[0][1:]
        parts.append(" ".join(forms))

    # بقية المجموعات بالترتيب
    clauses = []
    for g in LEX["groups_order"]:
        if g == "greeting":
            continue
        for w in by_group.get(g, []):
            clauses.append(lex_words.get(w, {}).get("form", w))
    if clauses:
        parts.append(" و".join(clauses))

    if not parts:
        return "", notes
    sentence = "، ".join(parts)
    return sentence + ".", notes


# ─────────────────────────────────────────────────────────────
# 3) Claude (اختياري)
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You turn glosses from Saudi Sign Language into one natural Arabic sentence. "
    "The speaker is a deaf patient talking to a doctor in a hospital. "
    "Use only the meanings present in the glosses: never add a symptom, time, place, "
    "body part or detail that is not in them. Keep fixed phrases such as the Islamic "
    "greeting in their correct order. Reply with the Arabic sentence only, no quotes "
    "and no explanation."
)


def _get_claude():
    if _claude_state["disabled"]:
        return None
    if os.environ.get("USE_CLAUDE", "1") == "0":
        _claude_state.update(disabled=True, reason="معطّل (USE_CLAUDE=0)")
        return None
    if _claude_state["client"] is None:
        try:
            import anthropic
            _claude_state["client"] = anthropic.Anthropic(timeout=15.0, max_retries=1)
        except Exception as e:  # المكتبة غير مثبتة
            _claude_state.update(disabled=True, reason=f"غير متاح: {e}")
            return None
    return _claude_state["client"]


def compose_claude(words, draft):
    client = _get_claude()
    if client is None:
        return None
    import anthropic
    try:
        resp = client.beta.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            extra_body={"fallbacks": "default"},
            messages=[{
                "role": "user",
                "content": (f"Glosses in signing order: {' | '.join(words)}\n"
                            f"Rule-based draft (may be improved): {draft}"),
            }],
        )
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
        _claude_state.update(disabled=True, reason="لا يوجد مفتاح صالح")
        return None
    except TypeError as e:
        # لا توجد بيانات اعتماد إطلاقاً (SDK يرفض قبل الإرسال)
        _claude_state.update(disabled=True, reason="لا يوجد مفتاح API")
        return None
    except anthropic.APIConnectionError:
        return None             # لا إنترنت: نعود للقواعد هذه المرة فقط
    except anthropic.APIStatusError:
        return None
    if resp.stop_reason == "refusal":
        return None
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    if not text or len(text) > 250:
        return None
    return text


def claude_status():
    _get_claude()
    if _claude_state["disabled"]:
        return {"enabled": False, "reason": _claude_state["reason"]}
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    return {"enabled": True, "reason": "" if has_key else "سيُجرَّب عند أول جملة"}


# ─────────────────────────────────────────────────────────────
# الواجهة الرئيسية
# ─────────────────────────────────────────────────────────────
def compose(signs, use_claude=True):
    """
    signs: قائمة إشارات، كل إشارة قائمة مرشحين (label, confidence)
    يرجع dict فيه الكلمات المختارة والجملة ومصدرها.
    """
    words = decode(signs)
    raw = [s[0]["label"] for s in signs if s]
    draft, notes = compose_rules(words)
    if words != raw:
        notes.insert(0, "صُحّحت كلمة حسب سياق الجملة")
    result = {"words": words, "raw_top1": raw, "sentence": draft,
              "source": "rules", "notes": notes}
    if use_claude and words:
        text = compose_claude(words, draft)
        if text:
            result.update(sentence=text, source="claude", rules_sentence=draft)
    return result
