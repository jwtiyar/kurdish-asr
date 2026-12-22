"""Unit tests for kurdish_text.py Unicode cleanup, data filtering, and dev terms."""

from kurdish_text import (
    apply_tech_terms,
    clean_transcript,
    is_arabic_keyboard_corrupted,
    normalize_for_eval,
    normalize_kurdish,
)


def main():
    # Strict Sorani normalization:
    # - word-initial ه -> ھ
    assert normalize_kurdish("هەموو هەولێر هیچ هەر هیوادارم") == "ھەموو ھەولێر ھیچ ھەر ھیوادارم"
    # - pre-vowel ه -> ھ
    assert normalize_kurdish("بەهۆی بەهار جیهان شەهید") == "بەھۆی بەھار جیھان شەھید"
    # - word-final ه -> ە
    assert normalize_kurdish("باشه چییه کارانه پێویسته") == "باشە چییە کارانە پێویستە"
    # - Arabic ي/ك, tatweel, diacritics
    assert normalize_kurdish("كوردستاني سڵاوـــ") == "کوردستانی سڵاو"
    # - existing ھ and ە stay intact
    assert normalize_kurdish("بەھۆی ھەرێمی کوردستان دەنگوباست") == "بەھۆی ھەرێمی کوردستان دەنگوباست"

    # Eval normalization folds ھ and ه together so CV28 WER stays fair
    assert normalize_for_eval("ھەموو بەھۆی") == normalize_for_eval("هەموو بەهۆی")

    # Arabic-keyboard ه-for-ە corruption detector (real CV28 examples, run on raw text)
    assert is_arabic_keyboard_corrupted("هه له بهر سهرکۆڵمهی دهمرم")
    assert is_arabic_keyboard_corrupted("دای له مهلعونی مندار")
    assert is_arabic_keyboard_corrupted("بڵێن به یار بێ ناوچاوێ")

    # Valid Sorani sentences with consonant ه / ھ must NOT be flagged
    assert not is_arabic_keyboard_corrupted(
        "بەھۆی دژایەتیی ڕەخنەگرانەیەوە لە دەسەڵاتدارانی حکوومەتی ھەرێمی کوردستان"
    )
    assert not is_arabic_keyboard_corrupted("ئەگەر ھەر شتێکی ترتان پێویست بوو، پێم بڵێن.")
    assert not is_arabic_keyboard_corrupted("سڵاو چۆنی باشی؟ سوپاستەکەم، دەنگوباست چۆنە؟")
    assert not is_arabic_keyboard_corrupted("هەرتک لەشکر مەحتەل ماوە")
    assert not is_arabic_keyboard_corrupted("بۆ کوێ؟")

    # Combined inference cleanup on user's real live dictation sentence
    assert clean_transcript("باشه ئەی ئەیپی ئایی چییه کۆمید چییه prompt چییه") == (
        "باشە ئەی API چییە commit چییە prompt چییە"
    )
    assert apply_tech_terms("دەنگوباست چۆنە؟") == "دەنگوباست چۆنە؟"
    assert clean_transcript("بەهۆی ئەیپی ئایی كۆدەکە باشه") == "بەھۆی API کۆدەکە باشە"

    print("ALL KURDISH TEXT CHECKS PASSED")


if __name__ == "__main__":
    main()
