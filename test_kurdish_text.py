"""Unit tests for kurdish_text.py Unicode cleanup, data filtering, and dev terms."""

from kurdish_text import (
    apply_tech_terms,
    clean_transcript,
    is_arabic_keyboard_corrupted,
    normalize_kurdish,
)


def main():
    # Safe Unicode normalization: ھ -> ه, ي -> ی, ك -> ک, strip tatweel & diacritics
    assert normalize_kurdish("بەھۆی ھەرێمی كوردستاني") == "بەهۆی هەرێمی کوردستانی"
    assert normalize_kurdish("سڵاوـــ چۆنی") == "سڵاو چۆنی"
    # Never conflate real consonant ه (U+0647) with vowel ە (U+06D5)
    assert normalize_kurdish("هەر هیچ هات دەنگوباست") == "هەر هیچ هات دەنگوباست"

    # Arabic-keyboard ه-for-ە corruption detector (real CV28 examples)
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

    # Tech-term post-processing
    assert apply_tech_terms("باشە ئەی ئەیپی ئایی چییە کۆمید چییە prompt چییە") == (
        "باشە ئەی API چییە commit چییە prompt چییە"
    )
    assert apply_tech_terms("ئەی پی ئای و کۆمیت بکە") == "API و commit بکە"
    assert apply_tech_terms("دەنگوباست چۆنە؟") == "دەنگوباست چۆنە؟"

    # Combined inference cleanup
    assert clean_transcript("بەھۆی ئەیپی ئایی كۆدەکە باشە") == "بەهۆی API کۆدەکە باشە"

    print("ALL KURDISH TEXT CHECKS PASSED")


if __name__ == "__main__":
    main()
