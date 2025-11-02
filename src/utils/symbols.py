"""
Symbol mappings for phoneme/character to ID conversion.
"""

# Padding symbol
_pad = '_'

# Special symbols
_punctuation = '!\'(),.:;? '
_special = '-'

# English phonemes (ARPAbet)
_vowels = 'AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'
_consonants = 'B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH'

# Korean Jamo (initial, medial, final consonants)
_korean_initials = 'ㄱ ㄲ ㄴ ㄷ ㄸ ㄹ ㅁ ㅂ ㅃ ㅅ ㅆ ㅇ ㅈ ㅉ ㅊ ㅋ ㅌ ㅍ ㅎ'
_korean_medials = 'ㅏ ㅐ ㅑ ㅒ ㅓ ㅔ ㅕ ㅖ ㅗ ㅘ ㅙ ㅚ ㅛ ㅜ ㅝ ㅞ ㅟ ㅠ ㅡ ㅢ ㅣ'
_korean_finals = 'ㄱ ㄲ ㄳ ㄴ ㄵ ㄶ ㄷ ㄹ ㄺ ㄻ ㄼ ㄽ ㄾ ㄿ ㅀ ㅁ ㅂ ㅄ ㅅ ㅆ ㅇ ㅈ ㅊ ㅋ ㅌ ㅍ ㅎ'

# Combine all symbols
symbols = [_pad] + list(_special) + list(_punctuation)

# Add English phonemes
symbols += _vowels.split() + _consonants.split()

# Add Korean Jamo
symbols += _korean_initials.split()
symbols += _korean_medials.split()
symbols += _korean_finals.split()

# Create mapping dictionaries
symbol_to_id = {s: i for i, s in enumerate(symbols)}
id_to_symbol = {i: s for i, s in enumerate(symbols)}

# Number of symbols
num_symbols = len(symbols)


def get_symbol_to_id():
    """Get symbol to ID mapping."""
    return symbol_to_id


def get_id_to_symbol():
    """Get ID to symbol mapping."""
    return id_to_symbol


def get_num_symbols():
    """Get total number of symbols."""
    return num_symbols
