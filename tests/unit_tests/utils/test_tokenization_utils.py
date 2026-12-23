import pytest

from guardrails.utils.tokenization_utils import split_sentences
from guardrails.validator_base import split_sentence_word_tokenizers_jl_separator


@pytest.mark.parametrize("separator", ["[SEP]", "+", "123", r"\n", "SPLIT"])
@pytest.mark.parametrize(
    "split", [split_sentences, split_sentence_word_tokenizers_jl_separator]
)
def test_literal_sentence_separator(split, separator):
    assert split("Dr. Smith left. Second part", separator=separator) == [
        "Dr. Smith left.",
        "Second part",
    ]
