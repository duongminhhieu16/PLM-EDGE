"""Download the NLTK resources referenced by the project notebooks."""

import nltk


def main() -> None:
    """Download tokenization, stop-word, and lemmatization resources.

    Returns:
        None.
    """
    for resource in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
        nltk.download(resource)


if __name__ == "__main__":
    main()
