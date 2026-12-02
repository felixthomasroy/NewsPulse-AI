import re
import html


def clean_text(text):

    text = html.unescape(str(text))

    text = text.lower()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"https?://\S+", " ", text)

    text = re.sub(r"[^\w\s']", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text