"""Text cleaning utilities for the Disaster Tweets dataset.

Chuẩn hoá tweet trước khi vector hoá (dùng cho baseline TF-IDF).
Text normalisation used by the TF-IDF baseline.
"""
import re


def clean(text: str) -> str:
    """Normalise a raw tweet into a clean lowercase string.

    Steps / Các bước:
      1. lowercase
      2. URL      -> 'urltoken'
      3. @mention -> 'usertoken'
      4. #hashtag -> giữ lại từ, bỏ dấu '#'
      5. bỏ ký tự không phải a-z
      6. gộp khoảng trắng thừa
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "urltoken", text)
    text = re.sub(r"@\w+", "usertoken", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


if __name__ == "__main__":
    samples = [
        "RT @user: Massive #wildfire near LA!!! http://t.co/abc",
        "just chilling at home :) so bored",
    ]
    for s in samples:
        print(f"{s!r}\n  -> {clean(s)!r}\n")
