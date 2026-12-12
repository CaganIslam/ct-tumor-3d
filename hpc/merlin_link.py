"""Build the download URL of one Merlin CT from the dataset link the user put in ~/.merlin_link.

The link comes from the Stanford AIMI "Download" button (an Azure container URL with an access token,
possibly inside an azcopy command). It is never printed, logged or copied anywhere; the research use
agreement forbids sharing it. Remove ~/.merlin_link when the downloads are done.
"""
import os
import re
from urllib.parse import urlsplit, urlunsplit

LINK_FILE = os.path.expanduser("~/.merlin_link")


def merlin_url(case: str) -> str:
    text = open(LINK_FILE).read()
    m = re.search(r"https://[^\s'\"]+", text)
    if not m:
        raise ValueError("no https link found in ~/.merlin_link")
    parts = urlsplit(m.group(0))
    path = parts.path.rstrip("/")
    if path.endswith("/merlin_data"):
        path = path[: -len("/merlin_data")]
    return urlunsplit((parts.scheme, parts.netloc, f"{path}/merlin_data/{case}.nii.gz", parts.query, ""))
