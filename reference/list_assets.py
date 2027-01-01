#!/usr/bin/env python3
"""List GitHub release assets (names + URLs) for given owner/repo/tag."""
import json
import urllib.request


def assets(owner, repo, tag):
    url = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(url, headers={"User-Agent": "model-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    out = []
    for a in data.get("assets", []):
        out.append((a["name"], round(a["size"] / 1e6, 1), a["browser_download_url"]))
    return out


if __name__ == "__main__":
    triples = [
        ("facefusion", "facefusion-assets", "models-3.10.0"),
        ("facefusion", "facefusion-assets", "models-3.9.0"),
        ("facefusion", "facefusion-assets", "models-3.5.0"),
        ("deepinsight", "insightface", "v0.7"),
        ("deepinsight", "insightface", "model-zoo"),
    ]
    keywords = ["mbf", "scrfd", "det_10", "2d106", "buffalo", "w600k", "inswapper"]
    for owner, repo, tag in triples:
        print(f"=== {owner}/{repo} @ {tag}")
        try:
            for name, size_mb, url in assets(owner, repo, tag):
                if any(k in name.lower() for k in keywords):
                    print(f"  {name:40s} {size_mb:8.1f} MB  {url}")
        except Exception as e:
            print(f"  ERROR: {e}")
