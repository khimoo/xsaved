"""テスト用の gallery-dl の代わり。X には接続せず、シナリオの JSON に書かれたメタデータを書き出す。

シナリオは環境変数 FAKE_GDL_SCENARIO のファイルで、URL ごとに書き出すメタデータと終了コードを持つ。
呼び出しの引数と設定は FAKE_GDL_LOG のファイルに 1 行ずつ追記する。
"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
config = json.loads(Path(args[args.index("-c") + 1]).read_text(encoding="utf-8"))
urls = Path(args[args.index("-i") + 1]).read_text(encoding="utf-8").split()
with open(os.environ["FAKE_GDL_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps({"args": args, "config": config, "urls": urls}) + "\n")

scenario = json.loads(Path(os.environ["FAKE_GDL_SCENARIO"]).read_text(encoding="utf-8"))
meta_dir = Path(config["extractor"]["twitter"]["postprocessors"][0]["base-directory"])
returncode = 0
for url in urls:
    entry = scenario.get(url, {"returncode": 4, "tweets": []})
    returncode = max(returncode, entry["returncode"])
    skipped = 0
    for tweet in entry["tweets"]:
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta = {"quote_id": 0, "content": "", "count": 0, **tweet}
        (meta_dir / f"{meta['tweet_id']}_{meta['quote_id']}.json").write_text(json.dumps(meta), encoding="utf-8")
        if "media" in tweet:
            media = Path(args[args.index("-d") + 1]) / f"{meta['tweet_id']}_1.jpg"
            if not media.exists():
                media.write_text(tweet["media"], encoding="utf-8")
        # skipped は、ファイルを取得済みとして飛ばしたツイート。skip-filter を満たすものだけを数え、abort の数で止まる。
        if tweet.get("skipped") and eval(config["extractor"].get("skip-filter", "True"), {"__builtins__": {}}, meta):
            skipped += 1
            skip = config["extractor"]["skip"]
            if isinstance(skip, str) and skip.startswith("abort:") and skipped >= int(skip.split(":")[1]):
                break
sys.exit(returncode)
