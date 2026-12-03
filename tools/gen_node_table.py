"""Regenerate the node table and node count in the README from the node registry. Run it once after adding or changing a node:

    python tools/gen_node_table.py

Everything between the two markers in the README is replaced:
    <!-- NODE_TABLE_START --> ... <!-- NODE_TABLE_END -->
The number in "N nodes included" is updated as well. tests/test_core.py checks that the README matches the registry, so forgetting to run it is caught.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from seelab.core import NODE_TYPES                    # noqa: E402
from seelab.core.catalog import grouped, search       # noqa: E402

README = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "README.md")


def build_table() -> str:
    def ports(ps):
        return "、".join(n for n, _ in ps) or "無"
    out = []
    for cat, cs in grouped(search("")).items():
        out.append(f"### {cat}（{len(cs)}）\n")
        out.append("| 節點 | 輸入 | 輸出 | 說明 | 備註 |\n|---|---|---|---|---|")
        for c in cs:
            notes = []
            if c.NEEDS_MODEL:
                notes.append("需模型檔")
            if c.NEEDS_HARDWARE:
                notes.append("需硬體")
            if c.REQUIRES:
                notes.append("需套件：" + "、".join(c.REQUIRES))
            out.append(f"| {c.TITLE} | {ports(c.INPUTS)} | {ports(c.OUTPUTS)} | {c.DESC} | {'；'.join(notes)} |")
        out.append("")
    return "\n".join(out)


def main():
    with open(README, encoding="utf-8") as f:
        s = f.read()
    block = f"<!-- NODE_TABLE_START -->\n\n{build_table()}\n<!-- NODE_TABLE_END -->"
    s, n = re.subn(r"<!-- NODE_TABLE_START -->.*<!-- NODE_TABLE_END -->", lambda _: block, s, flags=re.S)
    if n != 1:
        sys.exit("README 缺少 NODE_TABLE 標記")
    s = re.sub(r"收錄 \d+ 個節點", f"收錄 {len(NODE_TYPES)} 個節點", s)
    with open(README, "w", encoding="utf-8") as f:
        f.write(s)
    print(f"README 已更新：{len(NODE_TYPES)} 個節點")


if __name__ == "__main__":
    main()
