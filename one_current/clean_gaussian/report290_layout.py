"""Embed the report shell before the portable benchmark payload is parsed."""
import re


def apply_layout(root, html):
    assets = (
        ("style", "report290-theme", "report290_layout.css", "</head>"),
        ("script", "report290-shell", "report290_layout.js", '<script id="benchmark"'),
        ("template", "pinn-workflow-template", "pinn_workflows.html", '<script id="benchmark"'),
    )
    for tag, identifier, filename, anchor in assets:
        block = f'<{tag} id="{identifier}">\n{(root / filename).read_text(encoding="utf-8")}\n</{tag}>\n'
        marker = f'<{tag} id="{identifier}">'
        if marker in html:
            pattern = re.escape(marker) + r".*?" + re.escape(f"</{tag}>") + r"\n?"
            html = re.sub(pattern, lambda _: block, html, count=1, flags=re.DOTALL)
        else:
            if anchor not in html:
                raise ValueError(f"Cannot place {filename} in the report")
            html = html.replace(anchor, block + anchor, 1)
    return html
