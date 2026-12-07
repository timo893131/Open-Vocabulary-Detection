"""Tiny synthetic SHEL5K-shaped dataset (PNG + VOC XML) for pipeline smoke tests.
The images are coloured shapes, not people: any metric computed on them is meaningless."""
import random
from pathlib import Path

OBJ = """	<object><name>{name}</name><pose>Unspecified</pose><truncated>0</truncated><difficult>0</difficult>
		<bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>
"""


def make_dataset(out, n=40, size=416, seed=0):
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        name = f"hard_hat_workers{i}.png"
        img = Image.new("RGB", (size, size), (rng.randint(60, 200),) * 3)
        draw = ImageDraw.Draw(img)
        objs = []
        for _ in range(rng.randint(1, 4)):
            x = rng.randint(10, size - 110)
            y = rng.randint(10, size - 210)
            w, h = rng.randint(50, 100), rng.randint(120, 200)
            helmet = rng.random() < 0.6
            draw.rectangle([x, y, x + w, y + h], fill=(40, 80, 160))
            hx1, hy1, hx2, hy2 = x + w // 4, y, x + 3 * w // 4, y + w // 2
            draw.ellipse([hx1, hy1, hx2, hy2], fill=(230, 200, 20) if helmet else (200, 160, 130))
            objs.append(("person_with_helmet" if helmet else "person_no_helmet", (x, y, x + w, y + h)))
            objs.append(("head_with_helmet" if helmet else "head", (hx1, hy1, hx2, hy2)))
            if helmet:
                objs.append(("helmet", (hx1, hy1, hx2, (hy1 + hy2) // 2)))
        img.save(out / "images" / name)
        body = "".join(OBJ.format(name=c, x1=b[0], y1=b[1], x2=b[2], y2=b[3]) for c, b in objs)
        xml = (f"<annotation>\n\t<folder>images</folder>\n\t<filename>{name}</filename>\n"
               f"\t<size><width>{size}</width><height>{size}</height><depth>3</depth></size>\n{body}</annotation>\n")
        (out / "annotations" / f"hard_hat_workers{i}.xml").write_text(xml)
    return out
