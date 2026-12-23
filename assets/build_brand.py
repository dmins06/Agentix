"""Rebuild original Agentix SVG masters; PNG export uses rsvg-convert."""

from pathlib import Path


GLYPHS = {
    "A": "M0 72 22 0H34L56 72H44L39 54H17L12 72ZM20 44H36L28 17Z",
    "G": "M52 8 44 16Q38 10 28 10Q12 10 12 36T28 62Q38 62 42 58V42H28V32H54V65Q43 74 28 74Q0 74 0 36T28 -2Q44 -2 52 8Z",
    "E": "M0 0H48V10H12V30H43V40H12V62H48V72H0Z",
    "N": "M0 72V0H12L42 50V0H54V72H42L12 22V72Z",
    "T": "M0 0H54V11H33V72H21V11H0Z",
    "I": "M0 0H12V72H0Z",
    "X": "M0 0H14L28 25L42 0H56L35 36L56 72H42L28 47L14 72H0L21 36Z",
    "L": "M0 0H12V62H48V72H0Z",
    "S": "M50 7 43 16Q35 10 25 10Q12 10 12 20Q12 27 28 31Q54 36 54 52Q54 74 27 74Q10 74 0 64L8 55Q17 63 28 63Q42 63 42 53Q42 46 25 42Q0 37 0 21Q0 -2 26 -2Q41 -2 50 7Z",
    "C": "M52 8 44 17Q38 10 28 10Q12 10 12 36T28 62Q38 62 44 55L52 64Q43 74 28 74Q0 74 0 36T28 -2Q43 -2 52 8Z",
    "O": "M28 -2Q56 -2 56 36T28 74Q0 74 0 36T28 -2ZM28 10Q12 10 12 36T28 62Q44 62 44 36T28 10Z",
    "M": "M0 72V0H13L30 38L47 0H60V72H48V25L34 55H26L12 25V72Z",
    "R": "M0 72V0H28Q54 0 54 23Q54 39 39 44L57 72H43L26 46H12V72ZM12 10V36H27Q42 36 42 23T27 10Z",
    ".": "M0 60H12V72H0Z",
}


def letters(label: str, color: str) -> str:
    cursor = 0
    paths = []
    for character in label:
        if character == " ":
            cursor += 30
            continue
        paths.append(f'<path transform="translate({cursor} 0)" d="{GLYPHS[character]}"/>')
        cursor += 30 if character in "I." else 72
    return f'<g fill="{color}" fill-rule="evenodd">' + "".join(paths) + "</g>"


def symbol(color: str) -> str:
    return f'''<g fill="{color}">
  <path d="M24 224 112 32H144L64 224Z"/>
  <path d="M112 32H144L232 224H192Z"/>
  <path d="M72 152H184L199 184H57Z"/>
</g>'''


def svg(width: int, height: int, title: str, body: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="title"><title id="title">{title}</title>{body}</svg>\n'


def main() -> None:
    destination = Path(__file__).resolve().parent
    for filename, foreground, accent in (
        ("logo.svg", "#0F172A", "#6366F1"),
        ("logo-dark.svg", "#FFFFFF", "#818CF8"),
        ("logo-mono.svg", "#0F172A", "#0F172A"),
    ):
        content = symbol(accent) + '<g transform="translate(296 92)">' + letters("AGENTIX", foreground) + "</g>"
        (destination / filename).write_text(svg(800, 256, "Agentix", content), encoding="utf-8")
    (destination / "icon.svg").write_text(svg(256, 256, "Agentix symbol", symbol("#6366F1")), encoding="utf-8")
    banner = '<path fill="#0F172A" d="M0 0H1280V640H0Z"/>'
    banner += '<g transform="translate(144 132) scale(1.24)">' + symbol("#818CF8")
    banner += '<g transform="translate(296 92)">' + letters("AGENTIX", "#FFFFFF") + "</g></g>"
    banner += '<g transform="translate(215 466) scale(.48)">' + letters("LESS CONTEXT. SMARTER AGENTS.", "#CBD5E1") + "</g>"
    (destination / "banner.svg").write_text(svg(1280, 640, "Agentix — Less Context. Smarter Agents.", banner), encoding="utf-8")


if __name__ == "__main__":
    main()
