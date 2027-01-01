"""Copy the Markdown guides into the documentation site as MDX pages.

The Markdown files in the repository stay the source of truth. This script
writes them to ``site/content/docs`` with front matter, lays out the sidebar
in ``meta.json``, rewrites relative links to site routes (or to GitHub for
files outside the site) and copies the images they show into ``site/public``.
"""

from __future__ import annotations

import json
from pathlib import Path
import posixpath
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
GITHUB = "https://github.com/tristanmanchester/tomojax"
IMAGE_SUFFIXES = (".png", ".gif", ".jpg", ".jpeg", ".svg", ".webp")

# The sidebar, by what a reader wants to do. Each page is
# (source, slug, title or None for the source's heading, description).
SECTIONS: list[tuple[str, list[tuple[str, str, str | None, str]]]] = [
    (
        "Get started",
        [
            (
                "README.md",
                "index",
                "TomoJAX",
                "Fast, exact-transpose X-ray tomography in JAX and CUDA: parallel-beam, "
                "laminography, and cone-beam CT reconstruction, joint alignment, Studio, and MCP.",
            ),
            ("docs/installation.md", "installation", None, "CPU or CUDA dependencies."),
            (
                "docs/tutorial.md",
                "tutorial",
                None,
                "Find and correct a rotation center on the CPU.",
            ),
            ("docs/quickstart.md", "quickstart", None, "From a scan file to inspected slices."),
            (
                "docs/synthetic-tomography.md",
                "synthetic-tomography",
                None,
                "Simulate data and call the Python API.",
            ),
            ("examples/README.md", "examples", "Examples", "The runnable example scripts."),
            ("docs/gallery.md", "gallery", None, "Figures from phantoms and real scans."),
            ("docs/README.md", "guide-map", "Documentation map", "Every guide by task."),
        ],
    ),
    (
        "Reconstruct",
        [
            (
                "docs/beamline-exports.md",
                "beamline-exports",
                None,
                "First slices from ESRF, TOMCAT/SYRMEP and I13 exports.",
            ),
            (
                "docs/real-laminography.md",
                "real-laminography",
                None,
                "Measured geometry for parallel and laminography scans, including TIFF stacks.",
            ),
            (
                "docs/lab-ct.md",
                "lab-ct",
                None,
                "Import, calibrate and reconstruct a lab cone-beam scan.",
            ),
            (
                "docs/learned-reconstruction.md",
                "learned-reconstruction",
                None,
                "Reconstruct a moving watch with RAM 2 and compare sparse and limited-angle scans.",
            ),
            (
                "docs/large-scans.md",
                "large-scans",
                None,
                "Scans larger than the GPU, and several GPUs.",
            ),
            (
                "docs/export.md",
                "export",
                None,
                "Export calibrated volumes for ImageJ, Fiji, ITK, VTK, or Amira.",
            ),
        ],
    ),
    (
        "Correct and align",
        [
            (
                "src/tomojax/corrections/README.md",
                "corrections",
                "Correction steps",
                "From detector counts to line integrals, and steps on line integrals.",
            ),
            (
                "docs/align-a-scan.md",
                "align-a-scan",
                None,
                "Choose what to fit: the center, drift, the setup angles or sample rotation.",
            ),
            (
                "docs/held-out-evaluation.md",
                "held-out-evaluation",
                None,
                "Split views or detector columns to test a fit on data it did not see.",
            ),
        ],
    ),
    (
        "Interfaces",
        [
            (
                "studio/README.md",
                "studio",
                "TomoJAX Studio",
                "Native workspace for persistent tomography projects, previews and 3D viewing.",
            ),
            (
                "src/tomojax/cli/README.md",
                "command-line",
                "Command line",
                "The commands, their conventions and --config files.",
            ),
            ("docs/remote.md", "remote", None, "Run a job on a cluster and view it on a laptop."),
            (
                "docs/mcp.md",
                "mcp",
                None,
                "Let an AI agent drive TomoJAX through the Model Context Protocol.",
            ),
            (
                "docs/pytorch.md",
                "pytorch",
                None,
                "Use the projector as a differentiable PyTorch operator.",
            ),
            (
                "docs/protocol.md",
                "protocol",
                None,
                "JSON Lines worker protocol and standalone progress contract.",
            ),
            (
                "docs/progress-metrics.md",
                "progress-metrics",
                None,
                "Scalar diagnostics emitted during reconstruction and alignment.",
            ),
        ],
    ),
    (
        "Scope and performance",
        [
            (
                "docs/support-matrix.md",
                "support-matrix",
                None,
                "Geometries, units, algorithms and GPU scope.",
            ),
            (
                "docs/known-limitations.md",
                "known-limitations",
                None,
                "Physical assumptions, solver scope, and hardware boundaries.",
            ),
            (
                "docs/measurements.md",
                "measurements",
                None,
                "Measured speed, accuracy, scaling, and memory across tomography libraries.",
            ),
            (
                "formal/README.md",
                "formal-verification",
                None,
                "Lean 4 proofs, Z3 floating-point checks, and mutation-tested invariants.",
            ),
            (
                "docs/architecture-map.md",
                "architecture-map",
                None,
                "Subsystem ownership, shared vocabulary, and sources of truth.",
            ),
            (
                "CONTRIBUTING.md",
                "contributing",
                None,
                "Tests, packaging and repository conventions.",
            ),
        ],
    ),
    (
        "Package guides",
        [
            (
                "src/tomojax/geometry/README.md",
                "geometry",
                "Geometry",
                "Grids, detectors, geometries and poses.",
            ),
            (
                "src/tomojax/forward/README.md",
                "forward-projection",
                "Forward projection",
                "Projector model and derivative choices.",
            ),
            (
                "src/tomojax/recon/README.md",
                "reconstruction",
                "Reconstruction",
                "Algorithms and their configuration.",
            ),
            (
                "src/tomojax/io/README.md",
                "io",
                "IO",
                "Datasets, acquisition metadata and TIFF angle files.",
            ),
            (
                "src/tomojax/alignment/README.md",
                "alignment-configuration",
                "Alignment configuration",
                "The joint solver behind tj.align and its numerical contracts.",
            ),
        ],
    ),
]

REPO_URL = re.compile(rf"{re.escape(GITHUB)}/(?:blob|tree|raw)/main/")
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")


def _routes() -> dict[str, str]:
    """Map each source file to its site route."""
    return {
        source: "/" if slug == "index" else f"/{slug}/"
        for _, pages in SECTIONS
        for source, slug, _, _ in pages
    }


def escape_mdx(text: str) -> str:
    """Escape the characters MDX would read as JSX, outside code spans."""
    out: list[str] = []
    last = 0
    for match in CODE_SPAN.finditer(text):
        out.append(re.sub(r"([{}<])", r"\\\1", text[last : match.start()]))
        out.append(match.group(0))
        last = match.end()
    out.append(re.sub(r"([{}<])", r"\\\1", text[last:]))
    return "".join(out)


def _rewrite(line: str, source: str, routes: dict[str, str], images: set[str]) -> str:
    """Point a line's relative links at site routes, site images or GitHub."""

    def replace(match: re.Match[str]) -> str:
        bang, text, target = match[1], match[2], match[3]
        base = posixpath.dirname(source)
        if repo := REPO_URL.match(target):
            # Links written for GitHub (the README is also the PyPI page) are
            # relative to the repository root.
            target, base = target[repo.end() :], ""
        elif re.match(r"[a-z]+:", target) or target.startswith("#"):
            return match.group(0)
        path, _, anchor = target.partition("#")
        resolved = posixpath.normpath(posixpath.join(base, path))
        suffix = f"#{anchor}" if anchor else ""
        if resolved.lower().endswith(IMAGE_SUFFIXES):
            images.add(resolved)
            url = f"/images/{Path(resolved).name}"
        elif resolved in routes:
            url = routes[resolved] + suffix
        else:
            kind = "tree" if (ROOT / resolved).is_dir() else "blob"
            url = f"{GITHUB}/{kind}/main/{resolved}{suffix}"
        return f"{bang}[{text}]({url})"

    return LINK.sub(replace, line)


def convert(
    source: str, title: str | None, description: str, routes: dict[str, str], images: set[str]
) -> str:
    """Return one Markdown file as an MDX page with front matter."""
    lines = (ROOT / source).read_text(encoding="utf-8").splitlines()
    body: list[str] = []
    fence_marker: tuple[str, int] | None = None
    in_picture, heading = False, None
    for line in lines:
        stripped = line.strip()
        fence_match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence_match:
            token = fence_match.group(1)
            char, length = token[0], len(token)
            if fence_marker is None:
                fence_marker = (char, length)
            elif (
                fence_marker[0] == char
                and length >= fence_marker[1]
                and not line[fence_match.end() :].strip()
            ):
                fence_marker = None
            body.append(line)
        elif fence_marker is not None:
            body.append(line)
        elif in_picture:
            if stripped == "</picture>":
                in_picture = False
        elif stripped == "<picture>":
            # Theme-switched GitHub logo banners are replaced by the site navbar lockup.
            in_picture = True
        elif not line.startswith(("    ", "\t")) and re.fullmatch(
            r"<!--(?:(?!-->).)*-->", stripped
        ):
            # Strip standalone HTML comment lines (e.g. <!-- formats -->) outside code blocks.
            continue
        elif heading is None and line.startswith("# "):
            heading = line[2:].strip()
        else:
            body.append(escape_mdx(_rewrite(line, source, routes, images)))
    front = {
        "title": title or heading or Path(source).stem,
        "description": description,
        "source": source,
    }
    header = "\n".join(f"{key}: {json.dumps(value)}" for key, value in front.items())
    return f"---\n{header}\n---\n\n" + "\n".join(body).strip() + "\n"


def _sync_brand_assets() -> int:
    """Copy canonical brand SVGs and favicons from ``assets/brand`` into ``site/public``."""
    brand_src = ROOT / "assets" / "brand"
    brand_dst = SITE / "public" / "brand"
    shutil.rmtree(brand_dst, ignore_errors=True)
    brand_dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for svg in sorted(brand_src.glob("*.svg")):
        _ = shutil.copy2(svg, brand_dst / svg.name)
        copied += 1
    for src_name, dst_name in (
        ("tomojax-favicon.svg", "favicon.svg"),
        ("tomojax-favicon.ico", "favicon.ico"),
        ("tomojax-avatar.png", "apple-touch-icon.png"),
    ):
        _ = shutil.copy2(brand_src / src_name, SITE / "public" / dst_name)
        copied += 1
    return copied


def main() -> None:
    """Write the guides, the sidebar and the images into the site."""
    content = SITE / "content" / "docs"
    public_images = SITE / "public" / "images"
    content.mkdir(parents=True, exist_ok=True)
    for guide in content.glob("*.mdx"):
        guide.unlink()
    shutil.rmtree(public_images, ignore_errors=True)
    public_images.mkdir(parents=True)

    routes, images, sidebar = _routes(), set[str](), list[str]()
    for section, pages in SECTIONS:
        sidebar.append(f"---{section}---")
        for source, slug, title, description in pages:
            page = convert(source, title, description, routes, images)
            _ = (content / f"{slug}.mdx").write_text(page, encoding="utf-8")
            sidebar.append(slug)
    sidebar += ["---API reference---", "...api"]
    meta: dict[str, object] = {"title": "TomoJAX", "root": True, "pages": sidebar}
    _ = (content / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    for image in sorted(images):
        _ = shutil.copy2(ROOT / image, public_images / Path(image).name)
    brand_count = _sync_brand_assets()
    print(
        f"Wrote {len(routes)} guides, {len(images)} images and {brand_count} brand assets to {SITE}"
    )


if __name__ == "__main__":
    main()
