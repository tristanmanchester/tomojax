import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import { gunzipSync } from "node:zlib";
import { onRequest } from "../functions/_middleware.js";
import {
  formatMarkdownDocument,
  getCanonicalUrl,
  getPageMarkdownTwinPath,
  rewriteRelativeMarkdownUrls,
} from "./markdown.ts";

const OUT_DIR = path.resolve(import.meta.dirname, "..", "out");

function walkFiles(
  dir: string,
  predicate: (file: string) => boolean,
): string[] {
  const results: string[] = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(full, predicate));
    } else if (predicate(full)) {
      results.push(full);
    }
  }
  return results;
}

function hasRootRelativeMarkdownLinks(markdown: string): boolean {
  const lines = markdown.split("\n");
  let fenceChar = "";
  let fenceLen = 0;

  for (const line of lines) {
    const trimmed = line.trimStart();
    if (fenceChar) {
      const closeMatch = trimmed.match(/^(`{3,}|~{3,})\s*$/);
      if (
        closeMatch &&
        closeMatch[1][0] === fenceChar &&
        closeMatch[1].length >= fenceLen
      ) {
        fenceChar = "";
        fenceLen = 0;
      }
      continue;
    }
    const openMatch = trimmed.match(/^(`{3,}|~{3,})/);
    if (openMatch) {
      fenceChar = openMatch[1][0];
      fenceLen = openMatch[1].length;
      continue;
    }
    // Strip inline code spans before testing.
    const withoutCode = line.replace(/(`+)[\s\S]*?\1/g, "");
    if (/\]\(\/(?!\/)/.test(withoutCode)) {
      return true;
    }
  }
  return false;
}

function measureContentStartRatio(html: string): number {
  const bodyMatch = html.match(/<body[^>]*>([\s\S]*)<\/body>/i);
  const body = bodyMatch ? bodyMatch[1] : html;
  const cleaned = body
    .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, "")
    .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, "")
    .replace(/<template\b[^>]*>[\s\S]*?<\/template>/gi, "");

  const h1Match = cleaned.match(/<h1\b[^>]*>/i);
  assert.ok(
    h1Match && h1Match.index !== undefined,
    "Page must contain an <h1>",
  );

  const stripTags = (fragment: string) =>
    fragment
      .replace(/<[^>]+>/g, " ")
      .replace(/\s+/g, " ")
      .trim();

  const beforeText = stripTags(cleaned.slice(0, h1Match.index));
  const totalText = stripTags(cleaned);
  assert.ok(totalText.length > 0, "Page body must contain visible text");
  return beforeText.length / totalText.length;
}

describe("markdown helpers", () => {
  it("computes .md twin paths and canonical URLs", () => {
    assert.equal(getPageMarkdownTwinPath([]), "/index.md");
    assert.equal(getPageMarkdownTwinPath(["quickstart"]), "/quickstart.md");
    assert.equal(
      getPageMarkdownTwinPath(["api", "tomojax"]),
      "/api/tomojax.md",
    );
    assert.equal(getCanonicalUrl("/"), "https://tomojax.dev/");
    assert.equal(
      getCanonicalUrl("/quickstart"),
      "https://tomojax.dev/quickstart/",
    );
  });

  it("rewrites root-relative links outside code while preserving code blocks and spans", () => {
    const input = [
      "See [Quickstart](/quickstart/) and ![watch](/images/watch.png).",
      "Keep external [GitHub](https://github.com/tristanmanchester/tomojax) and `#anchor`.",
      "Inline code `[keep](/local)` stays literal, then [API](/api/tomojax/#load) rewrites.",
      "```markdown",
      "[inside-fence](/should-not-change/)",
      "```",
      "After fence: [Lab CT](/lab-ct/).",
    ].join("\n");

    const output = rewriteRelativeMarkdownUrls(input, "https://tomojax.dev");
    assert.match(
      output,
      /\[Quickstart\]\(https:\/\/tomojax\.dev\/quickstart\/\)/,
    );
    assert.match(
      output,
      /!\[watch\]\(https:\/\/tomojax\.dev\/images\/watch\.png\)/,
    );
    assert.match(output, /`\[keep\]\(\/local\)`/);
    assert.match(
      output,
      /\[API\]\(https:\/\/tomojax\.dev\/api\/tomojax\/#load\)/,
    );
    assert.match(output, /\[inside-fence\]\(\/should-not-change\/\)/);
    assert.match(output, /\[Lab CT\]\(https:\/\/tomojax\.dev\/lab-ct\/\)/);
  });

  it("formats documents with YAML frontmatter, llms.txt directive, and absolute links", () => {
    const doc = formatMarkdownDocument({
      title: "Quickstart",
      description: "From a scan file to inspected slices.",
      canonicalUrl: "https://tomojax.dev/quickstart/",
      lastUpdated: "2026-11-26",
      body: "Read [Installation](/installation/).",
    });

    assert.ok(doc.startsWith("---\n"));
    assert.match(doc, /^title: "Quickstart"$/m);
    assert.match(
      doc,
      /^description: "From a scan file to inspected slices\."$/m,
    );
    assert.match(doc, /^canonical: "https:\/\/tomojax\.dev\/quickstart\/"$/m);
    assert.match(doc, /^last-updated: "2026-11-26"$/m);
    assert.match(
      doc,
      /^> For the complete documentation index, see \[llms\.txt\]\(https:\/\/tomojax\.dev\/llms\.txt\)\.$/m,
    );
    assert.match(
      doc,
      /\[Installation\]\(https:\/\/tomojax\.dev\/installation\/\)/,
    );
  });
});

describe("Cloudflare Pages middleware", () => {
  const assets = new Map<string, string>([
    [
      "/llms.mdx/docs/content.md",
      '---\ntitle: "TomoJAX"\n---\n\n# TomoJAX\n\nHome body.\n',
    ],
    [
      "/llms.mdx/docs/quickstart/content.md",
      '---\ntitle: "Quickstart"\n---\n\n# Quickstart\n\nGuide body.\n',
    ],
    [
      "/llms.mdx/docs/api/tomojax/content.md",
      '---\ntitle: "tomojax"\n---\n\n# tomojax\n\nAPI body.\n',
    ],
  ]);

  function makeContext(
    url: string,
    headers: Record<string, string> = {},
    nextResponse: Response = new Response(
      "<html><body>Not found</body></html>",
      {
        status: 404,
        headers: { "content-type": "text/html; charset=utf-8" },
      },
    ),
  ) {
    return {
      request: new Request(url, { headers }),
      env: {
        ASSETS: {
          fetch: async (target: URL | string) => {
            const pathname = new URL(target).pathname;
            const body = assets.get(pathname);
            if (body === undefined) {
              return new Response("Not Found", { status: 404 });
            }
            return new Response(body, {
              status: 200,
              headers: { "content-type": "text/markdown; charset=utf-8" },
            });
          },
        },
      },
      next: async () => nextResponse,
    };
  }

  it("redirects pages.dev and www to tomojax.dev", async () => {
    const res = await onRequest(
      makeContext("https://www.tomojax.dev/quickstart/"),
    );
    assert.equal(res.status, 301);
    assert.equal(
      res.headers.get("location"),
      "https://tomojax.dev/quickstart/",
    );
  });

  it("serves /index.md and /<slug>.md twins with canonical Link header", async () => {
    const home = await onRequest(makeContext("https://tomojax.dev/index.md"));
    assert.equal(home.status, 200);
    assert.equal(
      home.headers.get("content-type"),
      "text/markdown; charset=utf-8",
    );
    assert.equal(
      home.headers.get("link"),
      '<https://tomojax.dev/>; rel="canonical"',
    );
    assert.match(await home.text(), /# TomoJAX/);

    const api = await onRequest(
      makeContext("https://tomojax.dev/api/tomojax.md"),
    );
    assert.equal(api.status, 200);
    assert.equal(
      api.headers.get("link"),
      '<https://tomojax.dev/api/tomojax/>; rel="canonical"',
    );
    assert.match(await api.text(), /# tomojax/);
  });

  it("negotiates Markdown on Accept: text/markdown", async () => {
    const res = await onRequest(
      makeContext("https://tomojax.dev/quickstart/", {
        accept: "text/markdown, text/html;q=0.8",
      }),
    );
    assert.equal(res.status, 200);
    assert.equal(
      res.headers.get("content-type"),
      "text/markdown; charset=utf-8",
    );
    assert.match(await res.text(), /# Quickstart/);
  });

  it("returns HTTP 404 with Markdown error body for missing paths when agents request Markdown", async () => {
    const probe = await onRequest(
      makeContext("https://tomojax.dev/__ora-404-probe-j2pp23eg", {
        accept: "text/markdown",
      }),
    );
    assert.equal(probe.status, 404);
    assert.equal(
      probe.headers.get("content-type"),
      "text/markdown; charset=utf-8",
    );
    const probeBody = await probe.text();
    assert.ok(probeBody.length >= 20);
    assert.match(probeBody, /https:\/\/tomojax\.dev\/llms\.txt/);

    const missingMd = await onRequest(
      makeContext("https://tomojax.dev/does-not-exist.md"),
    );
    assert.equal(missingMd.status, 404);
    assert.equal(
      missingMd.headers.get("content-type"),
      "text/markdown; charset=utf-8",
    );
    assert.match(await missingMd.text(), /https:\/\/tomojax\.dev\/llms\.txt/);
  });

  it("preserves redirects from context.next() even when Accept: text/markdown is set", async () => {
    const redirect = await onRequest(
      makeContext(
        "https://tomojax.dev/alignment-guide/",
        { accept: "text/markdown" },
        Response.redirect("https://tomojax.dev/align-a-scan/", 301),
      ),
    );
    assert.equal(redirect.status, 301);
    assert.equal(
      redirect.headers.get("location"),
      "https://tomojax.dev/align-a-scan/",
    );
  });

  it("redirects /ln to the launch campaign and counts only the homepage", async () => {
    const points: unknown[] = [];
    const traffic = { writeDataPoint: (point: unknown) => points.push(point) };
    const headers = { accept: "text/html", "sec-fetch-dest": "document" };
    const destination =
      "https://tomojax.dev/?utm_source=linkedin&utm_medium=social&utm_campaign=tomojax_v1";
    for (const path of ["/ln", "/ln/?utm_source=other&private=discard"]) {
      const ctx = makeContext(
        new URL(path, "https://tomojax.dev").href,
        headers,
      );
      Object.assign(ctx.env, { DOCS_TRAFFIC: traffic });
      const res = await onRequest(ctx);
      assert.equal(res.status, 302);
      assert.equal(res.headers.get("location"), destination);
    }
    assert.equal(points.length, 0);
    const home = makeContext(
      destination,
      headers,
      new Response("Home", {
        headers: { "content-type": "text/html" },
      }),
    );
    Object.assign(home.env, { DOCS_TRAFFIC: traffic });
    assert.equal((await onRequest(home)).status, 200);
    assert.deepEqual(points, [
      { blobs: ["linkedin", "/", "XX", "tomojax_v1"], doubles: [1] },
    ]);
  });

  it("counts LinkedIn landings once without recording URLs or identifiers", async () => {
    const points: unknown[] = [];
    async function visit(query: string, extra: Record<string, string> = {}) {
      const ctx = makeContext(
        `https://tomojax.dev/quickstart/${query}`,
        { accept: "text/html", ...extra },
        new Response("Docs", { headers: { "content-type": "text/html" } }),
      );
      Object.assign(ctx.request, { cf: { country: "GB" } });
      Object.assign(ctx.env, {
        DOCS_TRAFFIC: {
          writeDataPoint: (point: unknown) => points.push(point),
        },
      });
      const res = await onRequest(ctx);
      assert.equal(await res.text(), "Docs");
    }
    await visit(
      "?utm_source=LinkedIn&utm_campaign=tomojax_v1&li_fat_id=private",
    );
    await visit("", { referer: "https://www.linkedin.com/in/private/" });
    await visit("?utm_source=linkedin", { referer: "https://lnkd.in/test" });
    await visit("", { referer: "https://notlinkedin.com/" });
    await visit("", { referer: "https://tomojax.dev/" });
    await visit("?utm_source=linkedin", { "user-agent": "LinkedInBot/1.0" });
    await visit("?utm_source=linkedin", { "sec-purpose": "prefetch" });
    await visit("?utm_source=linkedin", { "sec-fetch-dest": "empty" });
    assert.deepEqual(points, [
      { blobs: ["linkedin", "/quickstart/", "GB", "tomojax_v1"], doubles: [1] },
      { blobs: ["linkedin", "/quickstart/", "GB", ""], doubles: [1] },
      { blobs: ["linkedin", "/quickstart/", "GB", ""], doubles: [1] },
      { blobs: ["other", "/quickstart/", "GB", ""], doubles: [1] },
    ]);
  });

  it("sends a minimal PostHog event without forwarding visitor headers", async (t) => {
    const sent: Request[] = [];
    t.mock.method(globalThis, "fetch", async (url: URL, init: RequestInit) => {
      sent.push(new Request(url, init));
      return new Response("ok");
    });
    const jobs: Promise<void>[] = [];
    for (let i = 0; i < 2; i++) {
      const ctx = makeContext(
        "https://tomojax.dev/?utm_source=linkedin&private=secret",
        {
          accept: "text/html",
          cookie: "secret",
          referer: "https://lnkd.in/secret",
        },
        new Response("Docs", { headers: { "content-type": "text/html" } }),
      );
      Object.assign(ctx.env, {
        POSTHOG_API_HOST: "https://example.test",
        POSTHOG_API_TOKEN: "test",
      });
      await onRequest({
        ...ctx,
        waitUntil: (job: Promise<void>) => jobs.push(job),
      });
    }
    await Promise.all(jobs);
    assert.equal(sent.length, 2);
    const ids = new Set();
    for (const request of sent) {
      assert.equal(request.url, "https://example.test/i/v0/e/");
      assert.equal(request.headers.get("cookie"), null);
      const event = await request.json();
      const { distinct_id, ...properties } = event.properties;
      assert.equal(event.event, "docs_landing");
      assert.ok(distinct_id);
      ids.add(distinct_id);
      assert.deepEqual(properties, {
        landing_page: "/",
        source: "linkedin",
        country: "XX",
        campaign: "",
        $process_person_profile: false,
        $geoip_disable: true,
        $ip: null,
      });
    }
    assert.equal(ids.size, 2);
  });

  it("appends Link rel=alternate type=text/markdown on HTML doc responses", async () => {
    const html = await onRequest(
      makeContext(
        "https://tomojax.dev/quickstart/",
        { accept: "text/html" },
        new Response("<!doctype html><html><body>Hi</body></html>", {
          status: 200,
          headers: { "content-type": "text/html; charset=utf-8" },
        }),
      ),
    );
    assert.equal(html.status, 200);
    assert.match(
      html.headers.get("link") || "",
      /<https:\/\/tomojax\.dev\/quickstart\.md>; rel="alternate"; type="text\/markdown"/,
    );
  });
});

describe("built site output (site/out)", {
  skip: !fs.existsSync(OUT_DIR),
}, () => {
  it("ships the interactive watch in HTML and its animation in Markdown", () => {
    const html = fs.readFileSync(path.join(OUT_DIR, "index.html"), "utf8");
    const md = fs.readFileSync(
      path.join(OUT_DIR, "llms.mdx/docs/content.md"),
      "utf8",
    );
    assert.match(
      md,
      /!\[.*?\]\(https:\/\/tomojax\.dev\/images\/calibre-115\.webp\)/,
    );
    assert.match(html, /<video[^>]+src="\/calibre-115\/scan\.mp4"/);
    assert.match(html, /<img[^>]+src="\/calibre-115\/coral\.webp"/);
    for (const asset of [
      "images/calibre-115.webp",
      "calibre-115/scan.mp4",
      "calibre-115/front.webp",
      "calibre-115/coral.webp",
      "calibre-115/frost.webp",
      "calibre-115/magenta.webp",
      "calibre-115/inferno.webp",
      "calibre-115/lagoon.webp",
    ]) {
      assert.ok(fs.statSync(path.join(OUT_DIR, asset)).size > 0, asset);
    }
  });

  it("ships the gallery viewer, paired volumes and Markdown rendering", () => {
    const read = (file: string) => fs.readFileSync(path.join(OUT_DIR, file));
    assert.match(read("gallery/index.html").toString(), /Explore in 3D/);
    assert.match(
      read("llms.mdx/docs/gallery/content.md").toString(),
      /https:\/\/tomojax\.dev\/images\/microstructure-atlas\.webp/,
    );
    assert.ok(read("images/microstructure-atlas.webp").length);
    assert.ok(read("microstructures/volume.glsl").length);
    for (const id of ["gyroid", "tree", "foam", "fibers"]) {
      const data = gunzipSync(read(`microstructures/${id}.bin`));
      assert.equal(data.length, 2 * 192 ** 3, id);
    }
  });

  it("emits valid root and section llms.txt files", () => {
    const root = fs.readFileSync(path.join(OUT_DIR, "llms.txt"), "utf8");
    assert.ok(root.startsWith("# TomoJAX\n"), "llms.txt must start with H1");
    assert.match(root, /^> .+/m, "llms.txt must have a blockquote summary");
    assert.match(root, /^## When to use TomoJAX$/m);
    assert.match(root, /^## Get started$/m);
    assert.match(root, /^## API reference$/m);
    assert.match(root, /https:\/\/tomojax\.dev\/guides\/llms\.txt/);
    assert.match(root, /https:\/\/tomojax\.dev\/api\/llms\.txt/);
    assert.equal(hasRootRelativeMarkdownLinks(root), false);

    for (const rel of ["guides/llms.txt", "api/llms.txt"]) {
      const content = fs.readFileSync(path.join(OUT_DIR, rel), "utf8");
      assert.match(content, /^# /);
      assert.match(content, /^> .+/m);
      assert.match(content, /^## /m);
      assert.equal(hasRootRelativeMarkdownLinks(content), false);
    }
  });

  it("emits frontmatter, llms.txt directive, and portable links in all generated Markdown pages", () => {
    const mdFiles = walkFiles(path.join(OUT_DIR, "llms.mdx", "docs"), (file) =>
      file.endsWith("content.md"),
    );
    assert.ok(
      mdFiles.length >= 40,
      `Expected >=40 markdown files, got ${mdFiles.length}`,
    );

    for (const file of mdFiles) {
      const text = fs.readFileSync(file, "utf8");
      assert.ok(text.startsWith("---\n"), `${file} missing YAML frontmatter`);
      assert.match(text, /^title: /m, `${file} missing title`);
      assert.match(
        text,
        /^canonical: "https:\/\/tomojax\.dev\//m,
        `${file} missing canonical`,
      );
      assert.match(
        text,
        /^last-updated: "\d{4}-\d{2}-\d{2}"$/m,
        `${file} missing last-updated`,
      );
      assert.match(
        text,
        /^> For the complete documentation index, see \[llms\.txt\]\(https:\/\/tomojax\.dev\/llms\.txt\)\.$/m,
        `${file} missing llms.txt directive blockquote`,
      );
      assert.equal(
        hasRootRelativeMarkdownLinks(text),
        false,
        `${file} still contains root-relative markdown links`,
      );
    }
  });

  it("emits alternate markdown links, llms.txt HTML directive, and <10% content start position", () => {
    const htmlFiles = walkFiles(OUT_DIR, (file) => {
      const rel = path.relative(OUT_DIR, file);
      return (
        file.endsWith("index.html") &&
        !rel.startsWith("404") &&
        !rel.startsWith("_not-found")
      );
    });
    assert.ok(
      htmlFiles.length >= 40,
      `Expected >=40 HTML pages, got ${htmlFiles.length}`,
    );

    let worstRatio = 0;
    let worstPage = "";
    for (const file of htmlFiles) {
      const html = fs.readFileSync(file, "utf8");
      const rel = path.relative(OUT_DIR, file);
      assert.match(
        html,
        /<link[^>]+rel="alternate"[^>]+type="text\/markdown"[^>]+href="https:\/\/tomojax\.dev\/[^"]+\.md"/,
        `${rel} missing <link rel="alternate" type="text/markdown">`,
      );
      assert.match(
        html,
        /https:\/\/tomojax\.dev\/llms\.txt/,
        `${rel} missing llms.txt directive`,
      );
      const ratio = measureContentStartRatio(html);
      if (ratio > worstRatio) {
        worstRatio = ratio;
        worstPage = rel;
      }
      assert.ok(
        ratio < 0.1,
        `${rel} content starts too late (${(ratio * 100).toFixed(1)}% >= 10%)`,
      );
    }
    assert.ok(worstPage.length > 0 && worstRatio < 0.1);
  });
});
