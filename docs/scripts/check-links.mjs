// Fails when a page in out/docs links to a docs page, anchor or file that doesn't exist.
// Run after `npm run build`.
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import { basename, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const out = fileURLToPath(new URL('../out/', import.meta.url));
const SITE = 'https://keystone.armstr.ng';

const pages = new Map(); // URL path → { ids, links }
const docs = join(out, 'docs');
for (const name of await readdir(docs, { recursive: true })) {
  if (basename(name) !== 'index.html') continue;
  const html = await readFile(join(docs, name), 'utf8');
  const path = `/docs/${name.slice(0, -'index.html'.length)}`;
  assert.ok(html.includes('type="application/ld+json"'), `${path}: missing JSON-LD structured data`);
  // Next also serializes inactive content in scripts. Crawlers need it in the document.
  const document = html.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, '');
  assert.equal((document.match(/ role="tabpanel"/g) ?? []).length,
    (document.match(/ role="tab"/g) ?? []).length, `${path}: missing tab panel in static HTML`);
  if (path === '/docs/changelog/') {
    assert.doesNotMatch(document, /<details\b/i, 'Changelog changes must always be visible');
  }
  if (path === '/docs/install/docker/') {
    assert.ok(document.includes('docker-compose.cuda.yml'), 'Docker: missing NVIDIA tab instructions');
  }
  const ids = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => decode(m[1])));
  const links = [...html.matchAll(/\s(?:href|src)="([^"]+)"/g)].map((m) => decode(m[1]));
  pages.set(path, { ids, links });
}

// GitHub notes deep-link to the version. Each heading must link back to that release once.
const changelog = await readFile(new URL('../../CHANGELOG.md', import.meta.url), 'utf8');
const entryPage = pages.get('/docs/changelog/');
assert.ok(entryPage, 'Missing the changelog page');
const tags = [...changelog.matchAll(/^## (.+)$/gm)].map(([, version]) => `v${version}`);
const releases = 'https://github.com/seeARMS/keystone/releases/tag/';
assert.deepEqual(entryPage.links.filter((url) => url.startsWith(releases)), tags.map((tag) => releases + tag));
const markdown = await readFile(join(docs, 'changelog.md'), 'utf8');
const search = await readFile(join(docs, 'api/search'), 'utf8');
let tag;
for (const [, level, title] of changelog.matchAll(/^(##|###) (.+)$/gm)) {
  if (level === '##') tag = `v${title}`;
  const id = level === '##' ? tag : `${tag}-${title.toLowerCase()}`;
  assert.ok(entryPage.ids.has(id) && entryPage.links.includes(`#${id}`), `Missing changelog anchor #${id}`);
  assert.ok(markdown.includes(`${level} ${title} [#${id}]`), `Missing Markdown anchor #${id}`);
  assert.ok(search.includes(`"/docs/changelog#${id}"`), `Missing search URL for #${id}`);
}

const broken = [];
for (const [from, { links }] of pages) {
  for (const link of new Set(links)) {
    let url;
    try {
      url = new URL(link, `${SITE}${from}`);
    } catch {
      broken.push(`${from}: malformed link ${link}`);
      continue;
    }
    if (url.origin !== SITE || !url.pathname.startsWith('/docs')) continue;
    if (url.pathname.startsWith('/docs/_next/') || /\.(md|txt|xml|svg|png|webp|jpg|ico|json)$/.test(url.pathname) || url.pathname === '/docs/api/search') {
      if (!existsSync(join(out, decodeURIComponent(url.pathname)))) broken.push(`${from}: missing file ${link}`);
      continue;
    }
    const target = pages.get(url.pathname.endsWith('/') ? url.pathname : `${url.pathname}/`);
    if (!target) broken.push(`${from}: missing page ${link}`);
    else if (!url.pathname.endsWith('/')) broken.push(`${from}: link without trailing slash ${link}`);
    else if (url.hash && !target.ids.has(decodeURIComponent(url.hash.slice(1)))) broken.push(`${from}: missing anchor ${link}`);
  }
}

if (broken.length) {
  console.error(`${broken.length} broken links:\n${broken.join('\n')}`);
  process.exit(1);
}
console.log(`check-links: ${pages.size} pages, no broken links`);

function decode(value) {
  return value.replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#x27;|&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>');
}
