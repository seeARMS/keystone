import type { Env } from './index';
import { fetchAsset, loadManifest } from './manifest';

// Each upload is two subrequests (read the Markdown, then upload it), so a run stays well
// inside the Workers subrequest limit. A full first index finishes over a few cron runs.
const MAX_CHANGES_PER_RUN = 20;
const PAGE_SIZE = 50;

/**
 * Makes the AI Search instance hold exactly the Markdown of the deployed pages: uploads pages
 * that are new or changed (their key has a new content hash) and deletes items no page has.
 * Runs on the cron trigger in wrangler.jsonc.
 */
export async function syncIndex(env: Env): Promise<void> {
  const pages = await loadManifest(env);

  const items: AiSearchItemInfo[] = [];
  for (let page = 1; ; page++) {
    const { result } = await env.DOCS_SEARCH.items.list({ page, per_page: PAGE_SIZE });
    items.push(...result);
    if (result.length < PAGE_SIZE) break;
  }

  // An item that failed to index is deleted first and uploaded again under the same key.
  const failed = items.filter((item) => item.status === 'error');
  const indexed = items.filter((item) => item.status !== 'error');
  const stale = indexed.filter((item) => !pages.has(item.key));
  const indexedKeys = new Set(indexed.map((item) => item.key));
  const missing = [...pages].filter(([key]) => !indexedKeys.has(key));

  let budget = MAX_CHANGES_PER_RUN;
  let deleted = 0;
  let uploaded = 0;
  for (const item of failed) {
    if (budget-- <= 0) break;
    await env.DOCS_SEARCH.items.delete(item.id);
    deleted++;
  }
  // Upload before removing old versions, so a changed page is never missing from the index.
  for (const [key, page] of missing) {
    if (budget-- <= 0) break;
    const markdown = await fetchAsset(env, page.markdown);
    if (!markdown.ok) throw new Error(`Couldn't read ${page.markdown}: ${markdown.status}`);
    await env.DOCS_SEARCH.items.upload(key, await markdown.text());
    uploaded++;
  }
  for (const item of stale) {
    if (budget-- <= 0) break;
    await env.DOCS_SEARCH.items.delete(item.id);
    deleted++;
  }

  console.log(
    JSON.stringify({
      message: 'AI Search sync',
      pages: pages.size,
      uploaded,
      deleted,
      remaining: failed.length + missing.length + stale.length - uploaded - deleted,
    }),
  );
}
